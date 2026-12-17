"""Pure NumPy/SciPy 3D P1 tetrahedral Galerkin FEM backend.

Implements:
- `Mesh3D`: 3D P1 tetrahedral mesh from a 6-tet Freudenthal/Kuhn decomposition
  of a (possibly graded) Cartesian hexahedral grid with optional periodicity in
  y and z.
- `solve_poisson_3d`: 3D variable-permittivity Poisson solver.
- `solve_schrodinger_3d`: 3D effective-mass Schrödinger eigensolver.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy import constants as pc
from scipy import sparse

Q_OVER_EPS0 = float(pc.e / (pc.epsilon_0 * 1e-10))  # V * Å (~180.9513)

# 6-tet Freudenthal/Kuhn decomposition of the unit cube [0, 1]^3 along (0,0,0) -> (1,1,1).
# Corner bitmask indexing: 4*x + 2*y + z for (x, y, z) in {0, 1}^3.
_HEX_CORNERS = np.array(
    [
        [0, 0, 0],
        [0, 0, 1],
        [0, 1, 0],
        [0, 1, 1],
        [1, 0, 0],
        [1, 0, 1],
        [1, 1, 0],
        [1, 1, 1],
    ],
    dtype=np.float64,
)

# Each row is a permutation of (x, y, z) giving 1 >= x_p0 >= x_p1 >= x_p2 >= 0.
_KUHN_TETS = np.array(
    [
        [0, 4, 6, 7],  # x >= y >= z
        [0, 4, 5, 7],  # x >= z >= y
        [0, 2, 6, 7],  # y >= x >= z
        [0, 2, 3, 7],  # y >= z >= x
        [0, 1, 5, 7],  # z >= x >= y
        [0, 1, 3, 7],  # z >= y >= x
    ],
    dtype=np.int32,
)


def _build_reference_tet_tables() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Precompute reference-tet centroids, gradient outer products, mass, and triple tensor."""
    centroids = np.empty((6, 3), dtype=np.float64)
    s_x = np.empty((6, 4, 4), dtype=np.float64)
    s_y = np.empty((6, 4, 4), dtype=np.float64)
    s_z = np.empty((6, 4, 4), dtype=np.float64)

    for t in range(6):
        pts = _HEX_CORNERS[_KUHN_TETS[t]]  # (4, 3)
        centroids[t] = np.mean(pts, axis=0)
        vandermonde = np.column_stack([np.ones(4, dtype=np.float64), pts])
        # Rows 1..3 of inv(V) are d(phi_local)/d(xi, eta, zeta), exact integers in {-1, 0, 1}.
        grads = np.rint(np.linalg.inv(vandermonde)[1:, :])
        gx, gy, gz = grads[0], grads[1], grads[2]
        s_x[t] = np.outer(gx, gx)
        s_y[t] = np.outer(gy, gy)
        s_z[t] = np.outer(gz, gz)

    ref_mass = (np.ones((4, 4), dtype=np.float64) + np.eye(4, dtype=np.float64)) / 20.0

    triple_t = np.ones((4, 4, 4), dtype=np.float64)
    for i in range(4):
        for j in range(4):
            for k in range(4):
                if i == j == k:
                    triple_t[i, j, k] = 6.0
                elif i == j or i == k or j == k:
                    triple_t[i, j, k] = 2.0
    # Flattened as (4, 16) mapping v_elem (m, 4) -> (m, 16) via a single dgemm.
    triple_t_flat = triple_t.transpose(2, 0, 1).reshape(4, 16).copy()

    return centroids, s_x, s_y, s_z, ref_mass, triple_t, triple_t_flat


(
    _REF_CENTROIDS,
    _S_X,
    _S_Y,
    _S_Z,
    _REF_MASS,
    _TRIPLE_T,
    _TRIPLE_T_FLAT,
) = _build_reference_tet_tables()

# Chunk size divisible by 6 (10,922 hexes = 65,532 tets per chunk).
_DEFAULT_CHUNK_TETS = 65532


def _validate_grid_coords(
    n: int,
    c0: float,
    cf: float,
    coords: np.ndarray | None,
    name: str,
) -> np.ndarray:
    if coords is None:
        if cf <= c0:
            raise ValueError(f"Domain must have {name}f > {name}0 (got {c0}, {cf})")
        return np.linspace(float(c0), float(cf), n + 1, dtype=np.float64)
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 1 or len(arr) != n + 1:
        raise ValueError(
            f"{name}s must be a 1D array of length {n + 1}, got shape {arr.shape}"
        )
    if not np.all(np.diff(arr) > 0.0):
        raise ValueError(f"{name}s must be strictly increasing")
    return arr.copy()


class InteriorCSRAssembler3D:
    """Static CSR sparsity pattern and chunked bincount assembler for 3D P1 tets."""

    def __init__(
        self,
        mesh: Mesh3D,
        free_dofs: np.ndarray,
        chunk_tets: int = _DEFAULT_CHUNK_TETS,
    ) -> None:
        if chunk_tets < 6 or chunk_tets % 6 != 0:
            raise ValueError("chunk_tets must be a positive multiple of 6")
        self._mesh = mesh
        self.free_dofs = np.asarray(free_dofs, dtype=np.int64)
        n_free = len(self.free_dofs)
        self.shape = (n_free, n_free)
        self._chunk_tets = int(chunk_tets)

        if n_free == 0:
            self.indptr = np.zeros(1, dtype=np.int32)
            self.indices = np.zeros(0, dtype=np.int32)
            self.nnz = 0
            self._chunks: list[tuple[int, int, np.ndarray | None, np.ndarray, int, int]] = []
            return

        global_to_free = np.full(mesh.n_dof, -1, dtype=np.int32)
        global_to_free[self.free_dofs] = np.arange(n_free, dtype=np.int32)

        n_cells = mesh.n_cells
        elem_dofs = mesh.elem_dofs

        # Pass 1: discover sorted unique (row, col) edges across chunks.
        chunk_uniques: list[np.ndarray] = []
        for c0 in range(0, n_cells, self._chunk_tets):
            c1 = min(c0 + self._chunk_tets, n_cells)
            lf = global_to_free[elem_dofs[c0:c1]].astype(np.int64, copy=False)
            keys_mat = lf[:, :, None] * n_free + lf[:, None, :]
            valid = (lf[:, :, None] >= 0) & (lf[:, None, :] >= 0)
            keys = keys_mat[valid] if not np.all(valid) else keys_mat.ravel()
            if len(keys) > 0:
                chunk_uniques.append(np.unique(keys))

        if not chunk_uniques:
            self.indptr = np.zeros(n_free + 1, dtype=np.int32)
            self.indices = np.zeros(0, dtype=np.int32)
            self.nnz = 0
            self._chunks = []
            return

        unique_keys = np.unique(np.concatenate(chunk_uniques))
        del chunk_uniques

        self.nnz = int(len(unique_keys))
        idx_dtype = np.int32 if self.nnz < 2_147_483_647 else np.int64
        rows_u = unique_keys // n_free
        self.indices = (unique_keys % n_free).astype(np.int32)
        row_counts = np.bincount(rows_u, minlength=n_free)
        self.indptr = np.empty(n_free + 1, dtype=idx_dtype)
        self.indptr[0] = 0
        np.cumsum(row_counts, out=self.indptr[1:])
        del rows_u, row_counts

        # Pass 2: precompute per-chunk CSR scatter indices using bounded searchsorted.
        self._chunks = []
        for c0 in range(0, n_cells, self._chunk_tets):
            c1 = min(c0 + self._chunk_tets, n_cells)
            lf = global_to_free[elem_dofs[c0:c1]].astype(np.int64, copy=False)
            valid = ((lf[:, :, None] >= 0) & (lf[:, None, :] >= 0)).ravel()
            keys_flat = (lf[:, :, None] * n_free + lf[:, None, :]).ravel()
            if np.all(valid):
                valid_idx: np.ndarray | None = None
                keys = keys_flat
            else:
                valid_idx = np.flatnonzero(valid).astype(np.int32)
                if len(valid_idx) == 0:
                    continue
                keys = keys_flat[valid_idx]
            lo = int(np.searchsorted(unique_keys, keys.min(), side="left"))
            hi = int(np.searchsorted(unique_keys, keys.max(), side="right"))
            scatter = (np.searchsorted(unique_keys[lo:hi], keys) + lo).astype(idx_dtype)
            s_min = int(scatter.min())
            s_len = int(scatter.max()) - s_min + 1
            self._chunks.append((c0, c1, valid_idx, scatter - s_min, s_min, s_len))

    def _accumulate(
        self,
        out: np.ndarray,
        elem_mats_flat: np.ndarray,
        valid_idx: np.ndarray | None,
        scatter_shifted: np.ndarray,
        s_min: int,
        s_len: int,
    ) -> None:
        vals = elem_mats_flat if valid_idx is None else elem_mats_flat[valid_idx]
        out[s_min : s_min + s_len] += np.bincount(
            scatter_shifted, weights=vals, minlength=s_len
        )

    def assemble_stiffness_data(self, coeff: float | np.ndarray = 1.0) -> np.ndarray:
        """Assemble interior CSR data for int coeff * grad(u) . grad(v) dV."""
        out = np.zeros(self.nnz, dtype=np.float64)
        if self.nnz == 0:
            return out

        mesh = self._mesh
        c_arr = np.asarray(coeff, dtype=np.float64)
        is_scalar = c_arr.ndim == 0
        if is_scalar:
            c_scalar = float(c_arr)
        elif len(c_arr) != mesh.n_cells:
            raise ValueError(f"Expected {mesh.n_cells} cell values, got {len(c_arr)}")

        ny, nz = mesh.ny, mesh.nz
        ny_nz = ny * nz
        hx, hy, hz = mesh._hx, mesh._hy, mesh._hz

        for c0, c1, valid_idx, scatter_shifted, s_min, s_len in self._chunks:
            h0, h1 = c0 // 6, c1 // 6
            h_ids = np.arange(h0, h1)
            ix = h_ids // ny_nz
            rem = h_ids % ny_nz
            iy = rem // nz
            iz = rem % nz

            hx_h = hx[ix]
            hy_h = hy[iy]
            hz_h = hz[iz]
            v_tet = (hx_h * hy_h * hz_h) / 6.0

            wx = (v_tet / (hx_h * hx_h))[:, None, None, None]
            wy = (v_tet / (hy_h * hy_h))[:, None, None, None]
            wz = (v_tet / (hz_h * hz_h))[:, None, None, None]

            elem_mats = (
                wx * _S_X[None, :, :, :]
                + wy * _S_Y[None, :, :, :]
                + wz * _S_Z[None, :, :, :]
            )
            if is_scalar:
                if c_scalar != 1.0:
                    elem_mats *= c_scalar
            else:
                elem_mats *= c_arr[c0:c1].reshape(h1 - h0, 6, 1, 1)

            self._accumulate(out, elem_mats.ravel(), valid_idx, scatter_shifted, s_min, s_len)

        return out

    def assemble_mass_data(self, weight: float | np.ndarray = 1.0) -> np.ndarray:
        """Assemble interior CSR data for int weight * u * v dV."""
        out = np.zeros(self.nnz, dtype=np.float64)
        if self.nnz == 0:
            return out

        mesh = self._mesh
        w_arr = np.asarray(weight, dtype=np.float64)
        is_scalar = w_arr.ndim == 0
        if is_scalar:
            w_scalar = float(w_arr)
        elif len(w_arr) != mesh.n_cells:
            raise ValueError(f"Expected {mesh.n_cells} cell values, got {len(w_arr)}")

        vols = mesh.cell_volumes
        for c0, c1, valid_idx, scatter_shifted, s_min, s_len in self._chunks:
            scale = vols[c0:c1] * w_scalar if is_scalar else vols[c0:c1] * w_arr[c0:c1]
            elem_mats = scale[:, None, None] * _REF_MASS[None, :, :]
            self._accumulate(out, elem_mats.ravel(), valid_idx, scatter_shifted, s_min, s_len)

        return out

    def assemble_potential_data(self, potential: float | np.ndarray) -> np.ndarray:
        """Assemble interior CSR data for int V * u * v dV (scalar, cellwise, or DOF-wise)."""
        arr = np.asarray(potential, dtype=np.float64)
        if arr.ndim == 0 or len(arr) == self._mesh.n_cells:
            return self.assemble_mass_data(arr)
        if len(arr) != self._mesh.n_dof:
            raise ValueError(
                f"potential must be scalar, len {self._mesh.n_cells}, or len {self._mesh.n_dof}; got {len(arr)}"
            )

        out = np.zeros(self.nnz, dtype=np.float64)
        if self.nnz == 0:
            return out

        elem_dofs = self._mesh.elem_dofs
        vols = self._mesh.cell_volumes
        for c0, c1, valid_idx, scatter_shifted, s_min, s_len in self._chunks:
            v_elem = arr[elem_dofs[c0:c1]]  # (m, 4)
            elem_mats = (v_elem @ _TRIPLE_T_FLAT).reshape(-1, 4, 4)
            elem_mats *= (vols[c0:c1] / 120.0)[:, None, None]
            self._accumulate(out, elem_mats.ravel(), valid_idx, scatter_shifted, s_min, s_len)

        return out

    def to_csr(self, data: np.ndarray) -> sparse.csr_matrix:
        """Wrap assembled CSR data into a canonical CSR matrix."""
        data_arr = np.array(data, dtype=np.float64, copy=True)
        if data_arr.shape != (self.nnz,):
            raise ValueError(f"Expected data of shape ({self.nnz},), got {data_arr.shape}")
        mat = sparse.csr_matrix(
            (data_arr, self.indices, self.indptr),
            shape=self.shape,
        )
        mat.has_canonical_format = True
        return mat


class Mesh3D:
    """3D P1 tetrahedral mesh from a 6-tet Freudenthal/Kuhn decomposition of hexahedra."""

    dim: int = 3

    def __init__(
        self,
        nx: int,
        ny: int,
        nz: int,
        x0: float = 0.0,
        xf: float = 1.0,
        y0: float = 0.0,
        yf: float = 1.0,
        z0: float = 0.0,
        zf: float = 1.0,
        periodic_y: bool = False,
        periodic_z: bool = False,
        xs: np.ndarray | None = None,
        ys: np.ndarray | None = None,
        zs: np.ndarray | None = None,
    ) -> None:
        if nx < 1:
            raise ValueError(f"nx must be >= 1, got {nx}")
        if periodic_y and ny < 2:
            raise ValueError(f"ny must be >= 2 when periodic_y=True, got {ny}")
        if not periodic_y and ny < 1:
            raise ValueError(f"ny must be >= 1, got {ny}")
        if periodic_z and nz < 2:
            raise ValueError(f"nz must be >= 2 when periodic_z=True, got {nz}")
        if not periodic_z and nz < 1:
            raise ValueError(f"nz must be >= 1, got {nz}")

        self.nx = int(nx)
        self.ny = int(ny)
        self.nz = int(nz)
        self.periodic_y = bool(periodic_y)
        self.periodic_z = bool(periodic_z)

        self.xs = _validate_grid_coords(self.nx, x0, xf, xs, "x")
        self.ys = _validate_grid_coords(self.ny, y0, yf, ys, "y")
        self.zs = _validate_grid_coords(self.nz, z0, zf, zs, "z")

        self.x0 = float(self.xs[0])
        self.xf = float(self.xs[-1])
        self.y0 = float(self.ys[0])
        self.yf = float(self.ys[-1])
        self.z0 = float(self.zs[0])
        self.zf = float(self.zs[-1])

        self._hx = np.diff(self.xs)
        self._hy = np.diff(self.ys)
        self._hz = np.diff(self.zs)

        gx, gy, gz = np.meshgrid(self.xs, self.ys, self.zs, indexing="ij")
        self.vertices = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

        self._nx_dof = self.nx + 1
        self._ny_dof = self.ny if self.periodic_y else self.ny + 1
        self._nz_dof = self.nz if self.periodic_z else self.nz + 1
        self.n_dof = self._nx_dof * self._ny_dof * self._nz_dof

        xs_d = self.xs
        ys_d = self.ys[:-1] if self.periodic_y else self.ys
        zs_d = self.zs[:-1] if self.periodic_z else self.zs
        gxd, gyd, gzd = np.meshgrid(xs_d, ys_d, zs_d, indexing="ij")
        self.dof_coords = np.column_stack([gxd.ravel(), gyd.ravel(), gzd.ravel()])

        # Build elem_dofs (n_cells, 4) as int32 directly from hex grid indices.
        n_hex = self.nx * self.ny * self.nz
        self.n_cells = 6 * n_hex

        ix_h = np.arange(self.nx, dtype=np.int32)[:, None, None]
        iy_h = np.arange(self.ny, dtype=np.int32)[None, :, None]
        iz_h = np.arange(self.nz, dtype=np.int32)[None, None, :]

        cx0 = ix_h
        cx1 = ix_h + 1
        cy0 = iy_h
        cy1 = (iy_h + 1) % self.ny if self.periodic_y else iy_h + 1
        cz0 = iz_h
        cz1 = (iz_h + 1) % self.nz if self.periodic_z else iz_h + 1

        ny_d = np.int32(self._ny_dof)
        nz_d = np.int32(self._nz_dof)

        c000 = ((cx0 * ny_d + cy0) * nz_d + cz0).ravel()
        c001 = ((cx0 * ny_d + cy0) * nz_d + cz1).ravel()
        c010 = ((cx0 * ny_d + cy1) * nz_d + cz0).ravel()
        c011 = ((cx0 * ny_d + cy1) * nz_d + cz1).ravel()
        c100 = ((cx1 * ny_d + cy0) * nz_d + cz0).ravel()
        c101 = ((cx1 * ny_d + cy0) * nz_d + cz1).ravel()
        c110 = ((cx1 * ny_d + cy1) * nz_d + cz0).ravel()
        c111 = ((cx1 * ny_d + cy1) * nz_d + cz1).ravel()

        elem_hex = np.empty((n_hex, 6, 4), dtype=np.int32)
        elem_hex[:, 0, 0] = c000
        elem_hex[:, 0, 1] = c100
        elem_hex[:, 0, 2] = c110
        elem_hex[:, 0, 3] = c111

        elem_hex[:, 1, 0] = c000
        elem_hex[:, 1, 1] = c100
        elem_hex[:, 1, 2] = c101
        elem_hex[:, 1, 3] = c111

        elem_hex[:, 2, 0] = c000
        elem_hex[:, 2, 1] = c010
        elem_hex[:, 2, 2] = c110
        elem_hex[:, 2, 3] = c111

        elem_hex[:, 3, 0] = c000
        elem_hex[:, 3, 1] = c010
        elem_hex[:, 3, 2] = c011
        elem_hex[:, 3, 3] = c111

        elem_hex[:, 4, 0] = c000
        elem_hex[:, 4, 1] = c001
        elem_hex[:, 4, 2] = c101
        elem_hex[:, 4, 3] = c111

        elem_hex[:, 5, 0] = c000
        elem_hex[:, 5, 1] = c001
        elem_hex[:, 5, 2] = c011
        elem_hex[:, 5, 3] = c111

        self.elem_dofs = elem_hex.reshape(self.n_cells, 4)

        # Compute cell volumes and midpoints without allocating (n_cells, 4, 3) arrays.
        vol_hex = (
            self._hx[:, None, None] * self._hy[None, :, None] * self._hz[None, None, :]
        ) / 6.0
        self.cell_volumes = np.broadcast_to(
            vol_hex[..., None], (self.nx, self.ny, self.nz, 6)
        ).reshape(self.n_cells).copy()

        xm_t = self.xs[:-1, None] + self._hx[:, None] * _REF_CENTROIDS[None, :, 0]
        ym_t = self.ys[:-1, None] + self._hy[:, None] * _REF_CENTROIDS[None, :, 1]
        zm_t = self.zs[:-1, None] + self._hz[:, None] * _REF_CENTROIDS[None, :, 2]

        mid = np.empty((self.nx, self.ny, self.nz, 6, 3), dtype=np.float64)
        mid[..., 0] = xm_t[:, None, None, :]
        mid[..., 1] = ym_t[None, :, None, :]
        mid[..., 2] = zm_t[None, None, :, :]
        self.cell_midpoints = mid.reshape(self.n_cells, 3)

        self.subdomains = np.zeros(self.n_cells, dtype=np.int64)

        # Exact integer-index boundary & interior DOF sets
        slab_yz = self._ny_dof * self._nz_dof
        self.left_dofs = np.arange(slab_yz, dtype=np.int64)
        self.right_dofs = np.arange(self.nx * slab_yz, (self.nx + 1) * slab_yz, dtype=np.int64)
        self.x_boundary_dofs = np.concatenate([self.left_dofs, self.right_dofs])

        ix_all = np.arange(self._nx_dof, dtype=np.int64)[:, None, None]
        iy_all = np.arange(self._ny_dof, dtype=np.int64)[None, :, None]
        iz_all = np.arange(self._nz_dof, dtype=np.int64)[None, None, :]

        bx = (ix_all == 0) | (ix_all == self.nx)
        by = (
            np.zeros_like(iy_all, dtype=bool)
            if self.periodic_y
            else ((iy_all == 0) | (iy_all == self.ny))
        )
        bz = (
            np.zeros_like(iz_all, dtype=bool)
            if self.periodic_z
            else ((iz_all == 0) | (iz_all == self.nz))
        )

        mask_x_b = np.broadcast_to(bx, (self._nx_dof, self._ny_dof, self._nz_dof)).ravel()
        mask_xy_b = np.broadcast_to(bx | by, (self._nx_dof, self._ny_dof, self._nz_dof)).ravel()
        mask_all_b = np.broadcast_to(
            bx | by | bz, (self._nx_dof, self._ny_dof, self._nz_dof)
        ).ravel()

        self.xy_boundary_dofs = np.flatnonzero(mask_xy_b).astype(np.int64)
        self.all_boundary_dofs = np.flatnonzero(mask_all_b).astype(np.int64)

        self.x_interior_dofs = np.flatnonzero(~mask_x_b).astype(np.int64)
        self.xy_interior_dofs = np.flatnonzero(~mask_xy_b).astype(np.int64)
        self.all_interior_dofs = np.flatnonzero(~mask_all_b).astype(np.int64)

        self._unit_mass_cache: sparse.csr_matrix | None = None
        self._int_weights: np.ndarray | None = None
        self._full_assembler_cache: InteriorCSRAssembler3D | None = None

    def mark_subdomains(self, bounds: list[tuple[float, float]]) -> np.ndarray:
        """Assign integer subdomain IDs based on cell x-midpoints."""
        self.subdomains.fill(0)
        xm = self.cell_midpoints[:, 0]
        for idx, (a, b) in enumerate(bounds):
            mask = (xm >= a) & (xm <= b)
            self.subdomains[mask] = idx
        return self.subdomains

    def mark_subdomains_fn(self, fn: Callable[[Any, Any, Any], Any]) -> np.ndarray:
        """Assign integer subdomain IDs using fn(x, y, z) -> int on cell midpoints."""
        xm = self.cell_midpoints[:, 0]
        ym = self.cell_midpoints[:, 1]
        zm = self.cell_midpoints[:, 2]
        try:
            res = fn(xm, ym, zm)
        except (TypeError, ValueError):
            out = np.fromiter(
                (int(fn(float(x), float(y), float(z))) for x, y, z in self.cell_midpoints),
                dtype=np.int64,
                count=self.n_cells,
            )
            self.subdomains[:] = out
            return self.subdomains

        arr = np.asarray(res, dtype=np.int64)
        if arr.ndim == 0:
            self.subdomains.fill(int(arr))
        elif arr.shape == (self.n_cells,):
            self.subdomains[:] = arr
        else:
            raise ValueError(
                f"fn(x, y, z) returned shape {arr.shape}, expected ({self.n_cells},)"
            )
        return self.subdomains

    def cell_values_from_subdomains(
        self, table: dict[int, float] | list[float] | np.ndarray
    ) -> np.ndarray:
        """Vectorized mapping of per-subdomain constants to per-cell array."""
        if isinstance(table, dict):
            if not table:
                raise ValueError("Subdomain table cannot be empty")
            keys = [int(k) for k in table]
            min_k, max_k = min(keys), max(keys)
            if min_k >= 0 and max_k <= 65536:
                lut = np.full(max_k + 1, np.nan, dtype=np.float64)
                for k, v in table.items():
                    lut[int(k)] = float(v)
                out = lut[self.subdomains]
                if np.isnan(out).any():
                    missing = set(np.unique(self.subdomains[np.isnan(out)]).tolist())
                    raise KeyError(f"Subdomain IDs missing from table: {sorted(missing)}")
                return out
            out = np.empty(self.n_cells, dtype=np.float64)
            covered = np.zeros(self.n_cells, dtype=bool)
            for k, v in table.items():
                m = self.subdomains == int(k)
                out[m] = float(v)
                covered |= m
            if not np.all(covered):
                missing = set(np.unique(self.subdomains[~covered]).tolist())
                raise KeyError(f"Subdomain IDs missing from table: {sorted(missing)}")
            return out

        lut = np.asarray(table, dtype=np.float64)
        return lut[self.subdomains]

    def make_interior_assembler(self, free_dofs: np.ndarray) -> InteriorCSRAssembler3D:
        """Build a reusable static CSR scatter assembler on free_dofs."""
        return InteriorCSRAssembler3D(self, free_dofs)

    def _get_full_assembler(self) -> InteriorCSRAssembler3D:
        if self._full_assembler_cache is not None:
            return self._full_assembler_cache
        asm = InteriorCSRAssembler3D(self, np.arange(self.n_dof, dtype=np.int64))
        # Cache for small/medium meshes; avoid permanent scatter memory at 64^3-100^3.
        if self.n_cells <= 1_000_000:
            self._full_assembler_cache = asm
        return asm

    def assemble_stiffness(self, coeff: float | np.ndarray = 1.0) -> sparse.csr_matrix:
        """Assemble int coeff(x,y,z) grad(u) . grad(v) dV."""
        asm = self._get_full_assembler()
        return asm.to_csr(asm.assemble_stiffness_data(coeff))

    def assemble_mass(self, weight: float | np.ndarray = 1.0) -> sparse.csr_matrix:
        """Assemble int weight(x,y,z) u v dV."""
        w_arr = np.asarray(weight, dtype=np.float64)
        if w_arr.ndim == 0 and float(w_arr) == 1.0 and self._unit_mass_cache is not None:
            return self._unit_mass_cache
        asm = self._get_full_assembler()
        mat = asm.to_csr(asm.assemble_mass_data(weight))
        if w_arr.ndim == 0 and float(w_arr) == 1.0:
            self._unit_mass_cache = mat
        return mat

    def unit_mass_matrix(self) -> sparse.csr_matrix:
        """Return cached unit mass matrix assemble_mass(1.0)."""
        if self._unit_mass_cache is None:
            self._unit_mass_cache = self.assemble_mass(1.0)
        return self._unit_mass_cache

    def assemble_potential(self, potential: float | np.ndarray) -> sparse.csr_matrix:
        """Assemble int V(x,y,z) u v dV for scalar, cellwise, or DOF-wise V."""
        asm = self._get_full_assembler()
        return asm.to_csr(asm.assemble_potential_data(potential))

    def assemble_load(self, rhs: float | np.ndarray) -> np.ndarray:
        """Assemble int rhs(x,y,z) v dV for scalar, cellwise, or DOF-wise rhs."""
        arr = np.asarray(rhs, dtype=np.float64)
        if arr.ndim == 0:
            is_scalar = True
            r_scalar = float(arr)
        elif len(arr) == self.n_cells:
            is_scalar = False
        elif len(arr) == self.n_dof:
            return self.unit_mass_matrix() @ arr
        else:
            raise ValueError(
                f"rhs must be scalar, len {self.n_cells}, or len {self.n_dof}; got {len(arr)}"
            )

        out = np.zeros(self.n_dof, dtype=np.float64)
        for c0 in range(0, self.n_cells, _DEFAULT_CHUNK_TETS):
            c1 = min(c0 + _DEFAULT_CHUNK_TETS, self.n_cells)
            if is_scalar:
                w = self.cell_volumes[c0:c1] * (0.25 * r_scalar)
            else:
                w = self.cell_volumes[c0:c1] * arr[c0:c1] * 0.25
            dofs_flat = self.elem_dofs[c0:c1].ravel()
            out += np.bincount(
                dofs_flat, weights=np.repeat(w, 4), minlength=self.n_dof
            )
        return out

    def integrate(self, func_dof: np.ndarray) -> float:
        """Compute definite integral int_Omega f(x, y, z) dV."""
        if self._int_weights is None:
            self._int_weights = self.assemble_load(1.0)
        arr = np.asarray(func_dof, dtype=np.float64)
        if arr.shape != (self.n_dof,):
            raise ValueError(f"Expected {self.n_dof} DOF values, got shape {arr.shape}")
        return float(self._int_weights @ arr)

    def multigrid_spec(
        self, free_dofs: np.ndarray
    ) -> tuple[tuple[int, ...], tuple[str, ...]] | None:
        """Return (grid_shape, bc_types) if free_dofs forms a C-order Cartesian subgrid."""
        free_arr = np.asarray(free_dofs, dtype=np.int64)
        if free_arr.ndim != 1 or len(free_arr) == 0:
            return None

        bc_y = "periodic" if self.periodic_y else "neumann"
        bc_z = "periodic" if self.periodic_z else "neumann"
        ny_x = self.ny if self.periodic_y else self.ny + 1
        nz_x = self.nz if self.periodic_z else self.nz + 1

        if len(free_arr) == len(self.x_interior_dofs) and np.array_equal(
            free_arr, self.x_interior_dofs
        ):
            shape = (self.nx - 1, ny_x, nz_x)
            if min(shape) <= 0:
                return None
            return shape, ("dirichlet", bc_y, bc_z)

        bc_y_dir = "periodic" if self.periodic_y else "dirichlet"
        ny_dir = self.ny if self.periodic_y else self.ny - 1

        if len(free_arr) == len(self.xy_interior_dofs) and np.array_equal(
            free_arr, self.xy_interior_dofs
        ):
            shape = (self.nx - 1, ny_dir, nz_x)
            if min(shape) <= 0:
                return None
            return shape, ("dirichlet", bc_y_dir, bc_z)

        bc_z_dir = "periodic" if self.periodic_z else "dirichlet"
        nz_dir = self.nz if self.periodic_z else self.nz - 1

        if len(free_arr) == len(self.all_interior_dofs) and np.array_equal(
            free_arr, self.all_interior_dofs
        ):
            shape = (self.nx - 1, ny_dir, nz_dir)
            if min(shape) <= 0:
                return None
            return shape, ("dirichlet", bc_y_dir, bc_z_dir)

        return None


def _import_solvers():
    try:
        from solvers_fast import CachedPoissonSolver, CachedSchrodingerSolver
    except ImportError:
        import sys
        from pathlib import Path

        code_dir = str(Path(__file__).resolve().parent)
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
        from solvers_fast import CachedPoissonSolver, CachedSchrodingerSolver
    return CachedPoissonSolver, CachedSchrodingerSolver


def solve_poisson_3d(
    mesh: Mesh3D,
    eps_rel: float | np.ndarray,
    rhs: float | np.ndarray,
    phi_left: float = 0.0,
    phi_right: float = 0.0,
    prefactor: float = Q_OVER_EPS0,
    dirichlet_all_boundaries: bool = False,
    phi_boundary: float = 0.0,
    method: str = "auto",
) -> np.ndarray:
    """Solve -div(eps_rel grad(phi)) = prefactor * rhs on a 3D mesh."""
    CachedPoissonSolver, _ = _import_solvers()

    if dirichlet_all_boundaries:
        bc_dofs = mesh.all_boundary_dofs
        bc_vals = np.full(len(bc_dofs), float(phi_boundary), dtype=np.float64)
    else:
        bc_dofs = np.concatenate([mesh.left_dofs, mesh.right_dofs])
        bc_vals = np.concatenate(
            [
                np.full(len(mesh.left_dofs), float(phi_left), dtype=np.float64),
                np.full(len(mesh.right_dofs), float(phi_right), dtype=np.float64),
            ]
        )

    solver = CachedPoissonSolver(
        mesh=mesh,
        eps_rel=eps_rel,
        bc_dofs=bc_dofs,
        prefactor=float(prefactor),
        method=method,
    )
    return solver.solve(rhs, bc_vals)


def solve_schrodinger_3d(
    mesh: Mesh3D,
    hb2m: float | np.ndarray,
    potential: float | np.ndarray,
    n_eigs: int | None = None,
    energy_cutoff: float | None = None,
    min_eigs: int = 6,
    boundary_mode: str = "x",
    method: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Solve 3D effective-mass Schrödinger equation with L2-normalized modes."""
    _, CachedSchrodingerSolver = _import_solvers()

    if boundary_mode == "x":
        free_dofs = mesh.x_interior_dofs
    elif boundary_mode == "xy":
        free_dofs = mesh.xy_interior_dofs
    elif boundary_mode == "all":
        free_dofs = mesh.all_interior_dofs
    else:
        raise ValueError(
            f"boundary_mode must be 'x', 'xy', or 'all', got {boundary_mode!r}"
        )

    solver = CachedSchrodingerSolver(
        mesh=mesh,
        hb2m=hb2m,
        free_dofs=free_dofs,
        method=method,
    )
    return solver.solve(
        potential=potential,
        n_eigs=n_eigs,
        energy_cutoff=energy_cutoff,
        min_eigs=min_eigs,
    )
