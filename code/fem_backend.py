"""Pure NumPy/SciPy Galerkin FEM backend for 1D/2D Schrödinger-Poisson solvers.

Implements the weak forms from the thesis without requiring legacy FEniCS
(`dolfin`). Supports:
- 1D P1/P2 Lagrange elements on an interval mesh (`Mesh1D`).
- 2D P1 triangular Lagrange elements on a rectangular mesh with optional
  periodic boundary conditions in y (`Mesh2D`).
- Generalized eigenvalue solver for the effective-mass Schrödinger equation
  with homogeneous Dirichlet BCs and exact L2-normalization.
- Linear solver for the variable-permittivity Poisson equation.
- Damped Picard / Anderson DIIS mixing and unsigned convergence norms.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import constants as pc
from scipy import sparse

if __package__:
    from .fem_3d import Mesh3D, solve_poisson_3d, solve_schrodinger_3d
    from .solvers_fast import (
        AndersonMixer,
        CachedPoissonSolver,
        CachedSchrodingerSolver,
    )
else:
    _CODE_DIR = str(Path(__file__).resolve().parent)
    if _CODE_DIR not in sys.path:
        sys.path.insert(0, _CODE_DIR)
    from fem_3d import Mesh3D, solve_poisson_3d, solve_schrodinger_3d
    from solvers_fast import (
        AndersonMixer,
        CachedPoissonSolver,
        CachedSchrodingerSolver,
    )

# Physical constants in (eV, Å, V, K) units
HB2_OVER_2M0 = float(pc.hbar ** 2 / (2.0 * pc.m_e * pc.e) * 1e20)  # eV * Å^2 (~3.809982)
Q_OVER_EPS0 = float(pc.e / (pc.epsilon_0 * 1e-10))  # V * Å (~180.9513)
K_B_EV = float(pc.k / pc.e)  # eV / K (~8.617333e-5)
ANGSTROM3_TO_CM3 = 1.0e24
CM3_TO_ANGSTROM3 = 1.0e-24


def linf_error(new: np.ndarray, old: np.ndarray) -> float:
    """Return unsigned L-infinity norm max(|new - old|)."""
    new_arr = np.asarray(new, dtype=float)
    old_arr = np.asarray(old, dtype=float)
    return float(np.max(np.abs(new_arr - old_arr)))


def rel_l2_error(new: np.ndarray, old: np.ndarray, eps: float = 1.0e-30) -> float:
    """Return relative L2 norm ||new - old||_2 / max(||new||_2, eps)."""
    new_arr = np.asarray(new, dtype=float)
    old_arr = np.asarray(old, dtype=float)
    denom = max(float(np.linalg.norm(new_arr)), eps)
    return float(np.linalg.norm(new_arr - old_arr) / denom)


def _cell_values_from_subdomains(
    subdomains: np.ndarray,
    table: dict[int, float] | list[float] | np.ndarray,
) -> np.ndarray:
    """Vectorized mapping of per-subdomain constants to per-cell array."""
    if isinstance(table, dict):
        n_cells = len(subdomains)
        if n_cells == 0:
            return np.empty(0, dtype=float)
        if not table:
            raise KeyError(int(subdomains[0]))
        min_k = min(table.keys())
        max_k = max(table.keys())
        if min_k >= 0 and max_k <= 100_000:
            lut = np.full(max_k + 1, np.nan, dtype=float)
            for k, v in table.items():
                lut[int(k)] = float(v)
            s_min = int(subdomains.min())
            s_max = int(subdomains.max())
            if s_min < 0 or s_max > max_k:
                missing = set(map(int, np.unique(subdomains))) - set(table.keys())
                raise KeyError(next(iter(missing)))
            out = lut[subdomains]
            if np.isnan(out).any():
                for sid in np.unique(subdomains):
                    if int(sid) not in table:
                        raise KeyError(int(sid))
            return out
        return np.array([table[int(sub_id)] for sub_id in subdomains], dtype=float)
    arr = np.asarray(table, dtype=float)
    return arr[subdomains]


class InteriorCSRAssembler:
    """Precomputed static CSR scatter map for zero-sort interior FEM assembly."""

    def __init__(self, mesh: Mesh1D | Mesh2D, free_dofs: np.ndarray):
        self._mesh = mesh
        free_arr = np.asarray(free_dofs, dtype=np.int64)
        n_free = len(free_arr)
        self.free_dofs = free_arr
        self.shape = (n_free, n_free)

        if n_free == 0:
            self.indptr = np.zeros(1, dtype=np.int32)
            self.indices = np.empty(0, dtype=np.int32)
            self.nnz = 0
            self._valid_flat_idx = np.empty(0, dtype=np.int64)
            self._scatter_idx = np.empty(0, dtype=np.int64)
            return

        dof_to_free = np.full(mesh.n_dof, -1, dtype=np.int64)
        dof_to_free[free_arr] = np.arange(n_free, dtype=np.int64)

        loc = dof_to_free[mesh.elem_dofs]
        n_loc = loc.shape[1]
        r_all = np.repeat(loc, n_loc, axis=1).ravel()
        c_all = np.tile(loc, (1, n_loc)).ravel()
        valid_flat_idx = np.flatnonzero((r_all >= 0) & (c_all >= 0))
        r_val = r_all[valid_flat_idx]
        c_val = c_all[valid_flat_idx]

        pattern = sparse.coo_matrix(
            (np.ones(len(r_val), dtype=np.int8), (r_val, c_val)),
            shape=self.shape,
        ).tocsr()
        pattern.sum_duplicates()
        pattern.sort_indices()

        self.indptr = pattern.indptr
        self.indices = pattern.indices
        self.nnz = int(pattern.nnz)
        self._valid_flat_idx = valid_flat_idx

        row_nnz = np.diff(self.indptr)
        csr_rows = np.repeat(np.arange(n_free, dtype=np.int64), row_nnz)
        n_free_i64 = np.int64(n_free)
        csr_keys = csr_rows * n_free_i64 + self.indices.astype(np.int64)
        val_keys = r_val * n_free_i64 + c_val
        self._scatter_idx = np.searchsorted(csr_keys, val_keys)

    def _scatter(self, elem_mats: np.ndarray) -> np.ndarray:
        if self.nnz == 0:
            return np.empty(0, dtype=float)
        vals = elem_mats.ravel()[self._valid_flat_idx]
        return np.bincount(self._scatter_idx, weights=vals, minlength=self.nnz)

    def assemble_stiffness_data(self, coeff: float | np.ndarray = 1.0) -> np.ndarray:
        """Assemble interior stiffness entries into canonical CSR data order."""
        return self._scatter(self._mesh._stiffness_elem_mats(coeff))

    def assemble_mass_data(self, weight: float | np.ndarray = 1.0) -> np.ndarray:
        """Assemble interior mass entries into canonical CSR data order."""
        return self._scatter(self._mesh._mass_elem_mats(weight))

    def assemble_potential_data(self, potential: float | np.ndarray) -> np.ndarray:
        """Assemble interior potential entries into canonical CSR data order."""
        return self._scatter(self._mesh._potential_elem_mats(potential))

    def to_csr(self, data: np.ndarray) -> sparse.csr_matrix:
        """Wrap assembled CSR data vector into a CSR matrix sharing static structure."""
        arr = np.asarray(data, dtype=float)
        if arr.shape != (self.nnz,):
            raise ValueError(f"Expected data shape ({self.nnz},), got {arr.shape}")
        mat = sparse.csr_matrix(
            (arr.copy(), self.indices, self.indptr),
            shape=self.shape,
            copy=False,
        )
        mat.has_sorted_indices = True
        return mat


class Mesh1D:
    """1D interval mesh with P1 or P2 continuous Galerkin Lagrange elements."""

    dim: int = 1

    def __init__(
        self,
        nx: int,
        x0: float = 0.0,
        xf: float = 1.0,
        degree: int = 2,
        xs: np.ndarray | None = None,
    ):
        if nx < 1:
            raise ValueError(f"nx must be >= 1, got {nx}")
        if xs is None and xf <= x0:
            raise ValueError(f"xf ({xf}) must be > x0 ({x0})")
        if degree not in (1, 2):
            raise ValueError(f"degree must be 1 or 2, got {degree}")

        self.nx = int(nx)
        self.n_cells = self.nx
        self.degree = int(degree)

        if xs is None:
            self.x0 = float(x0)
            self.xf = float(xf)
            self.vertices = np.linspace(self.x0, self.xf, self.nx + 1)
        else:
            xs_arr = np.asarray(xs, dtype=float).copy()
            if xs_arr.ndim != 1 or len(xs_arr) != self.nx + 1:
                raise ValueError(
                    f"xs must be 1D with length nx + 1 ({self.nx + 1}), got {xs_arr.shape}"
                )
            if np.any(np.diff(xs_arr) <= 0.0):
                raise ValueError("xs must be strictly increasing")
            self.vertices = xs_arr
            self.x0 = float(xs_arr[0])
            self.xf = float(xs_arr[-1])

        self.cell_lengths = np.diff(self.vertices)
        self.cell_midpoints = 0.5 * (self.vertices[:-1] + self.vertices[1:])
        self.subdomains = np.zeros(self.n_cells, dtype=np.int64)

        self.n_dof = self.nx * self.degree + 1
        if xs is None:
            self.dof_coords = np.linspace(self.x0, self.xf, self.n_dof)
        elif self.degree == 1:
            self.dof_coords = self.vertices.copy()
        else:
            self.dof_coords = np.empty(self.n_dof, dtype=float)
            self.dof_coords[0::2] = self.vertices
            self.dof_coords[1::2] = self.cell_midpoints

        if self.degree == 1:
            self.elem_dofs = np.column_stack(
                [np.arange(self.nx), np.arange(1, self.nx + 1)]
            )
        else:
            e = np.arange(self.nx)
            self.elem_dofs = np.column_stack([2 * e, 2 * e + 1, 2 * e + 2])

        self.left_dof = 0
        self.right_dof = self.n_dof - 1
        self.boundary_dofs = np.array([self.left_dof, self.right_dof], dtype=np.int64)
        self.interior_dofs = np.arange(1, self.n_dof - 1, dtype=np.int64)

        # 5-point Gauss-Legendre rule on [0, 1] (exact up to degree 9)
        pts, wts = leggauss(5)
        self._q_xi = 0.5 * (pts + 1.0)
        self._q_w = 0.5 * wts
        self._phi, self._dphi = self._eval_ref_basis(self._q_xi)
        self._ref_k = np.einsum("qi,qj,q->ij", self._dphi, self._dphi, self._q_w)
        self._ref_m = np.einsum("qi,qj,q->ij", self._phi, self._phi, self._q_w)
        self._ref_l = np.einsum("qi,q->i", self._phi, self._q_w)

        self._unit_mass_cache: sparse.csr_matrix | None = None
        self._int_weights: np.ndarray = self.assemble_load(1.0)

    def _eval_ref_basis(self, xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.degree == 1:
            phi = np.stack([1.0 - xi, xi], axis=1)
            dphi = np.stack([-np.ones_like(xi), np.ones_like(xi)], axis=1)
        else:
            phi = np.stack(
                [
                    (1.0 - xi) * (1.0 - 2.0 * xi),
                    4.0 * xi * (1.0 - xi),
                    xi * (2.0 * xi - 1.0),
                ],
                axis=1,
            )
            dphi = np.stack(
                [
                    -3.0 + 4.0 * xi,
                    4.0 - 8.0 * xi,
                    -1.0 + 4.0 * xi,
                ],
                axis=1,
            )
        return phi, dphi  # shape: (n_q, n_local)

    def mark_subdomains(self, bounds: list[tuple[float, float]]) -> np.ndarray:
        """Assign integer subdomain IDs based on cell midpoints falling in bounds."""
        self.subdomains.fill(0)
        for idx, (a, b) in enumerate(bounds):
            mask = (self.cell_midpoints >= a) & (self.cell_midpoints <= b)
            self.subdomains[mask] = idx
        return self.subdomains

    def cell_values_from_subdomains(
        self, table: dict[int, float] | list[float] | np.ndarray
    ) -> np.ndarray:
        """Map per-subdomain constants to per-cell array."""
        return _cell_values_from_subdomains(self.subdomains, table)

    def _to_cell_array(self, values: float | np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=float)
        if arr.ndim == 0:
            return np.full(self.n_cells, float(arr), dtype=float)
        if len(arr) != self.n_cells:
            raise ValueError(f"Expected {self.n_cells} cell values, got {len(arr)}")
        return arr

    def _assemble_bilinear(self, elem_mats: np.ndarray) -> sparse.csr_matrix:
        n_loc = self.degree + 1
        rows = np.repeat(self.elem_dofs, n_loc, axis=1).ravel()
        cols = np.tile(self.elem_dofs, (1, n_loc)).ravel()
        data = elem_mats.ravel()
        return sparse.coo_matrix(
            (data, (rows, cols)), shape=(self.n_dof, self.n_dof)
        ).tocsr()

    def _stiffness_elem_mats(self, coeff: float | np.ndarray = 1.0) -> np.ndarray:
        c_cell = self._to_cell_array(coeff)
        return (c_cell / self.cell_lengths)[:, None, None] * self._ref_k[None, :, :]

    def _mass_elem_mats(self, weight: float | np.ndarray = 1.0) -> np.ndarray:
        w_cell = self._to_cell_array(weight)
        return (w_cell * self.cell_lengths)[:, None, None] * self._ref_m[None, :, :]

    def _potential_elem_mats(self, potential: float | np.ndarray) -> np.ndarray:
        arr = np.asarray(potential, dtype=float)
        if arr.ndim == 0 or len(arr) == self.n_cells:
            return self._mass_elem_mats(arr)
        if len(arr) != self.n_dof:
            raise ValueError(
                f"potential must be scalar, len {self.n_cells}, or len {self.n_dof}; got {len(arr)}"
            )
        V_q = arr[self.elem_dofs] @ self._phi.T
        return np.einsum(
            "eq,qi,qj,q,e->eij",
            V_q,
            self._phi,
            self._phi,
            self._q_w,
            self.cell_lengths,
        )

    def assemble_stiffness(self, coeff: float | np.ndarray = 1.0) -> sparse.csr_matrix:
        """Assemble int coeff(x) u'(x) v'(x) dx."""
        return self._assemble_bilinear(self._stiffness_elem_mats(coeff))

    def assemble_mass(self, weight: float | np.ndarray = 1.0) -> sparse.csr_matrix:
        """Assemble int weight(x) u(x) v(x) dx."""
        return self._assemble_bilinear(self._mass_elem_mats(weight))

    def unit_mass_matrix(self) -> sparse.csr_matrix:
        """Return cached unit mass matrix assemble_mass(1.0)."""
        if self._unit_mass_cache is None:
            self._unit_mass_cache = self.assemble_mass(1.0)
        return self._unit_mass_cache

    def assemble_potential(self, potential: float | np.ndarray) -> sparse.csr_matrix:
        """Assemble int V(x) u(x) v(x) dx for scalar, cellwise, or DOF-wise V."""
        return self._assemble_bilinear(self._potential_elem_mats(potential))

    def assemble_load(self, rhs: float | np.ndarray) -> np.ndarray:
        """Assemble int rhs(x) v(x) dx for scalar, cellwise, or DOF-wise rhs."""
        arr = np.asarray(rhs, dtype=float)
        if arr.ndim == 0:
            arr = np.full(self.n_cells, float(arr), dtype=float)
        if len(arr) == self.n_cells:
            elem_vecs = (arr * self.cell_lengths)[:, None] * self._ref_l[None, :]
        elif len(arr) == self.n_dof:
            f_q = arr[self.elem_dofs] @ self._phi.T
            elem_vecs = np.einsum(
                "eq,qi,q,e->ei", f_q, self._phi, self._q_w, self.cell_lengths
            )
        else:
            raise ValueError(
                f"rhs must be scalar, len {self.n_cells}, or len {self.n_dof}; got {len(arr)}"
            )
        out = np.zeros(self.n_dof, dtype=float)
        np.add.at(out, self.elem_dofs, elem_vecs)
        return out

    def integrate(self, func_dof: np.ndarray) -> float:
        """Compute definite integral int_{x0}^{xf} f(x) dx."""
        arr = np.asarray(func_dof, dtype=float)
        return float(np.dot(self._int_weights, arr))

    def make_interior_assembler(self, free_dofs: np.ndarray) -> InteriorCSRAssembler:
        """Build static CSR scatter map for fast interior matrix assembly."""
        return InteriorCSRAssembler(self, free_dofs)

    def multigrid_spec(
        self, free_dofs: np.ndarray
    ) -> tuple[tuple[int, ...], tuple[str, ...]] | None:
        """Return (grid_shape, bc_types) if free_dofs matches interior_dofs, else None."""
        if self.n_dof <= 2:
            return None
        free = np.asarray(free_dofs, dtype=np.int64)
        if free.shape == self.interior_dofs.shape and np.array_equal(
            free, self.interior_dofs
        ):
            return ((self.n_dof - 2,), ("dirichlet",))
        return None


class Mesh2D:
    """2D P1 triangular mesh on [x0, xf] x [y0, yf] with optional y-periodicity."""

    dim: int = 2

    def __init__(
        self,
        nx: int,
        ny: int,
        x0: float = 0.0,
        xf: float = 1.0,
        y0: float = 0.0,
        yf: float = 1.0,
        periodic_y: bool = True,
        xs: np.ndarray | None = None,
        ys: np.ndarray | None = None,
    ):
        if nx < 1:
            raise ValueError(f"nx must be >= 1, got {nx}")
        if periodic_y and ny < 2:
            raise ValueError(f"ny must be >= 2 when periodic_y=True, got {ny}")
        if not periodic_y and ny < 1:
            raise ValueError(f"ny must be >= 1, got {ny}")
        if xs is None and xf <= x0:
            raise ValueError("Domain must have xf > x0")
        if ys is None and yf <= y0:
            raise ValueError("Domain must have yf > y0")

        self.nx = int(nx)
        self.ny = int(ny)
        self.periodic_y = bool(periodic_y)

        if xs is None:
            self.x0 = float(x0)
            self.xf = float(xf)
            xs_arr = np.linspace(self.x0, self.xf, self.nx + 1)
        else:
            xs_arr = np.asarray(xs, dtype=float).copy()
            if xs_arr.ndim != 1 or len(xs_arr) != self.nx + 1:
                raise ValueError(
                    f"xs must be 1D with length nx + 1 ({self.nx + 1}), got {xs_arr.shape}"
                )
            if np.any(np.diff(xs_arr) <= 0.0):
                raise ValueError("xs must be strictly increasing")
            self.x0 = float(xs_arr[0])
            self.xf = float(xs_arr[-1])

        if ys is None:
            self.y0 = float(y0)
            self.yf = float(yf)
            ys_arr = np.linspace(self.y0, self.yf, self.ny + 1)
        else:
            ys_arr = np.asarray(ys, dtype=float).copy()
            if ys_arr.ndim != 1 or len(ys_arr) != self.ny + 1:
                raise ValueError(
                    f"ys must be 1D with length ny + 1 ({self.ny + 1}), got {ys_arr.shape}"
                )
            if np.any(np.diff(ys_arr) <= 0.0):
                raise ValueError("ys must be strictly increasing")
            self.y0 = float(ys_arr[0])
            self.yf = float(ys_arr[-1])

        gx, gy = np.meshgrid(xs_arr, ys_arr, indexing="ij")
        self.vertices = np.column_stack([gx.ravel(), gy.ravel()])

        # Build vertex-to-DOF map
        ix = np.arange(self.nx + 1)[:, None]
        iy = np.arange(self.ny + 1)[None, :]
        if self.periodic_y:
            v_to_dof = ix * self.ny + (iy % self.ny)
            self.n_dof = (self.nx + 1) * self.ny
            gy_dof = gy[:, :-1]
            gx_dof = gx[:, :-1]
        else:
            v_to_dof = ix * (self.ny + 1) + iy
            self.n_dof = (self.nx + 1) * (self.ny + 1)
            gy_dof = gy
            gx_dof = gx

        self.dof_coords = np.column_stack([gx_dof.ravel(), gy_dof.ravel()])

        # Split each quad into 2 counter-clockwise P1 triangles
        ix_q = np.arange(self.nx)[:, None]
        iy_q = np.arange(self.ny)[None, :]
        stride = self.ny + 1
        v00 = (ix_q * stride + iy_q).ravel()
        v10 = ((ix_q + 1) * stride + iy_q).ravel()
        v01 = (ix_q * stride + (iy_q + 1)).ravel()
        v11 = ((ix_q + 1) * stride + (iy_q + 1)).ravel()

        tri_verts = np.vstack(
            [
                np.column_stack([v00, v10, v11]),
                np.column_stack([v00, v11, v01]),
            ]
        )
        self.n_cells = len(tri_verts)
        v_to_dof_flat = v_to_dof.ravel()
        self.elem_dofs = v_to_dof_flat[tri_verts]

        # Precompute triangle geometry (from physical vertex coordinates!)
        p = self.vertices[tri_verts]  # (n_cells, 3, 2)
        xa, ya = p[:, 0, 0], p[:, 0, 1]
        xb, yb = p[:, 1, 0], p[:, 1, 1]
        xc, yc = p[:, 2, 0], p[:, 2, 1]
        self.cell_areas = 0.5 * ((xb - xa) * (yc - ya) - (xc - xa) * (yb - ya))
        self.cell_midpoints = np.mean(p, axis=1)
        self.subdomains = np.zeros(self.n_cells, dtype=np.int64)

        self._b = np.column_stack([yb - yc, yc - ya, ya - yb])
        self._c = np.column_stack([xc - xb, xa - xc, xb - xa])
        self._ref_m = (
            np.array([[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]]) / 12.0
        )

        # Boundary / interior DOF bookkeeping
        tol = 1.0e-12 * max(1.0, self.xf - self.x0, self.yf - self.y0)
        x_d = self.dof_coords[:, 0]
        y_d = self.dof_coords[:, 1]
        self.left_dofs = np.where(np.abs(x_d - self.x0) < tol)[0]
        self.right_dofs = np.where(np.abs(x_d - self.xf) < tol)[0]
        self.x_boundary_dofs = np.unique(np.concatenate([self.left_dofs, self.right_dofs]))

        if self.periodic_y:
            self.all_boundary_dofs = self.x_boundary_dofs
        else:
            bot = np.where(np.abs(y_d - self.y0) < tol)[0]
            top = np.where(np.abs(y_d - self.yf) < tol)[0]
            self.all_boundary_dofs = np.unique(
                np.concatenate([self.x_boundary_dofs, bot, top])
            )

        mask_x_int = np.ones(self.n_dof, dtype=bool)
        mask_x_int[self.x_boundary_dofs] = False
        self.x_interior_dofs = np.where(mask_x_int)[0]

        mask_all_int = np.ones(self.n_dof, dtype=bool)
        mask_all_int[self.all_boundary_dofs] = False
        self.all_interior_dofs = np.where(mask_all_int)[0]

        self._unit_mass_cache: sparse.csr_matrix | None = None
        self._int_weights: np.ndarray = self.assemble_load(1.0)

    def mark_subdomains(self, bounds: list[tuple[float, float]]) -> np.ndarray:
        """Assign integer subdomain IDs based on cell x-midpoints."""
        self.subdomains.fill(0)
        xm = self.cell_midpoints[:, 0]
        for idx, (a, b) in enumerate(bounds):
            mask = (xm >= a) & (xm <= b)
            self.subdomains[mask] = idx
        return self.subdomains

    def cell_values_from_subdomains(
        self, table: dict[int, float] | list[float] | np.ndarray
    ) -> np.ndarray:
        """Map per-subdomain constants to per-cell array."""
        return _cell_values_from_subdomains(self.subdomains, table)

    def _to_cell_array(self, values: float | np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=float)
        if arr.ndim == 0:
            return np.full(self.n_cells, float(arr), dtype=float)
        if len(arr) != self.n_cells:
            raise ValueError(f"Expected {self.n_cells} cell values, got {len(arr)}")
        return arr

    def _assemble_bilinear(self, elem_mats: np.ndarray) -> sparse.csr_matrix:
        rows = np.repeat(self.elem_dofs, 3, axis=1).ravel()
        cols = np.tile(self.elem_dofs, (1, 3)).ravel()
        return sparse.coo_matrix(
            (elem_mats.ravel(), (rows, cols)), shape=(self.n_dof, self.n_dof)
        ).tocsr()

    def _stiffness_elem_mats(self, coeff: float | np.ndarray = 1.0) -> np.ndarray:
        c_cell = self._to_cell_array(coeff)
        scale = c_cell / (4.0 * self.cell_areas)
        bb_cc = (
            self._b[:, :, None] * self._b[:, None, :]
            + self._c[:, :, None] * self._c[:, None, :]
        )
        return scale[:, None, None] * bb_cc

    def _mass_elem_mats(self, weight: float | np.ndarray = 1.0) -> np.ndarray:
        w_cell = self._to_cell_array(weight)
        return (w_cell * self.cell_areas)[:, None, None] * self._ref_m[None, :, :]

    def _potential_elem_mats(self, potential: float | np.ndarray) -> np.ndarray:
        arr = np.asarray(potential, dtype=float)
        if arr.ndim == 0 or len(arr) == self.n_cells:
            return self._mass_elem_mats(arr)
        if len(arr) != self.n_dof:
            raise ValueError(
                f"potential must be scalar, len {self.n_cells}, or len {self.n_dof}; got {len(arr)}"
            )
        # Exact P1 triple-product tensor T_ijk * (area / 60):
        # off-diag: V_sum + v_i + v_j, diag: 2 * (V_sum + 2 * v_i)
        v_elem = arr[self.elem_dofs]  # (n_cells, 3)
        v_sum = v_elem.sum(axis=1)
        m_v = v_sum[:, None, None] + v_elem[:, :, None] + v_elem[:, None, :]
        m_v[:, [0, 1, 2], [0, 1, 2]] *= 2.0
        return m_v * (self.cell_areas / 60.0)[:, None, None]

    def assemble_stiffness(self, coeff: float | np.ndarray = 1.0) -> sparse.csr_matrix:
        """Assemble int coeff(x,y) grad(u) . grad(v) dA."""
        return self._assemble_bilinear(self._stiffness_elem_mats(coeff))

    def assemble_mass(self, weight: float | np.ndarray = 1.0) -> sparse.csr_matrix:
        """Assemble int weight(x,y) u v dA."""
        return self._assemble_bilinear(self._mass_elem_mats(weight))

    def unit_mass_matrix(self) -> sparse.csr_matrix:
        """Return cached unit mass matrix assemble_mass(1.0)."""
        if self._unit_mass_cache is None:
            self._unit_mass_cache = self.assemble_mass(1.0)
        return self._unit_mass_cache

    def assemble_potential(self, potential: float | np.ndarray) -> sparse.csr_matrix:
        """Assemble int V(x,y) u v dA for scalar, cellwise, or DOF-wise V."""
        return self._assemble_bilinear(self._potential_elem_mats(potential))

    def assemble_load(self, rhs: float | np.ndarray) -> np.ndarray:
        """Assemble int rhs(x,y) v dA for scalar, cellwise, or DOF-wise rhs."""
        arr = np.asarray(rhs, dtype=float)
        if arr.ndim == 0:
            arr = np.full(self.n_cells, float(arr), dtype=float)
        if len(arr) == self.n_cells:
            elem_vecs = np.repeat((arr * self.cell_areas / 3.0)[:, None], 3, axis=1)
            out = np.zeros(self.n_dof, dtype=float)
            np.add.at(out, self.elem_dofs, elem_vecs)
            return out
        if len(arr) == self.n_dof:
            return self.unit_mass_matrix() @ arr
        raise ValueError(
            f"rhs must be scalar, len {self.n_cells}, or len {self.n_dof}; got {len(arr)}"
        )

    def integrate(self, func_dof: np.ndarray) -> float:
        """Compute definite integral int_Omega f(x, y) dA."""
        arr = np.asarray(func_dof, dtype=float)
        return float(np.dot(self._int_weights, arr))

    def make_interior_assembler(self, free_dofs: np.ndarray) -> InteriorCSRAssembler:
        """Build static CSR scatter map for fast interior matrix assembly."""
        return InteriorCSRAssembler(self, free_dofs)

    def multigrid_spec(
        self, free_dofs: np.ndarray
    ) -> tuple[tuple[int, ...], tuple[str, ...]] | None:
        """Return (grid_shape, bc_types) if free_dofs matches a C-order subgrid."""
        if self.nx < 2:
            return None
        free = np.asarray(free_dofs, dtype=np.int64)
        if self.periodic_y:
            if free.shape == self.x_interior_dofs.shape and np.array_equal(
                free, self.x_interior_dofs
            ):
                return ((self.nx - 1, self.ny), ("dirichlet", "periodic"))
            return None
        if free.shape == self.all_interior_dofs.shape and np.array_equal(
            free, self.all_interior_dofs
        ):
            if self.ny < 2:
                return None
            return ((self.nx - 1, self.ny - 1), ("dirichlet", "dirichlet"))
        if free.shape == self.x_interior_dofs.shape and np.array_equal(
            free, self.x_interior_dofs
        ):
            return ((self.nx - 1, self.ny + 1), ("dirichlet", "neumann"))
        return None


def solve_poisson_1d(
    mesh: Mesh1D,
    eps_rel: float | np.ndarray,
    rhs: float | np.ndarray,
    phi_left: float = 0.0,
    phi_right: float = 0.0,
    prefactor: float = Q_OVER_EPS0,
    method: str = "auto",
) -> np.ndarray:
    """Solve -d/dx (eps_rel dphi/dx) = prefactor * rhs with Dirichlet BCs."""
    bc_dofs = np.array([mesh.left_dof, mesh.right_dof], dtype=np.int64)
    bc_vals = np.array([float(phi_left), float(phi_right)], dtype=float)
    solver = CachedPoissonSolver(
        mesh, eps_rel, bc_dofs, prefactor=prefactor, method=method
    )
    return solver.solve(rhs, bc_vals)


def solve_schrodinger_1d(
    mesh: Mesh1D,
    hb2m: float | np.ndarray,
    potential: float | np.ndarray,
    n_eigs: int | None = None,
    energy_cutoff: float | None = None,
    min_eigs: int = 6,
    method: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Solve 1D effective-mass Schrödinger equation with psi(x0)=psi(xf)=0."""
    solver = CachedSchrodingerSolver(mesh, hb2m, mesh.interior_dofs, method=method)
    return solver.solve(
        potential, n_eigs=n_eigs, energy_cutoff=energy_cutoff, min_eigs=min_eigs
    )


def solve_poisson_2d(
    mesh: Mesh2D,
    eps_rel: float | np.ndarray,
    rhs: float | np.ndarray,
    phi_left: float = 0.0,
    phi_right: float = 0.0,
    prefactor: float = Q_OVER_EPS0,
    method: str = "auto",
) -> np.ndarray:
    """Solve -div(eps_rel grad(phi)) = prefactor * rhs with Dirichlet BCs in x."""
    bc_dofs = np.concatenate([mesh.left_dofs, mesh.right_dofs])
    bc_vals = np.concatenate(
        [
            np.full(len(mesh.left_dofs), float(phi_left)),
            np.full(len(mesh.right_dofs), float(phi_right)),
        ]
    )
    solver = CachedPoissonSolver(
        mesh, eps_rel, bc_dofs, prefactor=prefactor, method=method
    )
    return solver.solve(rhs, bc_vals)


def solve_schrodinger_2d(
    mesh: Mesh2D,
    hb2m: float | np.ndarray,
    potential: float | np.ndarray,
    n_eigs: int | None = None,
    energy_cutoff: float | None = None,
    min_eigs: int = 6,
    dirichlet_all_boundaries: bool = False,
    method: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Solve 2D effective-mass Schrödinger equation with L2-normalized modes."""
    free_dofs = (
        mesh.all_interior_dofs if dirichlet_all_boundaries else mesh.x_interior_dofs
    )
    solver = CachedSchrodingerSolver(mesh, hb2m, free_dofs, method=method)
    return solver.solve(
        potential, n_eigs=n_eigs, energy_cutoff=energy_cutoff, min_eigs=min_eigs
    )
