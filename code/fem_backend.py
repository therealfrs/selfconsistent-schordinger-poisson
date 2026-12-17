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

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import constants as pc
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh, spsolve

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


class AndersonMixer:
    """Anderson acceleration (DIIS) mixer with safe damped-Picard fallback."""

    def __init__(self, alpha: float = 0.1, m_max: int = 5, reg: float = 1.0e-10):
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.alpha = float(alpha)
        self.m_max = int(m_max)
        self.reg = float(reg)
        self._x_hist: list[np.ndarray] = []
        self._r_hist: list[np.ndarray] = []

    def reset(self) -> None:
        self._x_hist.clear()
        self._r_hist.clear()

    def mix(self, x_in: np.ndarray, f_out: np.ndarray) -> np.ndarray:
        """Compute next iterate given current input x_in and model output f_out."""
        x_k = np.asarray(x_in, dtype=float).ravel()
        f_k = np.asarray(f_out, dtype=float).ravel()
        r_k = f_k - x_k

        self._x_hist.append(x_k.copy())
        self._r_hist.append(r_k.copy())
        if len(self._x_hist) > self.m_max + 1:
            self._x_hist.pop(0)
            self._r_hist.pop(0)

        m = len(self._r_hist) - 1
        if m == 0 or self.m_max <= 0:
            return x_k + self.alpha * r_k

        dX = np.column_stack(
            [self._x_hist[i + 1] - self._x_hist[i] for i in range(m)]
        )
        dR = np.column_stack(
            [self._r_hist[i + 1] - self._r_hist[i] for i in range(m)]
        )

        gram = dR.T @ dR
        gram_reg = gram + self.reg * (np.trace(gram) / m + 1.0e-30) * np.eye(m)
        rhs = dR.T @ r_k
        try:
            gamma = np.linalg.solve(gram_reg, rhs)
        except np.linalg.LinAlgError:
            return x_k + self.alpha * r_k

        # Guard against wild extrapolation; fall back to damped Picard if unstable.
        if not np.all(np.isfinite(gamma)) or np.linalg.norm(gamma, ord=1) > 20.0:
            return x_k + self.alpha * r_k

        x_bar = x_k - dX @ gamma
        r_bar = r_k - dR @ gamma
        return x_bar + self.alpha * r_bar


class Mesh1D:
    """1D interval mesh with P1 or P2 continuous Galerkin Lagrange elements."""

    def __init__(self, nx: int, x0: float = 0.0, xf: float = 1.0, degree: int = 2):
        if nx < 1:
            raise ValueError(f"nx must be >= 1, got {nx}")
        if xf <= x0:
            raise ValueError(f"xf ({xf}) must be > x0 ({x0})")
        if degree not in (1, 2):
            raise ValueError(f"degree must be 1 or 2, got {degree}")

        self.nx = int(nx)
        self.n_cells = self.nx
        self.x0 = float(x0)
        self.xf = float(xf)
        self.degree = int(degree)

        self.vertices = np.linspace(self.x0, self.xf, self.nx + 1)
        self.cell_lengths = np.diff(self.vertices)
        self.cell_midpoints = 0.5 * (self.vertices[:-1] + self.vertices[1:])
        self.subdomains = np.zeros(self.n_cells, dtype=np.int64)

        self.n_dof = self.nx * self.degree + 1
        self.dof_coords = np.linspace(self.x0, self.xf, self.n_dof)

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

    def cell_values_from_subdomains(self, table: dict[int, float] | list[float]) -> np.ndarray:
        """Map per-subdomain constants to per-cell array."""
        out = np.empty(self.n_cells, dtype=float)
        for cell_idx, sub_id in enumerate(self.subdomains):
            out[cell_idx] = table[int(sub_id)]
        return out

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

    def assemble_stiffness(self, coeff: float | np.ndarray = 1.0) -> sparse.csr_matrix:
        """Assemble int coeff(x) u'(x) v'(x) dx."""
        c_cell = self._to_cell_array(coeff)
        ref_k = np.einsum("qi,qj,q->ij", self._dphi, self._dphi, self._q_w)
        elem_mats = (c_cell / self.cell_lengths)[:, None, None] * ref_k[None, :, :]
        return self._assemble_bilinear(elem_mats)

    def assemble_mass(self, weight: float | np.ndarray = 1.0) -> sparse.csr_matrix:
        """Assemble int weight(x) u(x) v(x) dx."""
        w_cell = self._to_cell_array(weight)
        ref_m = np.einsum("qi,qj,q->ij", self._phi, self._phi, self._q_w)
        elem_mats = (w_cell * self.cell_lengths)[:, None, None] * ref_m[None, :, :]
        return self._assemble_bilinear(elem_mats)

    def assemble_potential(self, potential: float | np.ndarray) -> sparse.csr_matrix:
        """Assemble int V(x) u(x) v(x) dx for scalar, cellwise, or DOF-wise V."""
        arr = np.asarray(potential, dtype=float)
        if arr.ndim == 0 or len(arr) == self.n_cells:
            return self.assemble_mass(arr)
        if len(arr) != self.n_dof:
            raise ValueError(
                f"potential must be scalar, len {self.n_cells}, or len {self.n_dof}; got {len(arr)}"
            )
        # V_elem_q shape: (n_cells, n_q)
        V_q = arr[self.elem_dofs] @ self._phi.T
        elem_mats = np.einsum(
            "eq,qi,qj,q,e->eij",
            V_q,
            self._phi,
            self._phi,
            self._q_w,
            self.cell_lengths,
        )
        return self._assemble_bilinear(elem_mats)

    def assemble_load(self, rhs: float | np.ndarray) -> np.ndarray:
        """Assemble int rhs(x) v(x) dx for scalar, cellwise, or DOF-wise rhs."""
        arr = np.asarray(rhs, dtype=float)
        if arr.ndim == 0:
            arr = np.full(self.n_cells, float(arr), dtype=float)
        if len(arr) == self.n_cells:
            ref_l = np.einsum("qi,q->i", self._phi, self._q_w)
            elem_vecs = (arr * self.cell_lengths)[:, None] * ref_l[None, :]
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
        return float(np.sum(self.assemble_load(arr)))


class Mesh2D:
    """2D P1 triangular mesh on [x0, xf] x [y0, yf] with optional y-periodicity."""

    def __init__(
        self,
        nx: int,
        ny: int,
        x0: float = 0.0,
        xf: float = 1.0,
        y0: float = 0.0,
        yf: float = 1.0,
        periodic_y: bool = True,
    ):
        if nx < 1:
            raise ValueError(f"nx must be >= 1, got {nx}")
        if periodic_y and ny < 2:
            raise ValueError(f"ny must be >= 2 when periodic_y=True, got {ny}")
        if not periodic_y and ny < 1:
            raise ValueError(f"ny must be >= 1, got {ny}")
        if xf <= x0 or yf <= y0:
            raise ValueError("Domain must have xf > x0 and yf > y0")

        self.nx = int(nx)
        self.ny = int(ny)
        self.x0 = float(x0)
        self.xf = float(xf)
        self.y0 = float(y0)
        self.yf = float(yf)
        self.periodic_y = bool(periodic_y)

        xs = np.linspace(self.x0, self.xf, self.nx + 1)
        ys = np.linspace(self.y0, self.yf, self.ny + 1)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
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

    def mark_subdomains(self, bounds: list[tuple[float, float]]) -> np.ndarray:
        """Assign integer subdomain IDs based on cell x-midpoints."""
        self.subdomains.fill(0)
        xm = self.cell_midpoints[:, 0]
        for idx, (a, b) in enumerate(bounds):
            mask = (xm >= a) & (xm <= b)
            self.subdomains[mask] = idx
        return self.subdomains

    def cell_values_from_subdomains(self, table: dict[int, float] | list[float]) -> np.ndarray:
        out = np.empty(self.n_cells, dtype=float)
        for cell_idx, sub_id in enumerate(self.subdomains):
            out[cell_idx] = table[int(sub_id)]
        return out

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

    def assemble_stiffness(self, coeff: float | np.ndarray = 1.0) -> sparse.csr_matrix:
        """Assemble int coeff(x,y) grad(u) . grad(v) dA."""
        c_cell = self._to_cell_array(coeff)
        scale = c_cell / (4.0 * self.cell_areas)
        bb_cc = (
            self._b[:, :, None] * self._b[:, None, :]
            + self._c[:, :, None] * self._c[:, None, :]
        )
        elem_mats = scale[:, None, None] * bb_cc
        return self._assemble_bilinear(elem_mats)

    def assemble_mass(self, weight: float | np.ndarray = 1.0) -> sparse.csr_matrix:
        """Assemble int weight(x,y) u v dA."""
        w_cell = self._to_cell_array(weight)
        ref_m = np.array([[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]]) / 12.0
        elem_mats = (w_cell * self.cell_areas)[:, None, None] * ref_m[None, :, :]
        return self._assemble_bilinear(elem_mats)

    def assemble_potential(self, potential: float | np.ndarray) -> sparse.csr_matrix:
        """Assemble int V(x,y) u v dA for scalar, cellwise, or DOF-wise V."""
        arr = np.asarray(potential, dtype=float)
        if arr.ndim == 0 or len(arr) == self.n_cells:
            return self.assemble_mass(arr)
        if len(arr) != self.n_dof:
            raise ValueError(
                f"potential must be scalar, len {self.n_cells}, or len {self.n_dof}; got {len(arr)}"
            )
        # Exact P1 triple-product tensor T_ijk * (area / 60)
        T = np.ones((3, 3, 3), dtype=float)
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    if i == j == k:
                        T[i, j, k] = 6.0
                    elif i == j or i == k or j == k:
                        T[i, j, k] = 2.0
        v_elem = arr[self.elem_dofs]  # (n_cells, 3)
        elem_mats = (
            np.einsum("ek,ijk->eij", v_elem, T) * (self.cell_areas / 60.0)[:, None, None]
        )
        return self._assemble_bilinear(elem_mats)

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
            return self.assemble_mass(1.0) @ arr
        raise ValueError(
            f"rhs must be scalar, len {self.n_cells}, or len {self.n_dof}; got {len(arr)}"
        )

    def integrate(self, func_dof: np.ndarray) -> float:
        """Compute definite integral int_Omega f(x, y) dA."""
        return float(np.sum(self.assemble_load(np.asarray(func_dof, dtype=float))))


def _solve_dirichlet_linear(
    A: sparse.csr_matrix,
    b: np.ndarray,
    bc_dofs: np.ndarray,
    bc_vals: np.ndarray,
    n_dof: int,
) -> np.ndarray:
    """Solve A u = b with Dirichlet values u[bc_dofs] = bc_vals via lifting."""
    mask = np.ones(n_dof, dtype=bool)
    mask[bc_dofs] = False
    free = np.where(mask)[0]

    u = np.zeros(n_dof, dtype=float)
    u[bc_dofs] = bc_vals

    rhs_free = b[free] - A[free, :][:, bc_dofs] @ bc_vals
    u[free] = spsolve(A[free, :][:, free], rhs_free)
    return u


def _solve_generalized_eigenproblem(
    H: sparse.csr_matrix,
    M: sparse.csr_matrix,
    free_dofs: np.ndarray,
    n_dof: int,
    sigma: float,
    n_eigs: int | None = None,
    energy_cutoff: float | None = None,
    min_eigs: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve H psi = E M psi with psi = 0 on constrained DOFs and M-normalize."""
    H_int = H[free_dofs, :][:, free_dofs].tocsc()
    M_int = M[free_dofs, :][:, free_dofs].tocsc()
    n_int = len(free_dofs)
    if n_int == 0:
        raise ValueError("No free interior DOFs left after applying Dirichlet BCs")

    if energy_cutoff is None:
        k_req = min(n_int, n_eigs if n_eigs is not None else min_eigs)
        if n_int <= 64 or k_req >= n_int - 1:
            evals, evecs_int = eigh(H_int.toarray(), M_int.toarray())
            evals = evals[:k_req]
            evecs_int = evecs_int[:, :k_req]
        else:
            evals, evecs_int = eigsh(H_int, k=k_req, M=M_int, sigma=sigma, which="LM")
            order = np.argsort(evals)
            evals = evals[order]
            evecs_int = evecs_int[:, order]
    else:
        k_req = min(n_int, max(min_eigs, n_eigs or 0))
        while True:
            if n_int <= 64 or k_req >= n_int - 1:
                evals, evecs_int = eigh(H_int.toarray(), M_int.toarray())
                break
            evals, evecs_int = eigsh(H_int, k=k_req, M=M_int, sigma=sigma, which="LM")
            order = np.argsort(evals)
            evals = evals[order]
            evecs_int = evecs_int[:, order]
            if evals[-1] > energy_cutoff or k_req >= n_int - 1:
                break
            k_req = min(n_int - 1, max(k_req * 2, k_req + 4))

        keep = np.where(evals <= energy_cutoff)[0]
        if len(keep) == 0:
            # Always keep at least the ground state so downstream steps have >= 1 mode.
            keep = np.array([0], dtype=int)
        elif n_eigs is not None and len(keep) < min(n_eigs, len(evals)):
            keep = np.arange(min(n_eigs, len(evals)))
        evals = evals[keep]
        evecs_int = evecs_int[:, keep]

    # Scatter to full DOF vectors, exact M-normalize, and fix deterministic sign
    m_out = len(evals)
    psi_list = np.zeros((m_out, n_dof), dtype=float)
    for idx in range(m_out):
        psi = np.zeros(n_dof, dtype=float)
        psi[free_dofs] = evecs_int[:, idx]
        norm = float(np.sqrt(psi @ (M @ psi)))
        if norm > 0.0:
            psi /= norm
        max_idx = int(np.argmax(np.abs(psi)))
        if psi[max_idx] < 0.0:
            psi = -psi
        psi_list[idx] = psi

    return np.asarray(evals, dtype=float), psi_list


def solve_poisson_1d(
    mesh: Mesh1D,
    eps_rel: float | np.ndarray,
    rhs: float | np.ndarray,
    phi_left: float = 0.0,
    phi_right: float = 0.0,
    prefactor: float = Q_OVER_EPS0,
) -> np.ndarray:
    """Solve -d/dx (eps_rel dphi/dx) = prefactor * rhs with Dirichlet BCs."""
    A = mesh.assemble_stiffness(eps_rel)
    b = float(prefactor) * mesh.assemble_load(rhs)
    bc_dofs = np.array([mesh.left_dof, mesh.right_dof], dtype=np.int64)
    bc_vals = np.array([float(phi_left), float(phi_right)], dtype=float)
    return _solve_dirichlet_linear(A, b, bc_dofs, bc_vals, mesh.n_dof)


def solve_schrodinger_1d(
    mesh: Mesh1D,
    hb2m: float | np.ndarray,
    potential: float | np.ndarray,
    n_eigs: int | None = None,
    energy_cutoff: float | None = None,
    min_eigs: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve 1D effective-mass Schrödinger equation with psi(x0)=psi(xf)=0."""
    H = mesh.assemble_stiffness(hb2m) + mesh.assemble_potential(potential)
    M = mesh.assemble_mass(1.0)
    pot_arr = np.asarray(potential, dtype=float)
    v_min = float(np.min(pot_arr)) if pot_arr.size > 0 else 0.0
    return _solve_generalized_eigenproblem(
        H,
        M,
        mesh.interior_dofs,
        mesh.n_dof,
        sigma=v_min - 1.0,
        n_eigs=n_eigs,
        energy_cutoff=energy_cutoff,
        min_eigs=min_eigs,
    )


def solve_poisson_2d(
    mesh: Mesh2D,
    eps_rel: float | np.ndarray,
    rhs: float | np.ndarray,
    phi_left: float = 0.0,
    phi_right: float = 0.0,
    prefactor: float = Q_OVER_EPS0,
) -> np.ndarray:
    """Solve -div(eps_rel grad(phi)) = prefactor * rhs with Dirichlet BCs in x."""
    A = mesh.assemble_stiffness(eps_rel)
    b = float(prefactor) * mesh.assemble_load(rhs)
    bc_dofs = np.concatenate([mesh.left_dofs, mesh.right_dofs])
    bc_vals = np.concatenate(
        [
            np.full(len(mesh.left_dofs), float(phi_left)),
            np.full(len(mesh.right_dofs), float(phi_right)),
        ]
    )
    return _solve_dirichlet_linear(A, b, bc_dofs, bc_vals, mesh.n_dof)


def solve_schrodinger_2d(
    mesh: Mesh2D,
    hb2m: float | np.ndarray,
    potential: float | np.ndarray,
    n_eigs: int | None = None,
    energy_cutoff: float | None = None,
    min_eigs: int = 6,
    dirichlet_all_boundaries: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve 2D effective-mass Schrödinger equation with L2-normalized modes."""
    H = mesh.assemble_stiffness(hb2m) + mesh.assemble_potential(potential)
    M = mesh.assemble_mass(1.0)
    pot_arr = np.asarray(potential, dtype=float)
    v_min = float(np.min(pot_arr)) if pot_arr.size > 0 else 0.0
    free_dofs = (
        mesh.all_interior_dofs if dirichlet_all_boundaries else mesh.x_interior_dofs
    )
    return _solve_generalized_eigenproblem(
        H,
        M,
        free_dofs,
        mesh.n_dof,
        sigma=v_min - 1.0,
        n_eigs=n_eigs,
        energy_cutoff=energy_cutoff,
        min_eigs=min_eigs,
    )
