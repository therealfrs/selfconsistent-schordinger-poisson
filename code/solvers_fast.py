"""Cached, warm-started, and geometric-multigrid-accelerated 1D/2D/3D FEM solvers.

Provides:
- ``CachedPoissonSolver``: pre-assembles stiffness/coupling/mass operators and
  dispatches between 1D banded Cholesky, 2D/3D cached SuperLU, and geometric
  multigrid preconditioned CG with warm-starting.
- ``CachedSchrodingerSolver``: updates the Hamiltonian in-place on a static
  interior CSR sparsity pattern and dispatches between dense ``eigh``, 1D
  banded Cholesky shift-invert ``eigsh``, 2D/3D shift-invert ``eigsh``, and
  MG-preconditioned block LOBPCG with Rayleigh-Ritz polishing and warm-starts.
- ``AndersonMixer``: ring-buffered Anderson DIIS mixer with damped-Picard
  fallback (zero per-step ``column_stack`` allocation).
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy import constants as pc
from scipy import sparse
from scipy.linalg import cho_solve_banded, cholesky_banded, eigh, eigh_tridiagonal, lapack
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh, lobpcg, splu

if __package__:
    from .multigrid import GeometricMultigrid, pcg_solve
else:
    from multigrid import GeometricMultigrid, pcg_solve

Q_OVER_EPS0 = float(pc.e / (pc.epsilon_0 * 1e-10))


class AndersonMixer:
    """Anderson acceleration (DIIS) mixer with ring-buffered history."""

    def __init__(self, alpha: float = 0.1, m_max: int = 5, reg: float = 1.0e-10):
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.alpha = float(alpha)
        self.m_max = int(m_max)
        self.reg = float(reg)

        self._x_prev: np.ndarray | None = None
        self._r_prev: np.ndarray | None = None
        self._dX_buf: np.ndarray | None = None
        self._dR_buf: np.ndarray | None = None
        self._count: int = 0
        self._head: int = 0

    def reset(self) -> None:
        self._x_prev = None
        self._r_prev = None
        self._count = 0
        self._head = 0

    def mix(self, x_in: np.ndarray, f_out: np.ndarray) -> np.ndarray:
        """Compute next iterate given current input x_in and model output f_out."""
        x_k = np.asarray(x_in, dtype=float).ravel()
        f_k = np.asarray(f_out, dtype=float).ravel()
        r_k = f_k - x_k

        if self.m_max <= 0:
            return x_k + self.alpha * r_k

        n = x_k.shape[0]
        if self._x_prev is None:
            if self._dX_buf is None or self._dX_buf.shape != (self.m_max, n):
                self._dX_buf = np.empty((self.m_max, n), dtype=float)
                self._dR_buf = np.empty((self.m_max, n), dtype=float)
            self._x_prev = x_k.copy()
            self._r_prev = r_k.copy()
            return x_k + self.alpha * r_k

        if self._x_prev.shape[0] != n:
            raise ValueError(
                f"Vector length changed from {self._x_prev.shape[0]} to {n}; call reset() first."
            )

        slot = self._head
        np.subtract(x_k, self._x_prev, out=self._dX_buf[slot])
        np.subtract(r_k, self._r_prev, out=self._dR_buf[slot])
        np.copyto(self._x_prev, x_k)
        np.copyto(self._r_prev, r_k)

        self._head = (slot + 1) % self.m_max
        if self._count < self.m_max:
            self._count += 1

        m = self._count
        dX_view = self._dX_buf[:m]
        dR_view = self._dR_buf[:m]

        gram = dR_view @ dR_view.T
        gram_reg = gram + self.reg * (np.trace(gram) / m + 1.0e-30) * np.eye(m)
        rhs = dR_view @ r_k
        try:
            gamma = np.linalg.solve(gram_reg, rhs)
        except np.linalg.LinAlgError:
            return x_k + self.alpha * r_k

        # Guard against wild extrapolation; fall back to damped Picard if unstable.
        if not np.all(np.isfinite(gamma)) or np.linalg.norm(gamma, ord=1) > 20.0:
            return x_k + self.alpha * r_k

        x_bar = x_k - gamma @ dX_view
        r_bar = r_k - gamma @ dR_view
        return x_bar + self.alpha * r_bar


class CachedPoissonSolver:
    """Pre-factored / MG-preconditioned solver for variable-permittivity Poisson."""

    def __init__(
        self,
        mesh,
        eps_rel: float | np.ndarray,
        bc_dofs: np.ndarray,
        prefactor: float = Q_OVER_EPS0,
        nd_cell: float | np.ndarray | None = None,
        method: str = "auto",
        rtol: float = 1.0e-12,
    ):
        if method not in ("auto", "banded", "direct", "mg_pcg"):
            raise ValueError(
                f"Unknown Poisson solver method {method!r}; "
                "expected 'auto', 'banded', 'direct', or 'mg_pcg'."
            )

        self.mesh = mesh
        self.prefactor = float(prefactor)
        self.method = str(method)
        self.rtol = float(rtol)

        self._bc_dofs = np.asarray(bc_dofs, dtype=np.int64).ravel()
        mask = np.ones(mesh.n_dof, dtype=bool)
        if len(self._bc_dofs) > 0:
            mask[self._bc_dofs] = False
        self._free = np.where(mask)[0]
        self._n_free = len(self._free)

        A = mesh.assemble_stiffness(eps_rel).tocsr()
        self.A_free = A[self._free, :][:, self._free].tocsr()
        self.A_fb = A[self._free, :][:, self._bc_dofs].tocsr()

        M = mesh.unit_mass_matrix().tocsr()
        self.M_free = M[self._free, :].tocsr()
        self._ones_load_free = np.asarray(self.M_free.sum(axis=1)).ravel()

        if nd_cell is not None:
            self.b_nd_free: np.ndarray | None = (
                self.prefactor
                * np.asarray(mesh.assemble_load(nd_cell), dtype=float)[self._free]
            )
        else:
            self.b_nd_free = None

        self._cb: np.ndarray | None = None
        self._lu = None
        self._mg: GeometricMultigrid | None = None
        self._M_op: LinearOperator | None = None
        self._x0: np.ndarray | None = None
        self._is_jacobi_pcg = False

        if self._n_free == 0:
            self.backend = "trivial"
            return

        dim = int(getattr(mesh, "dim", 1))
        if method == "auto":
            if dim == 1:
                resolved = "banded"
            elif dim == 2:
                resolved = "direct" if self._n_free <= 20_000 else "mg_pcg"
            elif dim == 3:
                resolved = "direct" if self._n_free <= 4_000 else "mg_pcg"
            else:
                resolved = "direct"
        else:
            resolved = method

        if resolved == "banded":
            self._init_banded()
        elif resolved == "direct":
            self._init_direct()
        else:
            self._init_mg_pcg(allow_direct_fallback=(method == "auto"))

    def _init_banded(self) -> None:
        coo = self.A_free.tocoo()
        lower_mask = coo.row >= coo.col
        rows = coo.row[lower_mask]
        cols = coo.col[lower_mask]
        bw = int(np.max(rows - cols)) if len(rows) > 0 else 0
        if getattr(self.mesh, "dim", 1) == 1 and hasattr(self.mesh, "degree"):
            bw = max(bw, int(self.mesh.degree))
        ab = np.zeros((bw + 1, self._n_free), dtype=float)
        ab[rows - cols, cols] = coo.data[lower_mask]
        self._cb = cholesky_banded(ab, lower=True)
        self.backend = "banded"

    def _init_direct(self) -> None:
        self._lu = splu(self.A_free.tocsc(), permc_spec="MMD_AT_PLUS_A")
        self.backend = "direct"

    def _init_mg_pcg(self, allow_direct_fallback: bool) -> None:
        spec = (
            self.mesh.multigrid_spec(self._free)
            if hasattr(self.mesh, "multigrid_spec")
            else None
        )
        if spec is not None:
            grid_shape, bc_types = spec
            self._mg = GeometricMultigrid(self.A_free, grid_shape, bc_types)
            self._M_op = self._mg.as_linear_operator()
            self.backend = "mg_pcg"
            return

        if allow_direct_fallback and self._n_free <= 50_000:
            self._init_direct()
            return

        diag = self.A_free.diagonal()
        d_inv = np.where(diag > 1.0e-30, 1.0 / np.maximum(diag, 1.0e-30), 1.0)
        self._M_op = LinearOperator(
            (self._n_free, self._n_free),
            matvec=lambda x: d_inv * x,
            matmat=lambda X: d_inv[:, None] * X,
            dtype=float,
        )
        self._is_jacobi_pcg = True
        self.backend = "mg_pcg"

    def reset_warm_start(self) -> None:
        self._x0 = None

    def _solve_free(self, b_free: np.ndarray, bc_vals: float | np.ndarray) -> np.ndarray:
        bc_arr = np.asarray(bc_vals, dtype=float)
        if bc_arr.ndim == 0:
            bc_arr = np.full(len(self._bc_dofs), float(bc_arr), dtype=float)
        else:
            bc_arr = bc_arr.ravel()
            if len(bc_arr) != len(self._bc_dofs):
                raise ValueError(
                    f"Expected {len(self._bc_dofs)} bc_vals, got {len(bc_arr)}"
                )

        u = np.zeros(self.mesh.n_dof, dtype=float)
        if len(self._bc_dofs) > 0:
            u[self._bc_dofs] = bc_arr

        if self._n_free == 0:
            return u

        rhs_free = b_free - (self.A_fb @ bc_arr if len(self._bc_dofs) > 0 else 0.0)

        if self.backend == "banded":
            phi_free = cho_solve_banded((self._cb, True), rhs_free)
        elif self.backend == "direct":
            phi_free = self._lu.solve(rhs_free)
        else:
            maxiter = 60 if not self._is_jacobi_pcg else max(1000, 4 * self._n_free)
            phi_free, info = pcg_solve(
                self.A_free,
                rhs_free,
                M=self._M_op,
                x0=self._x0,
                rtol=self.rtol,
                maxiter=maxiter,
            )
            rel_res = float(info.get("rel_residual", 1.0))
            if (not info.get("converged", False) and rel_res > max(100.0 * self.rtol, 1.0e-9)) or not np.all(np.isfinite(phi_free)):
                retry_maxiter = 200 if not self._is_jacobi_pcg else max(1000, 4 * self._n_free)
                phi_free, info = pcg_solve(
                    self.A_free,
                    rhs_free,
                    M=self._M_op,
                    x0=None,
                    rtol=self.rtol,
                    maxiter=retry_maxiter,
                )
                if (not info.get("converged", False) and float(info.get("rel_residual", 1.0)) > max(100.0 * self.rtol, 1.0e-8)) and self._n_free <= 50_000:
                    if self._lu is None:
                        self._lu = splu(self.A_free.tocsc(), permc_spec="MMD_AT_PLUS_A")
                    phi_free = self._lu.solve(rhs_free)
            self._x0 = phi_free.copy()

        u[self._free] = phi_free
        return u

    def solve(self, rhs: float | np.ndarray, bc_vals: float | np.ndarray) -> np.ndarray:
        """Solve Poisson with scalar, cellwise, or DOF-wise rhs and Dirichlet bc_vals."""
        arr = np.asarray(rhs, dtype=float)
        if arr.ndim == 0:
            b_free = self.prefactor * float(arr) * self._ones_load_free
        elif arr.ndim == 1 and len(arr) == self.mesh.n_dof and self.mesh.n_cells != self.mesh.n_dof:
            b_free = self.prefactor * (self.M_free @ arr)
        elif arr.ndim == 1 and len(arr) == self.mesh.n_cells:
            b_free = (
                self.prefactor
                * np.asarray(self.mesh.assemble_load(arr), dtype=float)[self._free]
            )
        elif arr.ndim == 1 and len(arr) == self.mesh.n_dof:
            b_free = self.prefactor * (self.M_free @ arr)
        else:
            raise ValueError(
                f"rhs must be scalar, len {self.mesh.n_cells}, or len {self.mesh.n_dof}; "
                f"got shape {arr.shape}"
            )
        return self._solve_free(b_free, bc_vals)

    def solve_from_density(
        self, n_dof: np.ndarray, bc_vals: float | np.ndarray
    ) -> np.ndarray:
        """Solve Poisson for RHS = prefactor * (nd_cell - n_dof) without mass solve."""
        if self.b_nd_free is None:
            raise ValueError(
                "CachedPoissonSolver requires nd_cell to be set at initialization "
                "to use solve_from_density()."
            )
        n_arr = np.asarray(n_dof, dtype=float).ravel()
        if len(n_arr) != self.mesh.n_dof:
            raise ValueError(f"Expected n_dof of length {self.mesh.n_dof}, got {len(n_arr)}")
        b_free = self.b_nd_free - self.prefactor * (self.M_free @ n_arr)
        return self._solve_free(b_free, bc_vals)


class CachedSchrodingerSolver:
    """In-place Hamiltonian updater with cached warm-started eigensolvers."""

    def __init__(
        self,
        mesh,
        hb2m: float | np.ndarray,
        free_dofs: np.ndarray,
        method: str = "auto",
        tol: float = 1.0e-10,
    ):
        if method not in ("auto", "banded", "shift_invert", "lobpcg", "dense"):
            raise ValueError(
                f"Unknown Schrödinger solver method {method!r}; "
                "expected 'auto', 'banded', 'shift_invert', 'lobpcg', or 'dense'."
            )

        self.mesh = mesh
        self.method = str(method)
        self.tol = float(tol)

        self._free_dofs = np.asarray(free_dofs, dtype=np.int64).ravel()
        self._n_int = len(self._free_dofs)
        if self._n_int == 0:
            raise ValueError("No free interior DOFs left after applying Dirichlet BCs")

        self._asm = mesh.make_interior_assembler(self._free_dofs)
        self._T_data = np.asarray(self._asm.assemble_stiffness_data(hb2m), dtype=float)
        self._M_data = np.asarray(self._asm.assemble_mass_data(1.0), dtype=float)
        self._M_int = self._asm.to_csr(self._M_data.copy())
        self._H_int = self._asm.to_csr(self._T_data.copy())

        # Precompute CSR -> lower-banded scatter for 1D banded Cholesky shift-invert.
        self._band_ready = False
        if getattr(mesh, "dim", 1) == 1 or method == "banded":
            indptr = self._asm.indptr
            indices = self._asm.indices
            row_idx = np.repeat(np.arange(self._n_int, dtype=np.int64), np.diff(indptr))
            lower_mask = row_idx >= indices
            self._band_pos = np.flatnonzero(lower_mask)
            self._band_r = row_idx[self._band_pos] - indices[self._band_pos]
            self._band_c = indices[self._band_pos]
            self._band_bw = int(np.max(self._band_r)) if len(self._band_r) > 0 else 0
            if getattr(mesh, "dim", 1) == 1 and hasattr(mesh, "degree"):
                self._band_bw = max(self._band_bw, int(mesh.degree))
            self._band_ready = True

        self._last_k_hint: int | None = None
        self._last_evecs_int: np.ndarray | None = None
        self._last_e0: float | None = None
        self._prev_V: np.ndarray | None = None
        self._lan_buf: tuple[np.ndarray, np.ndarray] | None = None

        self._mg: GeometricMultigrid | None = None
        self._mg_op: LinearOperator | None = None
        self._V_mg: np.ndarray | None = None
        self._sigma_mg: float | None = None
        self._mg_unavailable = False

    def reset_warm_start(self) -> None:
        self._last_k_hint = None
        self._last_evecs_int = None
        self._last_e0 = None
        self._prev_V = None

    def _select_backend(self, k_req: int) -> str:
        if self.method == "dense" or self._n_int <= 64 or k_req >= self._n_int - 1:
            return "dense"
        if self.method != "auto":
            return self.method
        dim = int(getattr(self.mesh, "dim", 1))
        if dim == 1:
            return "banded"
        if dim == 2:
            return "shift_invert" if self._n_int <= 8_000 else "lobpcg"
        if dim == 3:
            return "shift_invert" if self._n_int <= 1_000 else "lobpcg"
        return "shift_invert"

    def _build_v0_1d(self, k_target: int = 0) -> np.ndarray:
        det_seed = np.sin(np.arange(1, self._n_int + 1, dtype=float) * 1.234567)
        if self._last_evecs_int is None or self._last_evecs_int.shape[0] != self._n_int:
            return det_seed
        m_prev = self._last_evecs_int.shape[1]
        weights = 1.0 / (1.0 + 0.3 * np.arange(m_prev, dtype=float))
        v0 = self._last_evecs_int @ weights
        if m_prev < k_target:
            v0 = v0 + 1.0e-3 * float(np.linalg.norm(v0) + 1.0) * det_seed
        return v0

    def _solve_dense(self) -> tuple[np.ndarray, np.ndarray]:
        evals, evecs = eigh(self._H_int.toarray(), self._M_int.toarray())
        order = np.argsort(evals)
        return np.asarray(evals[order], dtype=float), np.asarray(
            evecs[:, order], dtype=float
        )

    def _thick_restart_si_lanczos(
        self,
        solve_S,
        k_solve: int,
        k_target: int,
        sigma_si: float,
        v0: np.ndarray,
        tol: float,
        warm: bool,
        energy_cutoff: float | None = None,
        max_restarts: int = 30,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Row-major Thick-Restart Shift-Invert Lanczos in the M-inner product."""
        n = self._n_int
        m_max = min(n, max(2 * k_solve + 2, 16))
        if (
            self._lan_buf is None
            or self._lan_buf[0].shape[1] != n
            or self._lan_buf[0].shape[0] < m_max + 1
        ):
            self._lan_buf = (
                np.empty((m_max + 1, n), dtype=float),
                np.empty((m_max + 1, n), dtype=float),
            )
        Q, MQ = self._lan_buf

        mq0 = self._M_int @ v0
        nrm = float(np.sqrt(max(float(v0 @ mq0), 1.0e-300)))
        Q[0] = v0 / nrm
        MQ[0] = mq0 / nrm

        alpha = np.zeros(m_max, dtype=float)
        beta = np.zeros(m_max, dtype=float)
        r_keep = 0
        arrow_diag: np.ndarray | None = None
        arrow_col: np.ndarray | None = None

        check_pts = (
            {
                min(m_max, k_solve + 1),
                min(m_max, k_solve + 3),
                min(m_max, k_solve + 6),
                m_max,
            }
            if warm
            else {m_max}
        )

        def _solve_proj(m_cur: int) -> tuple[np.ndarray, np.ndarray]:
            if r_keep == 0:
                if m_cur < 2:
                    return alpha[:1].copy(), np.ones((1, 1), dtype=float)
                return eigh_tridiagonal(
                    alpha[:m_cur], beta[: m_cur - 1], check_finite=False
                )
            T = np.zeros((m_cur, m_cur), dtype=float)
            idx_r = np.arange(r_keep)
            T[idx_r, idx_r] = arrow_diag
            T[r_keep, :r_keep] = arrow_col
            T[:r_keep, r_keep] = arrow_col
            idx = np.arange(r_keep, m_cur)
            T[idx, idx] = alpha[r_keep:m_cur]
            if m_cur - r_keep > 1:
                off = np.arange(r_keep, m_cur - 1)
                T[off, off + 1] = beta[r_keep : m_cur - 1]
                T[off + 1, off] = beta[r_keep : m_cur - 1]
            return np.linalg.eigh(T)

        def _converged_pack(
            m_cur: int, bj: float, evals_mu: np.ndarray, C: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray] | None:
            res_mu = abs(bj) * np.abs(C[-1, :k_solve])
            rel_mu = res_mu / np.maximum(np.abs(evals_mu[:k_solve]), 1.0e-30)
            if np.max(rel_mu) <= tol or m_cur == n:
                evals_E = sigma_si + 1.0 / np.where(
                    np.abs(evals_mu[:m_cur]) > 1.0e-30, evals_mu[:m_cur], 1.0e-30
                )
                e_ord = np.argsort(evals_E)[:k_solve]
                return evals_E[e_ord], (C[:, e_ord].T @ Q[:m_cur]).T
            return None

        evals_mu = np.empty(0, dtype=float)
        C = np.empty((0, 0), dtype=float)
        m_eff = m_max

        for _ in range(max_restarts):
            m_eff = m_max
            for j in range(r_keep, m_max):
                w = solve_S(MQ[j])
                if j == r_keep and r_keep > 0:
                    proj_r = MQ[:r_keep] @ w
                    w = w - proj_r @ Q[:r_keep]
                    aj = float(w @ MQ[j])
                    w = w - aj * Q[j]
                    alpha[j] = aj
                else:
                    aj = float(w @ MQ[j])
                    alpha[j] = aj
                    if j > r_keep:
                        w = w - aj * Q[j] - beta[j - 1] * Q[j - 1]
                    else:
                        w = w - aj * Q[j]

                if j > 0:
                    w_norm_pre = float(w @ w)
                    c1 = MQ[: j + 1] @ w
                    w = w - c1 @ Q[: j + 1]
                    # DGKS second pass only if significant cancellation occurred.
                    if float(w @ w) < 0.5 * w_norm_pre:
                        c2 = MQ[: j + 1] @ w
                        w = w - c2 @ Q[: j + 1]

                mw = self._M_int @ w
                b_sq = float(w @ mw)
                if b_sq <= 1.0e-28:
                    if j + 1 < k_solve:
                        w = np.sin(
                            np.arange(1, n + 1, dtype=float)
                            * (1.234567 + 0.37 * (j + 1))
                        )
                        c1 = MQ[: j + 1] @ w
                        w = w - c1 @ Q[: j + 1]
                        c2 = MQ[: j + 1] @ w
                        w = w - c2 @ Q[: j + 1]
                        mw = self._M_int @ w
                        b_sq = float(w @ mw)
                    if b_sq <= 1.0e-28:
                        m_eff = j + 1
                        break

                bj = float(np.sqrt(b_sq))
                beta[j] = bj
                Q[j + 1] = w / bj
                MQ[j + 1] = mw / bj

                if (j + 1) in check_pts and (j + 1) >= k_solve:
                    m_cur = j + 1
                    evals_mu, C = _solve_proj(m_cur)
                    order = np.argsort(np.abs(evals_mu))[::-1]
                    evals_mu = evals_mu[order]
                    C = C[:, order]
                    pack = _converged_pack(m_cur, bj, evals_mu, C)
                    if pack is not None:
                        return pack
            else:
                if m_eff not in check_pts or m_eff < k_solve:
                    evals_mu, C = _solve_proj(m_eff)
                    order = np.argsort(np.abs(evals_mu))[::-1]
                    evals_mu = evals_mu[order]
                    C = C[:, order]
                    if m_eff >= k_solve:
                        bn = float(beta[m_eff - 1]) if m_eff == m_max else 0.0
                        pack = _converged_pack(m_eff, bn, evals_mu, C)
                        if pack is not None:
                            return pack

            if m_eff < m_max:
                evals_mu, C = _solve_proj(m_eff)
                order = np.argsort(np.abs(evals_mu))[::-1]
                evals_mu = evals_mu[order]
                C = C[:, order]
                evals_E = sigma_si + 1.0 / np.where(
                    np.abs(evals_mu[:m_eff]) > 1.0e-30, evals_mu[:m_eff], 1.0e-30
                )
                e_ord = np.argsort(evals_E)[:k_solve]
                return evals_E[e_ord], (C[:, e_ord].T @ Q[:m_eff]).T

            r_keep = min(k_solve + 3, m_eff - 2)
            Q[:r_keep] = C[:, :r_keep].T @ Q[:m_eff]
            MQ[:r_keep] = C[:, :r_keep].T @ MQ[:m_eff]
            Q[r_keep] = Q[m_eff]
            MQ[r_keep] = MQ[m_eff]
            arrow_diag = evals_mu[:r_keep]
            arrow_col = beta[m_eff - 1] * C[-1, :r_keep]

        return None

    def _solve_banded_shift_invert(
        self,
        k_req: int,
        sigma_si: float,
        v_min: float,
        energy_cutoff: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self._band_ready or sigma_si >= v_min:
            return self._solve_shift_invert(k_req, sigma_si, v_min, energy_cutoff)

        s_data = self._H_int.data - sigma_si * self._M_data
        ab = np.zeros((self._band_bw + 1, self._n_int), dtype=float)
        ab[self._band_r, self._band_c] = s_data[self._band_pos]
        try:
            cb = cholesky_banded(ab, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return self._solve_shift_invert(k_req, sigma_si, v_min, energy_cutoff)

        dpbtrs = lapack.get_lapack_funcs("pbtrs", (cb,))

        def solve_S(x: np.ndarray) -> np.ndarray:
            out, _ = dpbtrs(cb, x, lower=True, overwrite_b=False)
            return out

        warm = (
            self._last_evecs_int is not None
            and self._last_evecs_int.shape[0] == self._n_int
        )
        k_solve = (
            min(self._n_int - 1, k_req + (1 if warm else 2))
            if self._n_int > 2
            else k_req
        )
        v0 = self._build_v0_1d(k_solve)
        tol_l = max(self.tol, 3.0e-8) if warm else min(self.tol, 1.0e-9)
        pack = self._thick_restart_si_lanczos(
            solve_S, k_solve, k_req, sigma_si, v0, tol=tol_l, warm=warm, energy_cutoff=energy_cutoff
        )
        if pack is not None:
            return pack

        opinv = LinearOperator(
            (self._n_int, self._n_int),
            matvec=solve_S,
            matmat=solve_S,
            dtype=float,
        )
        try:
            evals, evecs = eigsh(
                self._H_int,
                k=k_solve,
                M=self._M_int,
                sigma=sigma_si,
                which="LM",
                OPinv=opinv,
                v0=v0,
                tol=0,
            )
        except ArpackNoConvergence:
            evals, evecs = eigsh(
                self._H_int,
                k=k_solve,
                M=self._M_int,
                sigma=sigma_si,
                which="LM",
                OPinv=opinv,
                v0=None,
                ncv=min(self._n_int, max(3 * k_solve + 1, 30)),
                maxiter=max(1000, 10 * self._n_int),
                tol=0,
            )
        order = np.argsort(evals)
        return np.asarray(evals[order], dtype=float), np.asarray(
            evecs[:, order], dtype=float
        )

    def _solve_shift_invert(
        self,
        k_req: int,
        sigma_si: float,
        v_min: float = float("inf"),
        energy_cutoff: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        dim = int(getattr(self.mesh, "dim", 1))
        warm = (
            self._last_evecs_int is not None
            and self._last_evecs_int.shape[0] == self._n_int
        )
        pad = 4 if (dim >= 3 and self._n_int > 6) else (1 if warm else 2)
        k_solve = min(self._n_int - 1, k_req + pad) if self._n_int > 2 else k_req
        v0 = self._build_v0_1d(k_solve)
        if dim >= 2 and warm:
            det = np.sin(np.arange(1, self._n_int + 1, dtype=float) * 1.234567)
            weight = 0.1 if dim >= 3 else 0.05
            v0 = v0 + weight * float(np.linalg.norm(v0) + 1.0) * det

        lu = splu(
            self._asm.to_csr(self._H_int.data - sigma_si * self._M_data).tocsc(),
            permc_spec="MMD_AT_PLUS_A",
        )
        if (dim == 1 or warm) and (
            sigma_si < v_min or (dim == 2 and getattr(self, "_sigma_safe", False))
        ):
            if dim >= 3:
                tol_l = min(self.tol, 1.0e-11)
            else:
                tol_l = min(self.tol, 2.0e-9) if warm else min(self.tol, 1.0e-9)
            pack = self._thick_restart_si_lanczos(
                lu.solve,
                k_solve,
                k_req,
                sigma_si,
                v0,
                tol=tol_l,
                warm=(warm and dim < 3),
                energy_cutoff=energy_cutoff,
            )
            if pack is not None:
                return pack

        opinv = LinearOperator(
            (self._n_int, self._n_int),
            matvec=lu.solve,
            matmat=lu.solve,
            dtype=float,
        )
        try:
            evals, evecs = eigsh(
                self._H_int,
                k=k_solve,
                M=self._M_int,
                sigma=sigma_si,
                which="LM",
                OPinv=opinv,
                v0=v0,
                tol=0,
            )
        except ArpackNoConvergence:
            evals, evecs = eigsh(
                self._H_int,
                k=k_solve,
                M=self._M_int,
                sigma=sigma_si,
                which="LM",
                OPinv=opinv,
                v0=None,
                ncv=min(self._n_int, max(3 * k_solve + 1, 30)),
                maxiter=max(1000, 10 * self._n_int),
                tol=0,
            )
        order = np.argsort(evals)
        return np.asarray(evals[order], dtype=float), np.asarray(
            evecs[:, order], dtype=float
        )

    def _get_lobpcg_preconditioner(
        self, pot_arr: np.ndarray, v_min: float, v_span: float
    ) -> LinearOperator:
        if not self._mg_unavailable and self._mg is None:
            spec = (
                self.mesh.multigrid_spec(self._free_dofs)
                if hasattr(self.mesh, "multigrid_spec")
                else None
            )
            if spec is None:
                self._mg_unavailable = True
            else:
                grid_shape, bc_types = spec
                sigma_mg = v_min - max(0.05, 0.1 * max(v_span, 1.0))
                S_data = self._H_int.data - sigma_mg * self._M_data
                S = self._asm.to_csr(S_data)
                self._mg = GeometricMultigrid(S, grid_shape, bc_types)
                self._mg_op = self._mg.as_linear_operator()
                self._V_mg = pot_arr.copy()
                self._sigma_mg = sigma_mg

        if self._mg is not None:
            need_update = (
                self._V_mg is None
                or pot_arr.shape != self._V_mg.shape
                or float(np.max(np.abs(pot_arr - self._V_mg))) > 0.05
                or (v_min - 0.01 < self._sigma_mg)
            )
            if need_update:
                if v_min - 0.01 < self._sigma_mg:
                    self._sigma_mg = v_min - max(0.05, 0.1 * max(v_span, 1.0))
                S_data = self._H_int.data - self._sigma_mg * self._M_data
                S = self._asm.to_csr(S_data)
                self._mg.update_operator(S)
                self._V_mg = pot_arr.copy()
            return self._mg_op

        sigma_j = v_min - max(0.05, 0.1 * max(v_span, 1.0))
        diag = self._H_int.diagonal() - sigma_j * self._M_int.diagonal()
        d_inv = 1.0 / np.maximum(diag, 1.0e-30)
        return LinearOperator(
            (self._n_int, self._n_int),
            matvec=lambda x: d_inv * x,
            matmat=lambda X: d_inv[:, None] * X,
            dtype=float,
        )

    def _build_lobpcg_initial_block(
        self, k_block: int, warm_block: np.ndarray | None
    ) -> np.ndarray:
        n_int = self._n_int
        X0 = np.empty((n_int, k_block), dtype=float)
        n_take = 0
        if warm_block is not None and warm_block.shape[0] == n_int:
            n_take = min(warm_block.shape[1], k_block)
            X0[:, :n_take] = warm_block[:, :n_take]

        if n_take < k_block:
            rng = np.random.default_rng(202405)
            n_new = k_block - n_take
            extra = rng.standard_normal((n_int, n_new))
            if n_take == 0:
                extra[:, 0] += 1.0
                X0, _ = np.linalg.qr(extra, mode="reduced")
                return X0

            # Orthogonalize new columns against warm-start subspace in M-inner product.
            X0[:, n_take:] = extra
            for j in range(n_take, k_block):
                v = X0[:, j]
                for _ in range(2):
                    mv = self._M_int @ v
                    proj = X0[:, :j].T @ mv
                    v = v - X0[:, :j] @ proj
                norm_m = float(np.sqrt(max(float(v @ (self._M_int @ v)), 0.0)))
                if norm_m > 1.0e-14:
                    X0[:, j] = v / norm_m
                else:
                    v_fb = rng.standard_normal(n_int)
                    for _ in range(2):
                        v_fb = v_fb - X0[:, :j] @ (X0[:, :j].T @ (self._M_int @ v_fb))
                    X0[:, j] = v_fb / float(np.sqrt(float(v_fb @ (self._M_int @ v_fb))))
        return X0

    def _rayleigh_ritz_polish(
        self, X: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        HX = self._H_int @ X
        MX = self._M_int @ X
        H_sub = 0.5 * (X.T @ HX + (X.T @ HX).T)
        M_sub = 0.5 * (X.T @ MX + (X.T @ MX).T)
        try:
            evals_rr, C = eigh(H_sub, M_sub)
        except np.linalg.LinAlgError:
            Q, _ = np.linalg.qr(X, mode="reduced")
            HX = self._H_int @ Q
            MX = self._M_int @ Q
            H_sub = 0.5 * (Q.T @ HX + (Q.T @ HX).T)
            M_sub = 0.5 * (Q.T @ MX + (Q.T @ MX).T)
            evals_rr, C = eigh(H_sub, M_sub)
            X = Q
        order = np.argsort(evals_rr)
        evals_rr = np.asarray(evals_rr[order], dtype=float)
        C = np.asarray(C[:, order], dtype=float)
        evecs_rr = X @ C
        hx_rr = HX @ C
        mx_rr = MX @ C
        return evals_rr, evecs_rr, hx_rr, mx_rr

    def _solve_lobpcg(
        self,
        k_req: int,
        pot_arr: np.ndarray,
        v_min: float,
        v_span: float,
        warm_block: np.ndarray | None,
        energy_cutoff: float | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        pad = min(max(4, k_req // 2), 12)
        k_block = min(self._n_int - 1, k_req + pad)
        if 5 * k_block >= self._n_int:
            k_block = min(self._n_int - 1, max(k_req, self._n_int // 5))
        if self._n_int <= 256 and 5 * k_req >= self._n_int:
            return self._solve_dense()

        M_prec = self._get_lobpcg_preconditioner(pot_arr, v_min, v_span)
        if self._mg is None and self.method == "auto" and self._n_int <= 20_000:
            return self._solve_shift_invert(k_req, v_min - 1.0)

        X0 = self._build_lobpcg_initial_block(k_block, warm_block)
        m_norm_est = float(np.mean(np.linalg.norm(self._M_int @ X0, axis=0)))
        lobpcg_tol = max(1.0e-14, self.tol * min(1.0, m_norm_est))

        def _max_rel_res(
            evals_c: np.ndarray, hx_c: np.ndarray, mx_c: np.ndarray, k_c: int
        ) -> float:
            res = hx_c[:, :k_c] - mx_c[:, :k_c] * evals_c[:k_c]
            r_norm = np.linalg.norm(res, axis=0)
            scale = (
                np.linalg.norm(hx_c[:, :k_c], axis=0)
                + np.abs(evals_c[:k_c]) * np.linalg.norm(mx_c[:, :k_c], axis=0)
                + 1.0e-30
            )
            return float(np.max(r_norm / scale))

        tol_check = max(10.0 * self.tol, 1.0e-9)
        maxiter_schedule = (35, 80)
        X_curr = X0
        evals_rr = np.empty(0, dtype=float)
        evecs_rr = X0
        rel_res = float("inf")

        for maxit in maxiter_schedule:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                _, X_curr = lobpcg(
                    self._H_int,
                    X_curr,
                    B=self._M_int,
                    M=M_prec,
                    tol=lobpcg_tol,
                    maxiter=maxit,
                    largest=False,
                )

            evals_rr, evecs_rr, hx_rr, mx_rr = self._rayleigh_ritz_polish(X_curr)
            if energy_cutoff is not None:
                k_check = max(k_req, int(np.sum(evals_rr <= energy_cutoff + 1.5e-5)))
                k_check = min(len(evals_rr), max(1, k_check))
            else:
                k_check = min(len(evals_rr), k_req)

            rel_res = _max_rel_res(evals_rr, hx_rr, mx_rr, k_check)
            if rel_res <= tol_check:
                break
            X_curr = evecs_rr

        if rel_res > max(1.0e-6, 1.0e4 * self.tol) and (
            self.method == "auto" or self._n_int <= 25_000
        ):
            return self._solve_shift_invert(k_req, v_min - 1.0)

        return evals_rr, evecs_rr

    def solve(
        self,
        potential: float | np.ndarray,
        sigma: float | None = None,
        n_eigs: int | None = None,
        energy_cutoff: float | None = None,
        min_eigs: int = 6,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Update H_int in-place with potential and solve lowest generalized modes."""
        v_data = self._asm.assemble_potential_data(potential)
        self._H_int.data[:] = self._T_data + v_data

        pot_arr = np.asarray(potential, dtype=float).ravel()
        if pot_arr.size > 0:
            v_min = float(np.min(pot_arr))
            v_max = float(np.max(pot_arr))
        else:
            v_min = 0.0
            v_max = 0.0
        v_span = v_max - v_min
        dim = int(getattr(self.mesh, "dim", 1))
        dv = (
            float(np.max(np.abs(pot_arr - self._prev_V)))
            if (self._prev_V is not None and self._prev_V.shape == pot_arr.shape)
            else float("inf")
        )
        self._prev_V = pot_arr.copy()
        self._sigma_safe = False
        if sigma is not None:
            sigma_si = float(sigma)
        elif dim == 2 and self._last_e0 is not None and np.isfinite(dv) and dv < 0.05:
            # Weyl's bound guarantees E_0(new) >= E_0(old) - dv > sigma_si.
            sigma_si = max(v_min - 0.02, self._last_e0 - 0.02 - dv)
            self._sigma_safe = True
        else:
            sigma_si = v_min - 0.02

        if energy_cutoff is None:
            k_req = min(self._n_int, n_eigs if n_eigs is not None else min_eigs)
        else:
            k_req = min(
                self._n_int,
                max(min_eigs, n_eigs or 0, self._last_k_hint or 0),
            )

        backend = self._select_backend(k_req)

        if energy_cutoff is None:
            if backend == "dense":
                evals_all, evecs_all = self._solve_dense()
            elif backend == "banded":
                evals_all, evecs_all = self._solve_banded_shift_invert(
                    k_req, sigma_si, v_min
                )
            elif backend == "shift_invert":
                evals_all, evecs_all = self._solve_shift_invert(
                    k_req, sigma_si, v_min
                )
            else:
                evals_all, evecs_all = self._solve_lobpcg(
                    k_req, pot_arr, v_min, v_span, self._last_evecs_int, energy_cutoff=None
                )
            evals = evals_all[:k_req]
            evecs_int = evecs_all[:, :k_req]
            self._last_evecs_int = evecs_all[:, : min(evecs_all.shape[1], k_req + 2)]
            self._last_k_hint = min(self._n_int, len(evals))
        else:
            warm_block = self._last_evecs_int
            while True:
                if backend == "dense" or k_req >= self._n_int - 1:
                    evals, evecs_all = self._solve_dense()
                elif backend == "banded":
                    evals, evecs_all = self._solve_banded_shift_invert(
                        k_req, sigma_si, v_min, energy_cutoff
                    )
                elif backend == "shift_invert":
                    evals, evecs_all = self._solve_shift_invert(
                        k_req, sigma_si, v_min, energy_cutoff
                    )
                else:
                    evals, evecs_all = self._solve_lobpcg(
                        k_req, pot_arr, v_min, v_span, warm_block, energy_cutoff
                    )
                    warm_block = evecs_all

                keep_cand = np.where(evals <= energy_cutoff)[0]
                if len(keep_cand) == 0:
                    n_min = min(n_eigs, len(evals)) if n_eigs is not None else 1
                    target_e = evals[n_min - 1]
                else:
                    if n_eigs is not None and len(keep_cand) < min(n_eigs, len(evals)):
                        target_e = evals[min(n_eigs, len(evals)) - 1]
                    else:
                        target_e = evals[keep_cand[-1]]

                if (
                    len(evals) >= self._n_int
                    or k_req >= self._n_int - 1
                    or (
                        evals[-1] > energy_cutoff + 1.5e-5
                        and evals[-1] > target_e + 1.5e-5
                    )
                ):
                    break
                k_req = min(
                    self._n_int - 1, max(k_req * 2, len(evals) + 4, k_req + 4)
                )

            keep = np.where(evals <= energy_cutoff)[0]
            if len(keep) == 0:
                if n_eigs is not None:
                    keep = np.arange(min(n_eigs, len(evals)))
                    last_e = evals[keep[-1]]
                    keep = np.where(evals <= last_e + 1.0e-5)[0]
                else:
                    keep = np.array([0], dtype=int)
            else:
                if n_eigs is not None and len(keep) < min(n_eigs, len(evals)):
                    keep = np.arange(min(n_eigs, len(evals)))
                last_e = evals[keep[-1]]
                keep = np.where(evals <= last_e + 1.0e-5)[0]

            if backend == "lobpcg":
                self._last_evecs_int = evecs_all
            else:
                self._last_evecs_int = evecs_all[
                    :, : min(evecs_all.shape[1], max(len(keep) + 2, k_req + 1))
                ]
            self._last_k_hint = min(self._n_int, len(keep) + 1)

            evals = evals[keep]
            evecs_int = evecs_all[:, keep]

        # Vectorized M-normalization, deterministic sign fixing, and DOF scatter.
        m_out = len(evals)
        m_evecs = self._M_int @ evecs_int
        norms_sq = np.einsum("ij,ij->j", evecs_int, m_evecs)
        norms = np.sqrt(np.maximum(norms_sq, 0.0))
        inv_norms = np.where(norms > 0.0, 1.0 / np.where(norms > 0.0, norms, 1.0), 1.0)
        evecs_normed = evecs_int * inv_norms[None, :]

        max_idx = np.argmax(np.abs(evecs_normed), axis=0)
        signs = np.where(evecs_normed[max_idx, np.arange(m_out)] < 0.0, -1.0, 1.0)
        evecs_signed = evecs_normed * signs[None, :]

        psi_list = np.zeros((m_out, self.mesh.n_dof), dtype=float)
        psi_list[:, self._free_dofs] = evecs_signed.T

        if m_out > 0:
            self._last_e0 = float(evals[0])

        return np.asarray(evals, dtype=float), psi_list
