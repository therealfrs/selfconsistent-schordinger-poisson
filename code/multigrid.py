"""Geometric multigrid preconditioner and PCG solver (pure NumPy/SciPy).

Provides:
- `GeometricMultigrid`: Matrix-free/Galerkin geometric multigrid V-cycle with
  symmetric Chebyshev polynomial smoothing and Cholesky coarsest-level solve.
  Supports 1D, 2D, and 3D Cartesian grids with `"dirichlet"`, `"neumann"`, and
  `"periodic"` boundary conditions, both `(N,)` vectors and `(N, k)` block
  arrays, and fast `update_operator()` reusing the prolongation hierarchy.
- `pcg_solve`: Preconditioned Conjugate Gradient solver returning `(x, info)`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve, eigvalsh
from scipy.sparse.linalg import LinearOperator

_VALID_BCS = frozenset({"dirichlet", "neumann", "periodic"})


@dataclass
class _MGLevel:
    A: sparse.csr_matrix
    D_inv: np.ndarray
    weights: tuple[float, ...]
    P: sparse.csr_matrix | None = None
    R: sparse.csr_matrix | None = None


def _build_1d_prolongation(n_f: int, bc: str) -> tuple[sparse.csr_matrix, int]:
    """Build 1D linear prolongation matrix P (n_f x n_c) and return (P, n_c)."""
    if n_f <= 2:
        return sparse.eye(n_f, dtype=np.float64, format="csr"), n_f

    if bc == "dirichlet":
        n_c = n_f // 2
        j = np.arange(n_c, dtype=np.intp)
        ic = 2 * j + 1
        rows_list = [ic, ic - 1]
        cols_list = [j, j]
        vals_list = [np.ones(n_c, dtype=np.float64), np.full(n_c, 0.5, dtype=np.float64)]
        has_right = ic + 1 < n_f
        if np.any(has_right):
            rows_list.append(ic[has_right] + 1)
            cols_list.append(j[has_right])
            vals_list.append(np.full(int(np.sum(has_right)), 0.5, dtype=np.float64))
        rows = np.concatenate(rows_list)
        cols = np.concatenate(cols_list)
        vals = np.concatenate(vals_list)
        return sparse.csr_matrix((vals, (rows, cols)), shape=(n_f, n_c)), n_c

    if bc == "neumann":
        coarse_idx = np.arange(0, n_f, 2, dtype=np.intp)
        if coarse_idx[-1] != n_f - 1:
            coarse_idx = np.append(coarse_idx, n_f - 1)
        n_c = int(coarse_idx.size)
        j_all = np.arange(n_c, dtype=np.intp)
        rows_list = [coarse_idx]
        cols_list = [j_all]
        vals_list = [np.ones(n_c, dtype=np.float64)]

        # Fine nodes strictly between coarse_idx[j] and coarse_idx[j+1]
        # (odd indices 2*j + 1 where coarse_idx[j+1] - coarse_idx[j] == 2)
        n_full_steps = (n_f - 1) // 2
        if n_full_steps > 0:
            j_mid = np.arange(n_full_steps, dtype=np.intp)
            i_mid = 2 * j_mid + 1
            half = np.full(n_full_steps, 0.5, dtype=np.float64)
            rows_list.extend([i_mid, i_mid])
            cols_list.extend([j_mid, j_mid + 1])
            vals_list.extend([half, half])

        rows = np.concatenate(rows_list)
        cols = np.concatenate(cols_list)
        vals = np.concatenate(vals_list)
        return sparse.csr_matrix((vals, (rows, cols)), shape=(n_f, n_c)), n_c

    if bc == "periodic":
        if n_f == 3:
            # Keep periodic axes n_c >= 2
            return sparse.eye(n_f, dtype=np.float64, format="csr"), n_f
        n_c = n_f // 2
        if n_f % 2 == 0:
            j = np.arange(n_c, dtype=np.intp)
            ic = 2 * j
            i_mid = (ic + 1) % n_f
            half = np.full(n_c, 0.5, dtype=np.float64)
            rows = np.concatenate([ic, i_mid, i_mid])
            cols = np.concatenate([j, j, (j + 1) % n_c])
            vals = np.concatenate([np.ones(n_c, dtype=np.float64), half, half])
            return sparse.csr_matrix((vals, (rows, cols)), shape=(n_f, n_c)), n_c

        # Odd n_f >= 5: piecewise linear interpolation on uniform periodic coarse nodes
        rows_list = []
        cols_list = []
        vals_list = []
        step = n_f / n_c
        for i in range(n_f):
            j0 = int(np.floor(i / step))
            x0 = j0 * step
            x1 = (j0 + 1) * step
            t = (i - x0) / (x1 - x0)
            c0 = j0 % n_c
            c1 = (j0 + 1) % n_c
            if t <= 1.0e-14:
                rows_list.append(i)
                cols_list.append(c0)
                vals_list.append(1.0)
            elif 1.0 - t <= 1.0e-14:
                rows_list.append(i)
                cols_list.append(c1)
                vals_list.append(1.0)
            else:
                rows_list.extend([i, i])
                cols_list.extend([c0, c1])
                vals_list.extend([1.0 - t, t])
        return sparse.csr_matrix((vals_list, (rows_list, cols_list)), shape=(n_f, n_c)), n_c

    raise ValueError(f"Unsupported boundary condition {bc!r}")


def _estimate_chebyshev_weights(
    A: sparse.csr_matrix,
    diag: np.ndarray,
    D_inv: np.ndarray,
    degree: int,
) -> tuple[float, ...]:
    """Compute symmetric Chebyshev smoother weights on [0.25*lam_max, 1.05*lam_max].

    Uses 12 deterministic Krylov/power iterations starting from
    `x0 = np.sin(np.arange(1, n+1, dtype=float))` on `D^{-1/2} A D^{-1/2}`
    (which is similar to `D^{-1} A`) to obtain the exact maximum Rayleigh
    quotient in the 12-step Krylov subspace, scaled by 1.05 and capped by the
    Gershgorin upper bound of `D^{-1} A`.
    """
    n = A.shape[0]
    row_abs_sum = np.asarray(np.abs(A).sum(axis=1), dtype=np.float64).ravel()
    gershgorin = float(np.max(row_abs_sum * D_inv))
    if not np.isfinite(gershgorin) or gershgorin <= 0.0:
        gershgorin = 1.0

    # Deterministic starting vector (normalized in Euclidean norm on D^{-1/2} A D^{-1/2})
    d_half_inv = np.sqrt(D_inv)
    q = np.sin(np.arange(1, n + 1, dtype=np.float64))
    q_norm = float(np.linalg.norm(q))
    if q_norm == 0.0:
        q = np.ones(n, dtype=np.float64)
        q_norm = float(np.linalg.norm(q))
    q /= q_norm

    alphas = np.empty(12, dtype=np.float64)
    betas = np.empty(11, dtype=np.float64)
    q_prev = np.zeros(n, dtype=np.float64)
    beta = 0.0
    m = 0
    for j in range(12):
        z = d_half_inv * (A @ (d_half_inv * q)) - beta * q_prev
        alpha = float(np.dot(q, z))
        alphas[j] = alpha
        z = z - alpha * q
        m = j + 1
        if j < 11:
            beta = float(np.linalg.norm(z))
            if beta <= 1.0e-14:
                break
            betas[j] = beta
            q_prev = q
            q = z / beta

    if m == 1:
        lam_est = float(alphas[0])
    else:
        T = np.diag(alphas[:m]) + np.diag(betas[: m - 1], 1) + np.diag(betas[: m - 1], -1)
        lam_est = float(np.max(eigvalsh(T)))

    if not np.isfinite(lam_est) or lam_est <= 0.0:
        lam_est = gershgorin

    lam_max = min(1.05 * lam_est, gershgorin)
    a = 0.25 * lam_max
    b = 1.05 * lam_max

    k = np.arange(degree, dtype=np.float64)
    mu = 0.5 * (a + b) + 0.5 * (b - a) * np.cos((2.0 * k + 1.0) * np.pi / (2.0 * degree))
    return tuple((1.0 / mu).tolist())


class GeometricMultigrid:
    """Symmetric geometric multigrid V-cycle preconditioner for SPD operators."""

    def __init__(
        self,
        A: sparse.csr_matrix,
        grid_shape: tuple[int, ...],
        bc_types: tuple[str, ...],
        *,
        smoother_degree: int = 2,
        coarse_limit: int = 256,
        max_levels: int = 12,
    ) -> None:
        self.grid_shape = tuple(int(n) for n in grid_shape)
        self.bc_types = tuple(bc_types)
        if len(self.grid_shape) == 0:
            raise ValueError("grid_shape must be non-empty")
        if len(self.bc_types) != len(self.grid_shape):
            raise ValueError(
                f"bc_types length ({len(self.bc_types)}) must match grid_shape ({len(self.grid_shape)})"
            )
        if any(n < 1 for n in self.grid_shape):
            raise ValueError(f"All grid dimensions must be >= 1, got {self.grid_shape}")
        for bc in self.bc_types:
            if bc not in _VALID_BCS:
                raise ValueError(f"Invalid bc_type {bc!r}; expected one of {sorted(_VALID_BCS)}")

        if smoother_degree < 1:
            raise ValueError(f"smoother_degree must be >= 1, got {smoother_degree}")
        if coarse_limit < 1:
            raise ValueError(f"coarse_limit must be >= 1, got {coarse_limit}")
        if max_levels < 1:
            raise ValueError(f"max_levels must be >= 1, got {max_levels}")

        self.smoother_degree = int(smoother_degree)
        self.coarse_limit = int(coarse_limit)
        self.max_levels = int(max_levels)

        n_total = int(np.prod(self.grid_shape))
        self._n = n_total
        self.shape = (n_total, n_total)

        A_csr = sparse.csr_matrix(A, dtype=np.float64)
        if A_csr.shape != (n_total, n_total):
            raise ValueError(f"Expected A shape {(n_total, n_total)}, got {A_csr.shape}")

        self._levels: list[_MGLevel] = []
        self._coarsest_cho: tuple[np.ndarray, bool] | None = None
        self._build_hierarchy(A_csr)

    @property
    def n_levels(self) -> int:
        return len(self._levels)

    def _build_hierarchy(self, A_finest: sparse.csr_matrix) -> None:
        self._levels.clear()
        A_curr = A_finest
        shape_curr = self.grid_shape

        for level_idx in range(self.max_levels):
            n_curr = A_curr.shape[0]
            diag = np.asarray(A_curr.diagonal(), dtype=np.float64)
            if np.any(diag <= 0.0):
                raise ValueError(
                    f"Operator diagonal must be strictly positive (level {level_idx})"
                )
            D_inv = 1.0 / diag

            if n_curr <= self.coarse_limit or level_idx == self.max_levels - 1:
                self._levels.append(_MGLevel(A=A_curr, D_inv=D_inv, weights=()))
                self._coarsest_cho = cho_factor(A_curr.toarray(), lower=True, check_finite=False)
                return

            p_axes: list[sparse.csr_matrix] = []
            next_shape: list[int] = []
            for n_ax, bc_ax in zip(shape_curr, self.bc_types):
                P_ax, n_c = _build_1d_prolongation(n_ax, bc_ax)
                p_axes.append(P_ax)
                next_shape.append(n_c)

            if tuple(next_shape) == shape_curr:
                # No axis can be coarsened further; treat as coarsest level.
                self._levels.append(_MGLevel(A=A_curr, D_inv=D_inv, weights=()))
                self._coarsest_cho = cho_factor(A_curr.toarray(), lower=True, check_finite=False)
                return

            P = p_axes[0]
            for P_ax in p_axes[1:]:
                P = sparse.kron(P, P_ax, format="csr")
            R = P.T.tocsr()

            weights = _estimate_chebyshev_weights(A_curr, diag, D_inv, self.smoother_degree)
            self._levels.append(_MGLevel(A=A_curr, D_inv=D_inv, weights=weights, P=P, R=R))

            A_next = (R @ A_curr @ P).tocsr()
            # Enforce exact symmetry on Galerkin coarse matrices against fp roundoff.
            A_next = (0.5 * (A_next + A_next.T)).tocsr()
            A_next.sort_indices()
            A_curr = A_next
            shape_curr = tuple(next_shape)

    def update_operator(self, A: sparse.csr_matrix) -> None:
        """Refresh operator hierarchy, Chebyshev weights, and coarsest Cholesky reusing P/R."""
        A_curr = sparse.csr_matrix(A, dtype=np.float64)
        if A_curr.shape != (self._n, self._n):
            raise ValueError(f"Expected A shape {(self._n, self._n)}, got {A_curr.shape}")

        last_idx = len(self._levels) - 1
        for level_idx, lvl in enumerate(self._levels):
            diag = np.asarray(A_curr.diagonal(), dtype=np.float64)
            if np.any(diag <= 0.0):
                raise ValueError(
                    f"Operator diagonal must be strictly positive (level {level_idx})"
                )
            D_inv = 1.0 / diag
            lvl.A = A_curr
            lvl.D_inv = D_inv

            if level_idx == last_idx:
                lvl.weights = ()
                self._coarsest_cho = cho_factor(A_curr.toarray(), lower=True, check_finite=False)
            else:
                lvl.weights = _estimate_chebyshev_weights(
                    A_curr, diag, D_inv, self.smoother_degree
                )
                A_next = (lvl.R @ A_curr @ lvl.P).tocsr()
                A_next = (0.5 * (A_next + A_next.T)).tocsr()
                A_next.sort_indices()
                A_curr = A_next

    def _vcycle_level(self, level_idx: int, r: np.ndarray) -> np.ndarray:
        if level_idx == len(self._levels) - 1:
            return cho_solve(self._coarsest_cho, r, check_finite=False)

        lvl = self._levels[level_idx]
        A = lvl.A
        D_inv = lvl.D_inv if r.ndim == 1 else lvl.D_inv[:, None]
        weights = lvl.weights

        # Pre-smoothing from x = 0: first step saves one SpMV (A @ 0 == 0).
        x = weights[0] * (D_inv * r)
        for w in weights[1:]:
            x = x + w * (D_inv * (r - A @ x))

        # Coarse-grid correction
        res_c = lvl.R @ (r - A @ x)
        e_c = self._vcycle_level(level_idx + 1, res_c)
        x = x + lvl.P @ e_c

        # Symmetric post-smoothing with reverse Chebyshev weights
        for w in reversed(weights):
            x = x + w * (D_inv * (r - A @ x))

        return x

    def vcycle(self, r: np.ndarray) -> np.ndarray:
        """Apply one symmetric multigrid V-cycle to a 1D `(N,)` or 2D `(N, k)` array."""
        r_arr = np.asarray(r, dtype=np.float64)
        if r_arr.ndim not in (1, 2) or r_arr.shape[0] != self._n:
            raise ValueError(
                f"Expected r with shape ({self._n},) or ({self._n}, k), got {r_arr.shape}"
            )
        if r_arr.ndim == 2 and r_arr.shape[1] == 0:
            return np.empty((self._n, 0), dtype=np.float64)
        return self._vcycle_level(0, r_arr)

    def as_linear_operator(self) -> LinearOperator:
        """Return a SciPy `LinearOperator` supporting both `matvec` and `matmat`."""
        return LinearOperator(
            shape=(self._n, self._n),
            dtype=np.float64,
            matvec=self.vcycle,
            matmat=self.vcycle,
        )


def _make_preconditioner(M):
    if M is None:
        return lambda r: r
    if hasattr(M, "vcycle"):
        return M.vcycle
    if hasattr(M, "matvec"):
        return M.matvec
    if callable(M):
        return M
    return lambda r: M @ r


def pcg_solve(
    A,
    b: np.ndarray,
    M=None,
    x0: np.ndarray | None = None,
    rtol: float = 1.0e-12,
    atol: float = 0.0,
    maxiter: int = 200,
) -> tuple[np.ndarray, dict]:
    """Solve `A x = b` with Preconditioned Conjugate Gradients.

    Returns `(x, {"converged": bool, "iterations": int, "rel_residual": float})`.
    """
    b_arr = np.asarray(b, dtype=np.float64).ravel()
    n = b_arr.size
    b_norm = float(np.linalg.norm(b_arr))

    if b_norm == 0.0:
        return np.zeros(n, dtype=np.float64), {
            "converged": True,
            "iterations": 0,
            "rel_residual": 0.0,
        }

    if x0 is None:
        x = np.zeros(n, dtype=np.float64)
        r = b_arr.copy()
    else:
        x = np.asarray(x0, dtype=np.float64).ravel().copy()
        if x.size != n:
            raise ValueError(f"Expected x0 of length {n}, got {x.size}")
        r = b_arr - A @ x

    tol = max(float(rtol) * b_norm, float(atol))
    r_norm = float(np.linalg.norm(r))
    if r_norm <= tol:
        return x, {
            "converged": True,
            "iterations": 0,
            "rel_residual": float(r_norm / b_norm),
        }

    apply_M = _make_preconditioner(M)
    converged = False
    iters = 0
    rz_old = 0.0
    reset_dir = True
    refresh_count = 0
    prev_refresh_norm: float | None = None
    best_true_norm = r_norm
    best_true_x: np.ndarray | None = None
    p = np.empty(n, dtype=np.float64)

    for it in range(1, maxiter + 1):
        z = np.asarray(apply_M(r), dtype=np.float64).ravel()
        rz = float(np.dot(r, z))
        if not np.isfinite(rz) or rz <= 0.0:
            break

        if reset_dir:
            p = z.copy()
            reset_dir = False
        else:
            beta = rz / rz_old
            if not np.isfinite(beta):
                p = z.copy()
            else:
                p = z + beta * p

        Ap = np.asarray(A @ p, dtype=np.float64).ravel()
        pAp = float(np.dot(p, Ap))
        if not np.isfinite(pAp) or pAp <= 0.0:
            break

        alpha = rz / pAp
        if not np.isfinite(alpha):
            break

        x_next = x + alpha * p
        r_next = r - alpha * Ap
        if not (np.all(np.isfinite(x_next)) and np.all(np.isfinite(r_next))):
            break

        x = x_next
        r = r_next
        rz_old = rz
        iters = it

        r_norm = float(np.linalg.norm(r))
        if not np.isfinite(r_norm):
            break
        if r_norm <= tol:
            # Verify true residual to guard against recursive residual drift.
            r_true = b_arr - A @ x
            r_true_norm = float(np.linalg.norm(r_true))
            if not np.isfinite(r_true_norm):
                break
            if r_true_norm <= tol:
                converged = True
                r_norm = r_true_norm
                break
            if r_true_norm < best_true_norm or best_true_x is None:
                best_true_norm = r_true_norm
                best_true_x = x.copy()
            refresh_count += 1
            if (
                prev_refresh_norm is not None and r_true_norm >= 0.9 * prev_refresh_norm
            ) or refresh_count >= 3:
                # Reached floating-point residual floor; return best iterate cleanly.
                if best_true_x is not None and best_true_norm < r_true_norm:
                    x = best_true_x
                    r_norm = best_true_norm
                else:
                    r_norm = r_true_norm
                break
            prev_refresh_norm = r_true_norm
            r = r_true
            r_norm = r_true_norm
            reset_dir = True

    if not converged and iters > 0:
        if best_true_x is not None:
            r_curr_norm = float(np.linalg.norm(b_arr - A @ x))
            if not np.isfinite(r_curr_norm) or best_true_norm < r_curr_norm:
                x = best_true_x
                r_norm = best_true_norm
            else:
                r_norm = r_curr_norm
        else:
            r_norm = float(np.linalg.norm(b_arr - A @ x))
        if np.isfinite(r_norm) and r_norm <= tol:
            converged = True

    return x, {
        "converged": converged,
        "iterations": iters,
        "rel_residual": float(r_norm / b_norm),
    }
