"""Tests for geometric multigrid preconditioner and PCG solver (code/multigrid.py)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CODE_DIR = _REPO_ROOT / "code"
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from fem_backend import Mesh2D
from multigrid import GeometricMultigrid, pcg_solve


def _axis_1d_spd(n: int, bc: str, weights: np.ndarray | None = None) -> sparse.csr_matrix:
    """Build a 1D SPD second-difference operator with given BC and face weights."""
    if bc == "dirichlet":
        # n interior unknowns on a uniform grid of n+1 intervals
        if weights is None:
            w = np.ones(n + 1, dtype=float)
        else:
            w = np.asarray(weights, dtype=float)
        diag = w[:-1] + w[1:]
        off = -w[1:-1]
        return sparse.diags([off, diag, off], offsets=[-1, 0, 1], shape=(n, n), format="csr")
    if bc == "neumann":
        if weights is None:
            w = np.ones(n - 1, dtype=float)
        else:
            w = np.asarray(weights, dtype=float)
        diag = np.zeros(n, dtype=float)
        diag[:-1] += w
        diag[1:] += w
        off = -w
        return sparse.diags([off, diag, off], offsets=[-1, 0, 1], shape=(n, n), format="csr")
    if bc == "periodic":
        if weights is None:
            w = np.ones(n, dtype=float)
        else:
            w = np.asarray(weights, dtype=float)
        diag = w + np.roll(w, 1)
        rows = []
        cols = []
        vals = []
        idx = np.arange(n)
        idx_next = (idx + 1) % n
        rows.extend([idx, idx, idx_next])
        cols.extend([idx, idx_next, idx])
        vals.extend([diag, -w, -w])
        return sparse.coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n, n),
        ).tocsr()
    raise ValueError(f"Unknown bc {bc!r}")


def _build_tensor_spd(
    grid_shape: tuple[int, ...],
    bc_types: tuple[str, ...],
    jump: float = 12.0,
    shift: float = 0.0,
) -> sparse.csr_matrix:
    """Build a 2D or 3D variable-coefficient SPD operator via Kronecker sums."""
    ndim = len(grid_shape)
    if ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D grid_shape, got {grid_shape}")

    # Piecewise diffusion coefficient along axis 0 (discontinuous jump)
    n0 = grid_shape[0]
    if bc_types[0] == "dirichlet":
        w0 = np.where(np.arange(n0 + 1) < (n0 + 1) // 2, 1.0, jump)
    elif bc_types[0] == "neumann":
        w0 = np.where(np.arange(n0 - 1) < (n0 - 1) // 2, 1.0, jump)
    else:
        w0 = np.where(np.arange(n0) < n0 // 2, 1.0, jump)

    # Diagonal scaling along axis 1 to test non-separable jump along multiple axes
    n1 = grid_shape[1]
    d1_vals = np.where(np.arange(n1) < n1 // 2, 1.0, 0.5 * jump)
    D1 = sparse.diags(d1_vals, offsets=0, format="csr")

    L_axes = [
        _axis_1d_spd(grid_shape[ax], bc_types[ax], weights=(w0 if ax == 0 else None))
        for ax in range(ndim)
    ]
    I_axes = [sparse.eye(n, format="csr") for n in grid_shape]

    if ndim == 2:
        A = sparse.kron(L_axes[0], D1, format="csr") + sparse.kron(I_axes[0], L_axes[1], format="csr")
    else:
        A = (
            sparse.kron(sparse.kron(L_axes[0], D1, format="csr"), I_axes[2], format="csr")
            + sparse.kron(sparse.kron(I_axes[0], L_axes[1], format="csr"), I_axes[2], format="csr")
            + sparse.kron(sparse.kron(I_axes[0], D1, format="csr"), L_axes[2], format="csr")
        )

    if all(bc != "dirichlet" for bc in bc_types):
        eff_shift = shift if shift > 0.0 else 1.0e-2
        A = A + eff_shift * sparse.eye(A.shape[0], format="csr")
    elif shift > 0.0:
        A = A + shift * sparse.eye(A.shape[0], format="csr")

    return A.tocsr()


class TestMultigrid(unittest.TestCase):
    def test_vcycle_symmetry_and_spd_positivity(self) -> None:
        rng = np.random.default_rng(42)
        cases = [
            ((16, 16), ("dirichlet", "dirichlet")),
            ((15, 17), ("dirichlet", "periodic")),
            ((17, 14), ("dirichlet", "neumann")),
            ((12, 10), ("neumann", "periodic")),
            ((8, 8, 8), ("dirichlet", "dirichlet", "dirichlet")),
            ((7, 9, 11), ("dirichlet", "periodic", "neumann")),
        ]
        for shape, bcs in cases:
            with self.subTest(shape=shape, bcs=bcs):
                A = _build_tensor_spd(shape, bcs, jump=10.0)
                mg = GeometricMultigrid(A, shape, bcs)
                n = A.shape[0]
                for _ in range(4):
                    x = rng.standard_normal(n)
                    y = rng.standard_normal(n)
                    Bx = mg.vcycle(x)
                    By = mg.vcycle(y)
                    sym_err = abs(float(x @ By) - float(y @ Bx))
                    scale = max(1.0, float(np.linalg.norm(x) * np.linalg.norm(By)))
                    self.assertLess(sym_err / scale, 1.0e-12)
                    self.assertGreater(float(x @ Bx), 0.0)

                op = mg.as_linear_operator()
                x = rng.standard_normal(n)
                self.assertLess(
                    float(np.max(np.abs(op.matvec(x) - mg.vcycle(x)))),
                    1.0e-13,
                )

    def test_vcycle_block_matches_column_by_column(self) -> None:
        rng = np.random.default_rng(123)
        for shape, bcs in [
            ((16, 12), ("dirichlet", "periodic")),
            ((9, 10, 11), ("dirichlet", "neumann", "periodic")),
        ]:
            with self.subTest(shape=shape, bcs=bcs):
                A = _build_tensor_spd(shape, bcs, jump=8.0)
                mg = GeometricMultigrid(A, shape, bcs)
                op = mg.as_linear_operator()
                n = A.shape[0]
                for k in (1, 5, 7):
                    R = rng.standard_normal((n, k))
                    B_block = mg.vcycle(R)
                    self.assertEqual(B_block.shape, (n, k))
                    B_cols = np.column_stack([mg.vcycle(R[:, j]) for j in range(k)])
                    self.assertLess(float(np.max(np.abs(B_block - B_cols))), 1.0e-12)
                    self.assertLess(float(np.max(np.abs(op.matmat(R) - B_block))), 1.0e-12)

    def test_update_operator_preserves_symmetry_and_convergence(self) -> None:
        rng = np.random.default_rng(7)
        shape = (24, 18)
        bcs = ("dirichlet", "periodic")
        A1 = _build_tensor_spd(shape, bcs, jump=2.0)
        mg = GeometricMultigrid(A1, shape, bcs)

        A2 = _build_tensor_spd(shape, bcs, jump=25.0, shift=0.5)
        mg.update_operator(A2)

        n = A2.shape[0]
        x = rng.standard_normal(n)
        y = rng.standard_normal(n)
        Bx = mg.vcycle(x)
        By = mg.vcycle(y)
        self.assertLess(abs(float(x @ By) - float(y @ Bx)) / max(1.0, float(np.linalg.norm(x) * np.linalg.norm(By))), 1.0e-12)
        self.assertGreater(float(x @ Bx), 0.0)

        b = rng.standard_normal(n)
        sol, info = pcg_solve(A2, b, M=mg.as_linear_operator(), rtol=1.0e-12, maxiter=100)
        self.assertTrue(info["converged"])
        self.assertLess(info["rel_residual"], 1.0e-11)
        rel_res = float(np.linalg.norm(A2 @ sol - b) / np.linalg.norm(b))
        self.assertLess(rel_res, 1.0e-11)

    def test_mesh_independent_pcg_convergence_2d_fem(self) -> None:
        rng = np.random.default_rng(99)
        for periodic_y, all_dirichlet in [(True, False), (False, True), (False, False)]:
            iters_by_size = []
            for n in (16, 32, 64):
                mesh = Mesh2D(nx=n, ny=n, x0=0.0, xf=1.0, y0=0.0, yf=1.0, periodic_y=periodic_y)
                mesh.mark_subdomains([(0.0, 0.5), (0.5, 1.0)])
                eps_cell = mesh.cell_values_from_subdomains([1.0, 12.0])
                free = mesh.all_interior_dofs if all_dirichlet else mesh.x_interior_dofs
                spec = mesh.multigrid_spec(free)
                self.assertIsNotNone(spec)
                grid_shape, bc_types = spec
                A_free = mesh.assemble_stiffness(eps_cell)[free, :][:, free].tocsr()
                mg = GeometricMultigrid(A_free, grid_shape, bc_types)
                b = rng.standard_normal(len(free))
                x, info = pcg_solve(A_free, b, M=mg.as_linear_operator(), rtol=1.0e-12, maxiter=100)
                self.assertTrue(info["converged"], msg=f"2D failed at n={n}, bcs={bc_types}: {info}")
                self.assertLess(info["rel_residual"], 1.0e-11)
                rel_res = float(np.linalg.norm(A_free @ x - b) / np.linalg.norm(b))
                self.assertLess(rel_res, 1.0e-11)
                iters_by_size.append(info["iterations"])
            # Mesh-independent convergence: iterations should stay small even at 64^2
            self.assertLessEqual(max(iters_by_size), 30, msg=f"iters={iters_by_size}")

    def test_mesh_independent_pcg_convergence_3d_fem(self) -> None:
        from fem_3d import Mesh3D

        rng = np.random.default_rng(101)
        configs = [
            (True, True, "x"),
            (False, False, "all"),
            (False, False, "x"),
        ]
        for per_y, per_z, mode in configs:
            iters_by_size = []
            for n in (8, 16, 24):
                mesh = Mesh3D(
                    nx=n, ny=n, nz=n,
                    x0=0.0, xf=1.0, y0=0.0, yf=1.0, z0=0.0, zf=1.0,
                    periodic_y=per_y, periodic_z=per_z,
                )
                mesh.mark_subdomains([(0.0, 0.5), (0.5, 1.0)])
                eps_cell = mesh.cell_values_from_subdomains([1.0, 13.1])
                if mode == "x":
                    free = mesh.x_interior_dofs
                elif mode == "xy":
                    free = mesh.xy_interior_dofs
                else:
                    free = mesh.all_interior_dofs
                spec = mesh.multigrid_spec(free)
                self.assertIsNotNone(spec)
                grid_shape, bc_types = spec
                asm = mesh.make_interior_assembler(free)
                A_free = asm.to_csr(asm.assemble_stiffness_data(eps_cell))
                mg = GeometricMultigrid(A_free, grid_shape, bc_types)
                b = rng.standard_normal(len(free))
                x, info = pcg_solve(A_free, b, M=mg.as_linear_operator(), rtol=1.0e-12, maxiter=100)
                self.assertTrue(info["converged"], msg=f"3D failed at n={n}, bcs={bc_types}: {info}")
                self.assertLess(info["rel_residual"], 1.0e-11)
                rel_res = float(np.linalg.norm(A_free @ x - b) / np.linalg.norm(b))
                self.assertLess(rel_res, 1.0e-11)
                iters_by_size.append(info["iterations"])
            self.assertLessEqual(max(iters_by_size), 30, msg=f"iters={iters_by_size}")

    def test_odd_even_grids_and_all_bc_combinations(self) -> None:
        rng = np.random.default_rng(2025)
        cases = [
            ((15, 17), ("dirichlet", "dirichlet")),
            ((17, 15), ("dirichlet", "periodic")),
            ((19, 13), ("dirichlet", "neumann")),
            ((16, 16), ("neumann", "neumann")),
            ((15, 15), ("periodic", "periodic")),
            ((9, 11, 13), ("dirichlet", "periodic", "neumann")),
            ((10, 12, 14), ("dirichlet", "dirichlet", "periodic")),
            ((11, 2, 9), ("dirichlet", "periodic", "neumann")),  # uncoarsened n=2 axis
        ]
        for shape, bcs in cases:
            with self.subTest(shape=shape, bcs=bcs):
                A = _build_tensor_spd(shape, bcs, jump=5.0, shift=1.0e-2)
                mg = GeometricMultigrid(A, shape, bcs)
                b = rng.standard_normal(A.shape[0])
                x, info = pcg_solve(A, b, M=mg.as_linear_operator(), rtol=1.0e-12, maxiter=150)
                self.assertTrue(info["converged"], msg=f"Failed for {shape}, {bcs}: {info}")
                rel_res = float(np.linalg.norm(A @ x - b) / np.linalg.norm(b))
                self.assertLess(rel_res, 1.0e-11)


if __name__ == "__main__":
    unittest.main()
