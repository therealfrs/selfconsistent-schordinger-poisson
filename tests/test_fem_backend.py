"""Unit and analytical benchmark tests for code/fem_backend.py."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CODE_DIR = _REPO_ROOT / "code"
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from fem_backend import (
    HB2_OVER_2M0,
    Mesh1D,
    Mesh2D,
    solve_poisson_1d,
    solve_poisson_2d,
    solve_schrodinger_1d,
    solve_schrodinger_2d,
)


class TestFemBackend(unittest.TestCase):
    def test_poisson_1d_p1_and_p2_exact_quadratic(self) -> None:
        # -u'' = 2 on [0, 1], u(0) = 1, u(1) = 3 => u(x) = 1 + 2x - x^2 + x(1-x)?
        # Check: u(x) = 1 + 3x - x^2 => u(0)=1, u(1)=3, u''=-2 => -u''=2.
        for degree, tol in [(1, 1.0e-4), (2, 1.0e-11)]:
            mesh = Mesh1D(nx=100, x0=0.0, xf=1.0, degree=degree)
            phi = solve_poisson_1d(
                mesh,
                eps_rel=1.0,
                rhs=2.0,
                phi_left=1.0,
                phi_right=3.0,
                prefactor=1.0,
            )
            x = mesh.dof_coords
            exact = 1.0 + 3.0 * x - x ** 2
            self.assertLess(np.max(np.abs(phi - exact)), tol)

    def test_poisson_1d_piecewise_eps_flux_continuity(self) -> None:
        # -d/dx(eps(x) u'(x)) = 1 on [0, 1], u(0)=u(1)=0
        # eps = 2 on [0, 0.5], eps = 6 on [0.5, 1.0]
        eps1, eps2 = 2.0, 6.0
        mesh = Mesh1D(nx=100, x0=0.0, xf=1.0, degree=2)
        mesh.mark_subdomains([(0.0, 0.5), (0.5, 1.0)])
        eps_cell = mesh.cell_values_from_subdomains([eps1, eps2])

        phi = solve_poisson_1d(
            mesh,
            eps_rel=eps_cell,
            rhs=1.0,
            phi_left=0.0,
            phi_right=0.0,
            prefactor=1.0,
        )

        # Analytical: u1(x) = -x^2/(2*eps1) + A1*x; u2(x) = -(1-x)^2/(2*eps2) + A2*(1-x)
        # Flux continuity at x=0.5: eps1*A1 + eps2*A2 = 1
        # Value continuity at x=0.5: 0.5*A1 - 1/(8*eps1) = 0.5*A2 - 1/(8*eps2)
        a_mat = np.array([[eps1, eps2], [0.5, -0.5]])
        b_vec = np.array([1.0, 1.0 / (8.0 * eps1) - 1.0 / (8.0 * eps2)])
        a1, a2 = np.linalg.solve(a_mat, b_vec)

        x = mesh.dof_coords
        exact = np.where(
            x <= 0.5,
            -(x ** 2) / (2.0 * eps1) + a1 * x,
            -((1.0 - x) ** 2) / (2.0 * eps2) + a2 * (1.0 - x),
        )
        self.assertLess(np.max(np.abs(phi - exact)), 1.0e-12)

        # Check left/right numerical flux eps * dphi/dx at x = 0.5
        mid = mesh.n_dof // 2
        h = mesh.dof_coords[1] - mesh.dof_coords[0]
        dphi_left = (3.0 * phi[mid] - 4.0 * phi[mid - 1] + phi[mid - 2]) / (2.0 * h)
        dphi_right = (-3.0 * phi[mid] + 4.0 * phi[mid + 1] - phi[mid + 2]) / (2.0 * h)
        self.assertAlmostEqual(eps1 * dphi_left, eps2 * dphi_right, places=10)

    def test_poisson_2d_p1_periodic_and_dirichlet_polynomials(self) -> None:
        mesh_per = Mesh2D(nx=40, ny=8, x0=0.0, xf=1.0, y0=0.0, yf=0.5, periodic_y=True)
        phi_per = solve_poisson_2d(mesh_per, eps_rel=1.0, rhs=2.0, prefactor=1.0)
        x = mesh_per.dof_coords[:, 0]
        self.assertLess(np.max(np.abs(phi_per - x * (1.0 - x))), 1.0e-12)

        # 4-wall Dirichlet: u(x,y) = x(1-x)y(1-y), -Delta u = 2(x(1-x) + y(1-y))
        mesh_box = Mesh2D(nx=32, ny=32, x0=0.0, xf=1.0, y0=0.0, yf=1.0, periodic_y=False)
        xb, yb = mesh_box.dof_coords[:, 0], mesh_box.dof_coords[:, 1]
        exact_box = xb * (1.0 - xb) * yb * (1.0 - yb)
        rhs_box = 2.0 * (xb * (1.0 - xb) + yb * (1.0 - yb))
        A = mesh_box.assemble_stiffness(1.0)
        b = mesh_box.assemble_load(rhs_box)
        from scipy.sparse.linalg import spsolve

        free = mesh_box.all_interior_dofs
        u = np.zeros(mesh_box.n_dof)
        u[free] = spsolve(A[free, :][:, free], b[free])
        self.assertLess(np.max(np.abs(u - exact_box)), 5.0e-4)

    def test_schrodinger_1d_infinite_well_and_orthonormality(self) -> None:
        L = 200.0
        m_eff = 0.063
        hb2m = HB2_OVER_2M0 / m_eff
        mesh = Mesh1D(nx=120, x0=0.0, xf=L, degree=2)
        evals, evecs = solve_schrodinger_1d(mesh, hb2m=hb2m, potential=0.0, n_eigs=4)

        n = np.arange(1, 5)
        exact = hb2m * (np.pi * n / L) ** 2
        rel_err = np.max(np.abs(evals - exact) / exact)
        self.assertLess(rel_err, 1.0e-4)

        M = mesh.assemble_mass()
        gram = evecs @ (M @ evecs.T)
        self.assertLess(np.max(np.abs(gram - np.eye(4))), 1.0e-11)

    def test_schrodinger_2d_infinite_well_and_orthonormality(self) -> None:
        mesh = Mesh2D(nx=36, ny=36, x0=0.0, xf=1.0, y0=0.0, yf=1.0, periodic_y=False)
        evals, evecs = solve_schrodinger_2d(
            mesh, hb2m=1.0, potential=0.0, n_eigs=4, dirichlet_all_boundaries=True
        )
        exact = (np.pi ** 2) * np.array([2.0, 5.0, 5.0, 8.0])
        rel_err = np.max(np.abs(evals - exact) / exact)
        self.assertLess(rel_err, 1.0e-2)

        M = mesh.assemble_mass()
        gram = evecs @ (M @ evecs.T)
        self.assertLess(np.max(np.abs(gram - np.eye(4))), 1.0e-11)

    def test_schrodinger_2d_periodic_y_modes(self) -> None:
        Lx, Ly = 100.0, 80.0
        hb2m = HB2_OVER_2M0 / 0.063
        mesh = Mesh2D(nx=40, ny=24, x0=0.0, xf=Lx, y0=0.0, yf=Ly, periodic_y=True)
        evals, evecs = solve_schrodinger_2d(
            mesh, hb2m=hb2m, potential=0.0, n_eigs=5, dirichlet_all_boundaries=False
        )

        candidates = []
        for nx_idx in range(1, 5):
            for m in range(-3, 4):
                candidates.append(
                    hb2m * ((nx_idx * math.pi / Lx) ** 2 + (2.0 * math.pi * m / Ly) ** 2)
                )
        exact = np.sort(candidates)[:5]
        rel_err = np.max(np.abs(evals - exact) / exact)
        self.assertLess(rel_err, 2.0e-2)

        M = mesh.assemble_mass()
        gram = evecs @ (M @ evecs.T)
        self.assertLess(np.max(np.abs(gram - np.eye(5))), 1.0e-11)


if __name__ == "__main__":
    unittest.main()
