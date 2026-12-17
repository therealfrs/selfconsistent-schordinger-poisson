"""Unit, analytical, invariance, and self-consistent tests for 3D FEM & solvers."""

from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import spsolve

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CODE_DIR = _REPO_ROOT / "code"
_DIR_1D = _CODE_DIR / "selfcons1D"
_DIR_3D = _CODE_DIR / "selfcons3D"

if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from fem_backend import (
    HB2_OVER_2M0,
    K_B_EV,
    Mesh1D,
    Q_OVER_EPS0,
    solve_poisson_1d,
    solve_schrodinger_1d,
)
from fem_3d import Mesh3D, solve_poisson_3d, solve_schrodinger_3d


def _load_from_dir(directory: Path, filename: str, alias: str):
    for mod_name in (
        "meshCreator",
        "schrodinger",
        "electronDensity",
        "poisson",
    ):
        sys.modules.pop(mod_name, None)
    sys.path.insert(0, str(directory))
    try:
        spec = importlib.util.spec_from_file_location(alias, directory / filename)
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        return mod
    finally:
        if str(directory) in sys.path:
            sys.path.remove(str(directory))


class Test3DFemAndSelfConsistent(unittest.TestCase):
    def test_poisson_3d_polynomial_dirichlet(self) -> None:
        # 6-face Dirichlet: u(x,y,z) = x(1-x)y(1-y)z(1-z)
        # -Delta u = 2*(y(1-y)z(1-z) + x(1-x)z(1-z) + x(1-x)y(1-y))
        mesh = Mesh3D(
            nx=16, ny=16, nz=16,
            x0=0.0, xf=1.0, y0=0.0, yf=1.0, z0=0.0, zf=1.0,
            periodic_y=False, periodic_z=False,
        )
        x = mesh.dof_coords[:, 0]
        y = mesh.dof_coords[:, 1]
        z = mesh.dof_coords[:, 2]
        exact = x * (1.0 - x) * y * (1.0 - y) * z * (1.0 - z)
        rhs = 2.0 * (
            y * (1.0 - y) * z * (1.0 - z)
            + x * (1.0 - x) * z * (1.0 - z)
            + x * (1.0 - x) * y * (1.0 - y)
        )

        for method in ("direct", "mg_pcg"):
            with self.subTest(method=method):
                phi = solve_poisson_3d(
                    mesh,
                    eps_rel=1.0,
                    rhs=rhs,
                    prefactor=1.0,
                    dirichlet_all_boundaries=True,
                    phi_boundary=0.0,
                    method=method,
                )
                self.assertLess(float(np.max(np.abs(phi - exact))), 2.5e-3)
                # Discrete FEM residual check
                A = mesh.assemble_stiffness(1.0)
                b = mesh.assemble_load(rhs)
                free = mesh.all_interior_dofs
                res = A[free, :][:, free] @ phi[free] - b[free]
                self.assertLess(float(np.max(np.abs(res))), 1.0e-10)

    def test_3d_periodic_yz_invariance_vs_1d_p1(self) -> None:
        mc1d = _load_from_dir(_DIR_1D, "meshCreator.py", "mc1d_3d_cmp")
        mc3d = _load_from_dir(_DIR_3D, "meshCreator.py", "mc3d_cmp")

        # nx=90 divides 150, 350, 400, 900 evenly
        ma1 = mc1d.meshFunc(nx=90, degree=1)
        ma3 = mc3d.meshFunc(nx=90, ny=6, nz=6, yf=200.0, zf=200.0, geometry="slab")
        m1 = ma1["mesh"]
        m3 = ma3["mesh"]

        phi1 = solve_poisson_1d(m1, ma1["eps_cell"], ma1["nd_cell"])
        phi3 = solve_poisson_3d(m3, ma3["eps_cell"], ma3["nd_cell"])
        phi3_grid = phi3.reshape(m3.nx + 1, m3.ny, m3.nz)
        self.assertLess(float(np.max(np.std(phi3_grid, axis=(1, 2)))), 1.0e-12)
        self.assertLess(float(np.max(np.abs(phi3_grid[:, 0, 0] - phi1))), 1.0e-10)

        ev1, _ = solve_schrodinger_1d(m1, ma1["hb2m_cell"], ma1["band_offset_cell"], n_eigs=3)
        ev3, _ = solve_schrodinger_3d(
            m3, ma3["hb2m_cell"], ma3["band_offset_cell"], n_eigs=3, boundary_mode="x"
        )
        self.assertLess(float(np.max(np.abs(ev3 - ev1))), 1.0e-8)

    def test_schrodinger_3d_infinite_cubic_well_and_orthonormality(self) -> None:
        L = 100.0
        m_eff = 0.063
        hb2m = HB2_OVER_2M0 / m_eff
        mesh = Mesh3D(
            nx=16, ny=16, nz=16,
            x0=0.0, xf=L, y0=0.0, yf=L, z0=0.0, zf=L,
            periodic_y=False, periodic_z=False,
        )
        M = mesh.assemble_mass()

        # First 10 states: (1,1,1)->3, 3x(2,1,1)->6, 3x(2,2,1)->9, 3x(3,1,1)->11
        n_sq_sum = np.array([3, 6, 6, 6, 9, 9, 9, 11, 11, 11], dtype=float)
        exact = hb2m * (math.pi / L) ** 2 * n_sq_sum

        for method in ("shift_invert", "lobpcg"):
            with self.subTest(method=method):
                evals, evecs = solve_schrodinger_3d(
                    mesh, hb2m=hb2m, potential=0.0, n_eigs=10, boundary_mode="all", method=method
                )
                self.assertEqual(len(evals), 10)
                rel_err = float(np.max(np.abs(evals - exact) / exact))
                self.assertLess(rel_err, 6.0e-2)

                gram = evecs @ (M @ evecs.T)
                self.assertLess(float(np.max(np.abs(gram - np.eye(10)))), 1.0e-11)

        ev_si, _ = solve_schrodinger_3d(
            mesh, hb2m=hb2m, potential=0.0, n_eigs=10, boundary_mode="all", method="shift_invert"
        )
        ev_lob, _ = solve_schrodinger_3d(
            mesh, hb2m=hb2m, potential=0.0, n_eigs=10, boundary_mode="all", method="lobpcg"
        )
        self.assertLess(float(np.max(np.abs(ev_lob - ev_si))), 1.0e-8)

    def test_3d_selfconsistent_slab_and_dot_convergence(self) -> None:
        main3d = _load_from_dir(_DIR_3D, "main.py", "main3d_scf")
        mc3d = _load_from_dir(_DIR_3D, "meshCreator.py", "mc3d_scf")

        # 1. Slab (periodic y, z)
        res_slab = main3d.run_simulation(
            nx=16, ny=8, nz=8, yf=200.0, zf=200.0, geometry="slab", verbose=False
        )
        self.assertTrue(res_slab["converged"])
        self.assertLess(res_slab["v_error"], 1.0e-5)
        self.assertLess(res_slab["n_error"], 1.0e-5)

        m_slab = res_slab["mesh"]
        n_slab_grid = res_slab["n_cm3"].reshape(m_slab.nx + 1, m_slab.ny, m_slab.nz)
        x_line = m_slab.dof_coords[:, 0].reshape(m_slab.nx + 1, m_slab.ny, m_slab.nz)[:, 0, 0]
        n_line = np.mean(n_slab_grid, axis=(1, 2))
        peak_ix = int(np.argmax(n_line))
        self.assertGreater(float(np.max(n_line)), 1.0e16)
        self.assertLess(
            float(np.std(n_slab_grid[peak_ix, :, :]) / np.mean(n_slab_grid[peak_ix, :, :])),
            1.0e-10,
        )
        self.assertAlmostEqual(float(n_line[-1]), 0.0, places=6)

        ma_slab = mc3d.meshFunc(nx=m_slab.nx, ny=m_slab.ny, nz=m_slab.nz, yf=m_slab.yf, zf=m_slab.zf, geometry="slab")
        A_s = m_slab.assemble_stiffness(ma_slab["eps_cell"])
        nd_s = spsolve(m_slab.assemble_mass().tocsc(), m_slab.assemble_load(ma_slab["nd_cell"]))
        b_s = Q_OVER_EPS0 * m_slab.assemble_load(nd_s - res_slab["n"])
        free_s = m_slab.x_interior_dofs
        res_s = A_s[free_s, :][:, free_s] @ res_slab["phi"][free_s] - b_s[free_s]
        self.assertLess(float(np.max(np.abs(res_s))), 1.0e-10)

        # 2. Quantum dot (all 6 faces Dirichlet)
        res_dot = main3d.run_simulation(
            nx=16, ny=16, nz=16, yf=400.0, zf=400.0, geometry="dot", verbose=False
        )
        self.assertTrue(res_dot["converged"])
        self.assertLess(res_dot["v_error"], 1.0e-5)
        self.assertLess(res_dot["n_error"], 1.0e-5)

        m_dot = res_dot["mesh"]
        self.assertLess(float(np.max(np.abs(res_dot["n_cm3"][m_dot.all_boundary_dofs]))), 1.0e-10)
        ma_dot = mc3d.meshFunc(nx=m_dot.nx, ny=m_dot.ny, nz=m_dot.nz, yf=m_dot.yf, zf=m_dot.zf, geometry="dot")
        A_d = m_dot.assemble_stiffness(ma_dot["eps_cell"])
        nd_d = spsolve(m_dot.assemble_mass().tocsc(), m_dot.assemble_load(ma_dot["nd_cell"]))
        b_d = Q_OVER_EPS0 * m_dot.assemble_load(nd_d - res_dot["n"])
        free_d = m_dot.all_interior_dofs
        res_d = A_d[free_d, :][:, free_d] @ res_dot["phi"][free_d] - b_d[free_d]
        self.assertLess(float(np.max(np.abs(res_d))), 1.0e-10)

    def test_3d_periodic_yz_thermodynamic_limit_converges_to_1d_sheet_density(self) -> None:
        ed1d = _load_from_dir(_DIR_1D, "electronDensity.py", "ed1d_thermo")
        ed3d = _load_from_dir(_DIR_3D, "electronDensity.py", "ed3d_thermo")

        Lx, Ly, Lz = 100.0, 200.0, 200.0
        m_eff = 0.063
        hb2m = HB2_OVER_2M0 / m_eff
        fermi = 0.15
        T = 300.0
        cutoff = fermi + 20.0 * K_B_EV * T

        m1 = Mesh1D(nx=80, x0=0.0, xf=Lx, degree=2)
        ev1, _ = solve_schrodinger_1d(m1, hb2m=hb2m, potential=0.0, energy_cutoff=cutoff, min_eigs=6)
        sheet_1d = float(np.sum(ed1d.electronOccupationState(ev1, fermi, temperature=T, m_eff_ratio=m_eff)))

        m3 = Mesh3D(
            nx=12, ny=16, nz=16,
            x0=0.0, xf=Lx, y0=0.0, yf=Ly, z0=0.0, zf=Lz,
            periodic_y=True, periodic_z=True,
        )
        ev3, _ = solve_schrodinger_3d(
            m3, hb2m=hb2m, potential=0.0, energy_cutoff=cutoff, min_eigs=40, boundary_mode="x"
        )
        nk_3d = ed3d.electronOccupationState(ev3, fermi, temperature=T, m_eff_ratio=m_eff)
        sheet_3d = float(np.sum(nk_3d) / (Ly * Lz))

        self.assertLess(abs(sheet_3d - sheet_1d) / sheet_1d, 0.05)


if __name__ == "__main__":
    unittest.main()
