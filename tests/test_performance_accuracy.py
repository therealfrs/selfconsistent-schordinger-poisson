"""Performance backend equivalence, graded mesh, warm-start, and script tests."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import unittest
from pathlib import Path

import mpmath
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CODE_DIR = _REPO_ROOT / "code"
_DIR_1D = _CODE_DIR / "selfcons1D"
_DIR_2D = _CODE_DIR / "selfcons2D"
_DIR_3D = _CODE_DIR / "selfcons3D"

if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from fem_backend import (
    HB2_OVER_2M0,
    K_B_EV,
    Mesh1D,
    Mesh2D,
    solve_poisson_1d,
    solve_poisson_2d,
    solve_schrodinger_1d,
    solve_schrodinger_2d,
)
from fem_3d import Mesh3D, solve_poisson_3d, solve_schrodinger_3d
from solvers_fast import CachedPoissonSolver, CachedSchrodingerSolver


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


class TestPerformanceAndAccuracy(unittest.TestCase):
    def test_vectorized_2d_electron_density_matches_mpmath_all_regimes(self) -> None:
        ed2d = _load_from_dir(_DIR_2D, "electronDensity.py", "ed2d_vec_test")
        m_eff = 0.063
        hb2m_eff = HB2_OVER_2M0 / m_eff
        T = 100.0
        kT = K_B_EV * T
        fermi = 0.10

        # Cover all quadrature branches: eta < -740, eta < -35, -35 <= eta <= 0, 0 < eta <= 40, eta > 40
        etas = np.array([-800.0, -45.0, -35.0, -10.0, -0.1, 0.0, 0.1, 15.0, 45.0, 120.0])
        eks = fermi - etas * kT
        vals = ed2d.electronOccupationState(eks, fermi, temperature=T, m_eff_ratio=m_eff)
        self.assertEqual(vals[0], 0.0)

        with mpmath.workdps(50):
            pref = (1.0 / mpmath.pi) * mpmath.sqrt(kT / hb2m_eff)
            for eta, val in zip(etas[1:], vals[1:]):
                u_pts = [0.0, float(mpmath.sqrt(eta))] if eta > 0.0 else [0.0]
                ref = float(
                    pref
                    * mpmath.quad(
                        lambda u: 2.0 / (1.0 + mpmath.exp(u * u - eta)),
                        u_pts + [mpmath.inf],
                    )
                )
                self.assertLess(abs(val - ref) / max(ref, 1.0e-30), 1.0e-11)

    def test_1d_backends_match_reference(self) -> None:
        mc1d = _load_from_dir(_DIR_1D, "meshCreator.py", "mc1d_backend_cmp")
        ma = mc1d.meshFunc(nx=120, degree=2)
        mesh = ma["mesh"]

        phi_direct = solve_poisson_1d(mesh, ma["eps_cell"], ma["nd_cell"], method="direct")
        phi_banded = solve_poisson_1d(mesh, ma["eps_cell"], ma["nd_cell"], method="banded")
        self.assertLess(float(np.max(np.abs(phi_banded - phi_direct))), 1.0e-12)

        ev_si, psi_si = solve_schrodinger_1d(
            mesh, ma["hb2m_cell"], ma["band_offset_cell"], n_eigs=5, method="shift_invert"
        )
        ev_bd, psi_bd = solve_schrodinger_1d(
            mesh, ma["hb2m_cell"], ma["band_offset_cell"], n_eigs=5, method="banded"
        )
        self.assertLess(float(np.max(np.abs(ev_bd - ev_si))), 1.0e-10)
        for i in range(5):
            self.assertLess(float(np.max(np.abs(psi_bd[i] - psi_si[i]))), 1.0e-8)

    def test_2d_backends_match_reference(self) -> None:
        mc2d = _load_from_dir(_DIR_2D, "meshCreator.py", "mc2d_backend_cmp")
        ma = mc2d.meshFunc(nx=30, ny=16, yf=200.0, periodic_y=True)
        mesh = ma["mesh"]

        phi_direct = solve_poisson_2d(mesh, ma["eps_cell"], ma["nd_cell"], method="direct")
        phi_mg = solve_poisson_2d(mesh, ma["eps_cell"], ma["nd_cell"], method="mg_pcg")
        self.assertLess(float(np.max(np.abs(phi_mg - phi_direct))), 1.0e-10)

        ev_si, psi_si = solve_schrodinger_2d(
            mesh, ma["hb2m_cell"], ma["band_offset_cell"], n_eigs=4, method="shift_invert"
        )
        ev_lob, psi_lob = solve_schrodinger_2d(
            mesh, ma["hb2m_cell"], ma["band_offset_cell"], n_eigs=4, method="lobpcg"
        )
        self.assertLess(float(np.max(np.abs(ev_lob - ev_si))), 1.0e-8)
        M = mesh.unit_mass_matrix()
        gram = psi_lob @ (M @ psi_lob.T)
        self.assertLess(float(np.max(np.abs(gram - np.eye(4)))), 1.0e-12)

    def test_3d_backends_match_reference(self) -> None:
        mesh = Mesh3D(nx=12, ny=8, nz=8, x0=0.0, xf=1.0, y0=0.0, yf=1.0, z0=0.0, zf=1.0, periodic_y=True, periodic_z=True)
        mesh.mark_subdomains([(0.0, 0.5), (0.5, 1.0)])
        eps_cell = mesh.cell_values_from_subdomains([13.1, 12.248])
        hb2m_cell = HB2_OVER_2M0 / mesh.cell_values_from_subdomains([0.063, 0.0879])
        v_cell = mesh.cell_values_from_subdomains([0.0, 0.24])
        rhs = np.sin(np.pi * mesh.dof_coords[:, 0]) + 0.1 * np.cos(2.0 * np.pi * mesh.dof_coords[:, 1])

        phi_direct = solve_poisson_3d(mesh, eps_cell, rhs, prefactor=1.0, method="direct")
        phi_mg = solve_poisson_3d(mesh, eps_cell, rhs, prefactor=1.0, method="mg_pcg")
        self.assertLess(float(np.max(np.abs(phi_mg - phi_direct))), 1.0e-10)

        ev_si, _ = solve_schrodinger_3d(mesh, hb2m_cell, v_cell, n_eigs=4, boundary_mode="x", method="shift_invert")
        ev_lob, psi_lob = solve_schrodinger_3d(mesh, hb2m_cell, v_cell, n_eigs=4, boundary_mode="x", method="lobpcg")
        self.assertLess(float(np.max(np.abs(ev_lob - ev_si))), 1.0e-8)
        M = mesh.unit_mass_matrix()
        self.assertLess(float(np.max(np.abs(psi_lob @ (M @ psi_lob.T) - np.eye(4)))), 1.0e-12)

    def test_graded_meshes_1d_2d_3d(self) -> None:
        # 1D graded mesh: quadratic clustering near x=0
        t1 = np.linspace(0.0, 1.0, 41)
        xs1 = t1 ** 2
        m1 = Mesh1D(nx=40, x0=0.0, xf=1.0, degree=2, xs=xs1)
        self.assertAlmostEqual(m1.integrate(np.ones(m1.n_dof)), 1.0, places=12)
        phi1 = solve_poisson_1d(m1, eps_rel=1.0, rhs=2.0, phi_left=0.0, phi_right=0.0, prefactor=1.0)
        x1 = m1.dof_coords
        self.assertLess(float(np.max(np.abs(phi1 - x1 * (1.0 - x1)))), 1.0e-11)

        # 2D graded mesh
        t2 = np.linspace(0.0, 1.0, 21)
        xs2 = 0.5 * (1.0 + np.tanh(2.0 * (t2 - 0.5)) / np.tanh(1.0))
        ys2 = np.linspace(0.0, 1.0, 17) ** 1.3
        m2 = Mesh2D(nx=20, ny=16, x0=0.0, xf=1.0, y0=0.0, yf=1.0, periodic_y=False, xs=xs2, ys=ys2)
        self.assertAlmostEqual(m2.integrate(np.ones(m2.n_dof)), 1.0, places=12)
        xb, yb = m2.dof_coords[:, 0], m2.dof_coords[:, 1]
        rhs2 = 2.0 * (xb * (1.0 - xb) + yb * (1.0 - yb))
        ps2 = CachedPoissonSolver(m2, eps_rel=1.0, bc_dofs=m2.all_boundary_dofs, prefactor=1.0)
        phi2 = ps2.solve(rhs2, bc_vals=0.0)
        self.assertLess(float(np.max(np.abs(phi2 - xb * (1.0 - xb) * yb * (1.0 - yb)))), 2.0e-3)

        # 3D graded mesh
        t3 = np.linspace(0.0, 1.0, 11)
        xs3 = t3 ** 1.2
        ys3 = 0.5 * (1.0 + np.tanh(1.5 * (t3 - 0.5)) / np.tanh(0.75))
        zs3 = t3
        m3 = Mesh3D(
            nx=10, ny=10, nz=10,
            x0=0.0, xf=1.0, y0=0.0, yf=1.0, z0=0.0, zf=1.0,
            periodic_y=False, periodic_z=False, xs=xs3, ys=ys3, zs=zs3,
        )
        self.assertAlmostEqual(m3.integrate(np.ones(m3.n_dof)), 1.0, places=12)
        x3, y3, z3 = m3.dof_coords[:, 0], m3.dof_coords[:, 1], m3.dof_coords[:, 2]
        rhs3 = 2.0 * (
            y3 * (1.0 - y3) * z3 * (1.0 - z3)
            + x3 * (1.0 - x3) * z3 * (1.0 - z3)
            + x3 * (1.0 - x3) * y3 * (1.0 - y3)
        )
        phi3 = solve_poisson_3d(
            m3, eps_rel=1.0, rhs=rhs3, prefactor=1.0, dirichlet_all_boundaries=True
        )
        self.assertLess(float(np.max(np.abs(phi3 - x3 * (1.0 - x3) * y3 * (1.0 - y3) * z3 * (1.0 - z3)))), 5.0e-3)

    def test_warm_start_reset_and_fermi_bc_changes(self) -> None:
        # 1. CachedSchrodingerSolver warm-start must not corrupt results when potential/cutoff changes
        mesh = Mesh2D(nx=24, ny=12, x0=0.0, xf=100.0, y0=0.0, yf=100.0, periodic_y=True)
        solver = CachedSchrodingerSolver(mesh, hb2m=HB2_OVER_2M0 / 0.063, free_dofs=mesh.x_interior_dofs, method="lobpcg")
        x = mesh.dof_coords[:, 0]
        v1 = 0.3 * np.exp(-((x - 50.0) / 15.0) ** 2)
        v2 = 0.1 * ((x - 30.0) / 50.0) ** 2

        solver.solve(v1, energy_cutoff=0.25, min_eigs=4)
        ev_warm, _ = solver.solve(v2, energy_cutoff=0.65, min_eigs=6)
        solver.reset_warm_start()
        ev_fresh, _ = solve_schrodinger_2d(
            mesh, hb2m=HB2_OVER_2M0 / 0.063, potential=v2, energy_cutoff=0.65, min_eigs=6, method="shift_invert"
        )
        self.assertEqual(len(ev_warm), len(ev_fresh))
        n_cmp = len(ev_warm)
        self.assertGreaterEqual(n_cmp, 6)
        self.assertLess(float(np.max(np.abs(ev_warm - ev_fresh))), 1.0e-8)

        # 2. CachedPoissonSolver warm-start with changing RHS & BCs
        psolver = CachedPoissonSolver(mesh, eps_rel=12.0, bc_dofs=mesh.x_boundary_dofs, prefactor=1.0, method="mg_pcg")
        rhs1 = np.ones(mesh.n_dof)
        rhs2 = -2.5 * np.sin(np.pi * x / 100.0)
        _ = psolver.solve(rhs1, bc_vals=np.zeros(len(mesh.x_boundary_dofs)))
        bc_vals2 = np.where(np.isin(mesh.x_boundary_dofs, mesh.left_dofs), 0.2, -0.3)
        phi2 = psolver.solve(rhs2, bc_vals=bc_vals2)
        phi2_ref = solve_poisson_2d(mesh, eps_rel=12.0, rhs=rhs2, phi_left=0.2, phi_right=-0.3, prefactor=1.0, method="direct")
        self.assertLess(float(np.max(np.abs(phi2 - phi2_ref))), 1.0e-10)

        # 3. End-to-end sequential run_simulation with different fermi_energy / geometries
        main1d = _load_from_dir(_DIR_1D, "main.py", "main1d_ws")
        r_low = main1d.run_simulation(fermi_energy=0.05, verbose=False)
        r_high = main1d.run_simulation(fermi_energy=0.20, verbose=False)
        self.assertTrue(r_low["converged"])
        self.assertTrue(r_high["converged"])
        self.assertGreater(float(np.max(r_high["n_cm3"])), float(np.max(r_low["n_cm3"])))

    def test_selfcons3d_script_executable_and_syntax(self) -> None:
        script = _DIR_3D / "script.sh"
        self.assertTrue(script.exists(), f"{script} missing")
        self.assertTrue(os.access(script, os.X_OK), f"{script} must be executable")
        proc = subprocess.run(
            ["bash", "-n", str(script)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
