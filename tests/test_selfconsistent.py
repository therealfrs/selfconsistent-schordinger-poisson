"""End-to-end 1D/2D self-consistent tests, consistency checks, and repo syntax checks."""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import spsolve

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CODE_DIR = _REPO_ROOT / "code"
_DIR_1D = _CODE_DIR / "selfcons1D"
_DIR_2D = _CODE_DIR / "selfcons2D"

if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from fem_backend import Q_OVER_EPS0, solve_poisson_1d, solve_poisson_2d, solve_schrodinger_1d, solve_schrodinger_2d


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


class TestSelfConsistent(unittest.TestCase):
    def test_1d_selfconsistent_convergence_residual_and_2deg_localization(self) -> None:
        main1d = _load_from_dir(_DIR_1D, "main.py", "main1d_mod")
        mc1d = _load_from_dir(_DIR_1D, "meshCreator.py", "mc1d_mod")

        res = main1d.run_simulation(verbose=False)
        self.assertTrue(res["converged"])
        self.assertLess(res["v_error"], 1.0e-5)
        self.assertLess(res["n_error"], 1.0e-5)

        mesh = res["mesh"]
        x = mesh.dof_coords
        n_cm3 = res["n_cm3"]
        self.assertGreater(float(np.max(n_cm3)), 1.0e16)
        # 2DEG pocket forms in GaAs2 channel near the AlGaAs2/GaAs2 interface (x in [400, 550] A)
        peak_2deg = float(np.max(n_cm3[(x >= 400.0) & (x <= 550.0)]))
        barrier_val = float(np.max(n_cm3[(x >= 250.0) & (x < 400.0)]))
        far_sub = float(np.max(n_cm3[x >= 850.0]))
        self.assertGreater(peak_2deg, 1.0e17)
        self.assertGreater(peak_2deg, barrier_val)
        self.assertLess(far_sub, peak_2deg)
        self.assertAlmostEqual(float(n_cm3[-1]), 0.0, places=6)

        # Verify Poisson FEM residual on converged state
        mesh_array = mc1d.meshFunc(nx=mesh.nx, degree=mesh.degree)
        A = mesh.assemble_stiffness(mesh_array["eps_cell"])
        nd_dof = spsolve(
            mesh.assemble_mass().tocsc(), mesh.assemble_load(mesh_array["nd_cell"])
        )
        b = Q_OVER_EPS0 * mesh.assemble_load(nd_dof - res["n"])
        free = mesh.interior_dofs
        residual = A[free, :][:, free] @ res["phi"][free] - b[free]
        self.assertLess(float(np.max(np.abs(residual))), 1.0e-10)

    def test_2d_selfconsistent_convergence_residual_and_y_uniformity(self) -> None:
        main2d = _load_from_dir(_DIR_2D, "main.py", "main2d_mod")
        mc2d = _load_from_dir(_DIR_2D, "meshCreator.py", "mc2d_mod")

        res = main2d.run_simulation(verbose=False)
        self.assertTrue(res["converged"])
        self.assertLess(res["v_error"], 1.0e-5)
        self.assertLess(res["n_error"], 1.0e-5)

        mesh = res["mesh"]
        n_grid = res["n_cm3"].reshape(mesh.nx + 1, mesh.ny)
        x_line = mesh.dof_coords[:, 0].reshape(mesh.nx + 1, mesh.ny)[:, 0]
        n_line = np.mean(n_grid, axis=1)
        peak_ix = int(np.argmax(n_line))
        self.assertGreater(float(np.max(n_line)), 1.0e16)
        # 2DEG pocket forms in GaAs2 channel near the AlGaAs2/GaAs2 interface (x in [400, 550] A)
        peak_2deg = float(np.max(n_line[(x_line >= 400.0) & (x_line <= 550.0)]))
        barrier_val = float(np.max(n_line[(x_line >= 250.0) & (x_line < 400.0)]))
        far_sub = float(np.max(n_line[x_line >= 850.0]))
        self.assertGreater(peak_2deg, 1.0e17)
        self.assertGreater(peak_2deg, barrier_val)
        self.assertLess(far_sub, peak_2deg)
        self.assertAlmostEqual(float(n_line[-1]), 0.0, places=6)
        # Periodic y-invariant structure should produce y-uniform electron density
        rel_std_y = float(np.std(n_grid[peak_ix, :]) / np.mean(n_grid[peak_ix, :]))
        self.assertLess(rel_std_y, 1.0e-10)

        # Verify Poisson FEM residual on converged state
        mesh_array = mc2d.meshFunc(nx=mesh.nx, ny=mesh.ny, yf=mesh.yf, periodic_y=True)
        A = mesh.assemble_stiffness(mesh_array["eps_cell"])
        nd_dof = spsolve(
            mesh.assemble_mass().tocsc(), mesh.assemble_load(mesh_array["nd_cell"])
        )
        b = Q_OVER_EPS0 * mesh.assemble_load(nd_dof - res["n"])
        free = mesh.x_interior_dofs
        residual = A[free, :][:, free] @ res["phi"][free] - b[free]
        self.assertLess(float(np.max(np.abs(residual))), 1.0e-10)

    def test_1d_vs_2d_y_invariance_poisson_and_schrodinger(self) -> None:
        mc1d = _load_from_dir(_DIR_1D, "meshCreator.py", "mc1d_cmp")
        mc2d = _load_from_dir(_DIR_2D, "meshCreator.py", "mc2d_cmp")

        # Use identical P1 x-discretization (nx=90 divides 150, 350, 400, 900 evenly)
        ma1 = mc1d.meshFunc(nx=90, degree=1)
        ma2 = mc2d.meshFunc(nx=90, ny=8, yf=200.0, periodic_y=True)
        m1 = ma1["mesh"]
        m2 = ma2["mesh"]

        phi1 = solve_poisson_1d(m1, ma1["eps_cell"], ma1["nd_cell"])
        phi2 = solve_poisson_2d(m2, ma2["eps_cell"], ma2["nd_cell"])
        phi2_grid = phi2.reshape(m2.nx + 1, m2.ny)
        self.assertLess(float(np.max(np.std(phi2_grid, axis=1))), 1.0e-12)
        self.assertLess(float(np.max(np.abs(phi2_grid[:, 0] - phi1))), 1.0e-10)

        ev1, _ = solve_schrodinger_1d(m1, ma1["hb2m_cell"], ma1["band_offset_cell"], n_eigs=3)
        ev2, _ = solve_schrodinger_2d(m2, ma2["hb2m_cell"], ma2["band_offset_cell"], n_eigs=3)
        self.assertLess(float(np.max(np.abs(ev2 - ev1))), 1.0e-8)

    def test_out_txt_export_in_tempdir(self) -> None:
        main1d = _load_from_dir(_DIR_1D, "main.py", "main1d_out")
        main2d = _load_from_dir(_DIR_2D, "main.py", "main2d_out")

        with tempfile.TemporaryDirectory() as tmpdir:
            out1 = Path(tmpdir) / "out1d.txt"
            out2 = Path(tmpdir) / "out2d.txt"
            with contextlib.redirect_stdout(io.StringIO()):
                rc1 = main1d.main(["--out", str(out1), "--max-iter", "60"])
                rc2 = main2d.main(["--out", str(out2), "--max-iter", "60"])
            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)
            self.assertTrue(out1.exists())
            self.assertTrue(out2.exists())
            lines1 = out1.read_text(encoding="utf-8").strip().splitlines()
            lines2 = out2.read_text(encoding="utf-8").strip().splitlines()
            self.assertGreater(len(lines1), 10)
            self.assertGreater(len(lines2), 10)

    def test_shell_scripts_and_all_repo_python_syntax(self) -> None:
        for script in (_DIR_1D / "script.sh", _DIR_2D / "script.sh"):
            self.assertTrue(os.access(script, os.X_OK), f"{script} must be executable")
            proc = subprocess.run(
                ["bash", "-n", str(script)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

        py_files = sorted(_REPO_ROOT.rglob("*.py"))
        self.assertGreater(len(py_files), 20)
        for py_file in py_files:
            source = py_file.read_text(encoding="utf-8")
            ast.parse(source, filename=str(py_file))


if __name__ == "__main__":
    unittest.main()
