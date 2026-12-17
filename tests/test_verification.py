"""Tests for 1D verification suite (verify.py) and root schrodinger.py."""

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
_FRAGMENTS_DIR = _CODE_DIR / "code fragments"

for _p in (str(_CODE_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fem_backend import Q_OVER_EPS0


def _load_from_dir(directory: Path, filename: str, alias: str):
    for mod_name in (
        "meshCreator",
        "meshCreator2",
        "schrodinger",
        "vschrodinger",
        "electronDensity",
        "velectronDensity",
        "poisson",
        "vpoisson",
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


class TestVerification(unittest.TestCase):
    def test_bendaniel_duke_analytical_finite_well(self) -> None:
        mc2 = _load_from_dir(_FRAGMENTS_DIR, "meshCreator2.py", "verify_mc2")
        verify = _load_from_dir(_FRAGMENTS_DIR, "verify.py", "verify_mod")

        mesh_array = mc2.meshFunc()
        res = verify.verify_bendaniel_duke(mesh_array)
        self.assertGreaterEqual(len(res["exact_eigenvalues"]), 2)
        self.assertLess(res["max_abs_error_ev"], 1.0e-4)

    def test_verify_end_to_end_convergence_and_poisson_residual(self) -> None:
        mc2 = _load_from_dir(_FRAGMENTS_DIR, "meshCreator2.py", "verify_mc2_e2e")
        verify = _load_from_dir(_FRAGMENTS_DIR, "verify.py", "verify_mod_e2e")

        result = verify.run_verification(verbose=False)
        self.assertTrue(result["converged"])
        self.assertLess(result["v_error"], 1.0e-5)
        self.assertLess(result["n_error"], 1.0e-5)
        self.assertLess(result["analytical"]["max_abs_error_ev"], 1.0e-4)

        # Verify Poisson FEM residual ||A_int * phi_int - b_int||_inf
        mesh = result["mesh"]
        mesh_array = mc2.meshFunc(nx=mesh.nx, degree=mesh.degree)
        A = mesh.assemble_stiffness(mesh_array["eps_cell"])
        nd_dof = spsolve(
            mesh.assemble_mass().tocsc(), mesh.assemble_load(mesh_array["nd_cell"])
        )
        b = Q_OVER_EPS0 * mesh.assemble_load(nd_dof - result["n"])
        free = mesh.interior_dofs
        residual = A[free, :][:, free] @ result["phi"][free] - b[free]
        self.assertLess(float(np.max(np.abs(residual))), 1.0e-10)

    def test_root_schrodinger_infinite_well(self) -> None:
        root_sch = _load_from_dir(_REPO_ROOT, "schrodinger.py", "root_schrodinger")
        evals, _, _ = root_sch.solve_infinite_well(nx=36, ny=36, n_eigs=4)
        exact = (math.pi ** 2) * np.array([2.0, 5.0, 5.0, 8.0])
        rel_err = np.max(np.abs(evals - exact) / exact)
        self.assertLess(rel_err, 1.0e-2)


if __name__ == "__main__":
    unittest.main()
