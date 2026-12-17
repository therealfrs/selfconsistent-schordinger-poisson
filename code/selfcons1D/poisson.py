"""1D variable-permittivity Poisson equation solver using cached FEM operators."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

_CODE_DIR = Path(__file__).resolve().parent.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from fem_backend import CachedPoissonSolver, Q_OVER_EPS0


def _array_digest(arr: np.ndarray) -> bytes:
    c_arr = np.ascontiguousarray(arr, dtype=float)
    return hashlib.blake2b(c_arr.tobytes(), digest_size=16).digest()


def _get_cached_poisson_solver(
    meshArray: dict, method: str
) -> tuple[CachedPoissonSolver, np.ndarray]:
    mesh = meshArray["mesh"]
    eps_cell = np.asarray(meshArray["eps_cell"], dtype=float)
    nd_cell = np.asarray(meshArray["nd_cell"], dtype=float)
    bc_dofs = np.array([mesh.left_dof, mesh.right_dof], dtype=np.int64)
    cache_key = (
        id(mesh),
        "x",
        method,
        _array_digest(eps_cell),
        _array_digest(nd_cell),
    )

    cache = meshArray.setdefault("_poisson_cache", {})
    solver = cache.get(cache_key)
    if solver is None:
        solver = CachedPoissonSolver(
            mesh=mesh,
            eps_rel=eps_cell,
            bc_dofs=bc_dofs,
            prefactor=Q_OVER_EPS0,
            nd_cell=nd_cell,
            method=method,
        )
        cache[cache_key] = solver
    return solver, bc_dofs


def poissonEq(
    electronDensity: np.ndarray,
    meshArray: dict,
    phi_left: float = 0.0,
    phi_right: float = 0.0,
    method: str = "auto",
) -> np.ndarray:
    """Solve -d/dx(eps_rel dphi/dx) = (q / eps0) * (N_D - n) on the 1D mesh.

    Parameters
    ----------
    electronDensity : array_like
        Electron density n(x) in 1/A^3 on mesh DOFs.
    meshArray : dict
        Mesh and material dictionary returned by ``meshCreator.meshFunc()``.
    phi_left, phi_right : float
        Dirichlet electrostatic potential BCs (V) at x = x0 and x = xf.
    method : str
        Solver backend (``"auto"``, ``"banded"``, ``"direct"``, ``"mg_pcg"``).
    """
    solver, _ = _get_cached_poisson_solver(meshArray, method)
    bc_vals = np.array([float(phi_left), float(phi_right)], dtype=float)
    n_dof = np.asarray(electronDensity, dtype=float)
    return solver.solve_from_density(n_dof, bc_vals)
