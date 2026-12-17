"""2D variable-permittivity Poisson equation solver using cached FEM operators."""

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
    bc_dofs = np.concatenate([mesh.left_dofs, mesh.right_dofs])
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
    """Solve -div(eps_rel grad(phi)) = (q / eps0) * (N_D - n) on the 2D mesh.

    Dirichlet BCs are enforced on the exterior x = x0 and x = xf boundaries
    (with periodicity in y encoded in the Mesh2D DOF map).
    """
    mesh = meshArray["mesh"]
    solver, bc_dofs = _get_cached_poisson_solver(meshArray, method)
    n_left = len(mesh.left_dofs)
    bc_vals = np.empty(len(bc_dofs), dtype=float)
    bc_vals[:n_left] = float(phi_left)
    bc_vals[n_left:] = float(phi_right)

    n_dof = np.asarray(electronDensity, dtype=float)
    return solver.solve_from_density(n_dof, bc_vals)
