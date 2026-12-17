"""3D variable-permittivity Poisson equation solver with lazy solver caching."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

_CODE_DIR = Path(__file__).resolve().parent.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from fem_backend import Q_OVER_EPS0
from solvers_fast import CachedPoissonSolver


def _array_digest(arr: np.ndarray) -> bytes:
    c_arr = np.ascontiguousarray(arr, dtype=float)
    return hashlib.blake2b(c_arr.tobytes(), digest_size=16).digest()


def _get_cached_poisson_solver(
    meshArray: dict,
    dirichlet_all_boundaries: bool,
    method: str,
) -> tuple[CachedPoissonSolver, np.ndarray]:
    mesh = meshArray["mesh"]
    eps_cell = np.asarray(meshArray["eps_cell"], dtype=float)
    nd_cell = np.asarray(meshArray["nd_cell"], dtype=float)

    bc_dofs = mesh.all_boundary_dofs if dirichlet_all_boundaries else mesh.x_boundary_dofs
    bc_key = "all" if dirichlet_all_boundaries else "x"
    cache_key = (
        id(mesh),
        bc_key,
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
    dirichlet_all_boundaries: bool | None = None,
    phi_boundary: float = 0.0,
    method: str = "auto",
) -> np.ndarray:
    """Solve -div(eps_rel grad(phi)) = (q / eps0) * (N_D - n) on the 3D mesh."""
    mesh = meshArray["mesh"]
    if dirichlet_all_boundaries is None:
        dirichlet_all_boundaries = meshArray.get("geometry", "slab") != "slab"

    solver, bc_dofs = _get_cached_poisson_solver(
        meshArray, bool(dirichlet_all_boundaries), method
    )
    if dirichlet_all_boundaries:
        bc_vals = np.full(len(bc_dofs), float(phi_boundary), dtype=float)
    else:
        n_left = len(mesh.left_dofs)
        bc_vals = np.empty(len(bc_dofs), dtype=float)
        bc_vals[:n_left] = float(phi_left)
        bc_vals[n_left:] = float(phi_right)

    n_dof = np.asarray(electronDensity, dtype=float)
    return solver.solve_from_density(n_dof, bc_vals)
