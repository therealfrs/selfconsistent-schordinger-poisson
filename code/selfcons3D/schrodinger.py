"""3D effective-mass Schrödinger equation solver with lazy solver caching."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

_CODE_DIR = Path(__file__).resolve().parent.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from fem_backend import K_B_EV
from solvers_fast import CachedSchrodingerSolver


def _array_digest(arr: np.ndarray) -> bytes:
    c_arr = np.ascontiguousarray(arr, dtype=float)
    return hashlib.blake2b(c_arr.tobytes(), digest_size=16).digest()


def _resolve_boundary_mode(meshArray: dict, boundary_mode: str | None) -> str:
    if boundary_mode is not None:
        return boundary_mode
    geom = meshArray.get("geometry", "slab")
    if geom == "slab":
        return "x"
    if geom == "wire":
        return "xy"
    if geom == "dot":
        return "all"
    raise ValueError(f"Unknown geometry {geom!r}")


def _get_cached_schrodinger_solver(
    meshArray: dict,
    boundary_mode: str,
    method: str,
) -> CachedSchrodingerSolver:
    mesh = meshArray["mesh"]
    hb2m_cell = np.asarray(meshArray["hb2m_cell"], dtype=float)
    if boundary_mode == "x":
        free_dofs = mesh.x_interior_dofs
    elif boundary_mode == "xy":
        free_dofs = mesh.xy_interior_dofs
    elif boundary_mode == "all":
        free_dofs = mesh.all_interior_dofs
    else:
        raise ValueError(f"Invalid boundary_mode {boundary_mode!r}; expected 'x', 'xy', or 'all'")

    cache_key = (id(mesh), boundary_mode, method, _array_digest(hb2m_cell))
    cache = meshArray.setdefault("_schrodinger_cache", {})
    solver = cache.get(cache_key)
    if solver is None:
        solver = CachedSchrodingerSolver(
            mesh=mesh,
            hb2m=hb2m_cell,
            free_dofs=free_dofs,
            method=method,
        )
        cache[cache_key] = solver
    return solver


def schrodingerEq(
    potential: np.ndarray,
    meshArray: dict,
    fermiEnergy: float,
    temperature: float = 4.0,
    n_eigs: int | None = None,
    min_eigs: int = 6,
    boundary_mode: str | None = None,
    method: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Solve the 3D BenDaniel-Duke Schrödinger equation with L2-normalized modes."""
    mode = _resolve_boundary_mode(meshArray, boundary_mode)
    solver = _get_cached_schrodinger_solver(meshArray, mode, method)
    cutoff = (
        None
        if n_eigs is not None
        else float(fermiEnergy) + 20.0 * K_B_EV * float(temperature)
    )
    return solver.solve(
        potential=potential,
        n_eigs=n_eigs,
        energy_cutoff=cutoff,
        min_eigs=min_eigs,
    )
