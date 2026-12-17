"""2D effective-mass Schrödinger equation solver using cached FEM operators."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

_CODE_DIR = Path(__file__).resolve().parent.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from fem_backend import CachedSchrodingerSolver, K_B_EV


def _array_digest(arr: np.ndarray) -> bytes:
    c_arr = np.ascontiguousarray(arr, dtype=float)
    return hashlib.blake2b(c_arr.tobytes(), digest_size=16).digest()


def _get_cached_schrodinger_solver(
    meshArray: dict,
    dirichlet_all_boundaries: bool,
    method: str,
) -> CachedSchrodingerSolver:
    mesh = meshArray["mesh"]
    hb2m_cell = np.asarray(meshArray["hb2m_cell"], dtype=float)
    free_dofs = (
        mesh.all_interior_dofs if dirichlet_all_boundaries else mesh.x_interior_dofs
    )
    bc_key = "all" if dirichlet_all_boundaries else "x"
    cache_key = (id(mesh), bc_key, method, _array_digest(hb2m_cell))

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
    dirichlet_all_boundaries: bool = False,
    method: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Solve the 2D BenDaniel-Duke Schrödinger equation (Dirichlet in x, periodic in y).

    Returns L2-normalized eigenfunctions (iint |psi|^2 dx dy = 1) and sorted
    eigenvalues (eV) covering all states up to E_F + 20 * k_B * T.
    """
    solver = _get_cached_schrodinger_solver(
        meshArray, bool(dirichlet_all_boundaries), method
    )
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
