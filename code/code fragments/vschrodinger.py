"""1D effective-mass Schrödinger solver for the verification benchmark."""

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
    meshArray: dict, method: str
) -> CachedSchrodingerSolver:
    mesh = meshArray["mesh"]
    hb2m_cell = np.asarray(meshArray["hb2m_cell"], dtype=float)
    cache_key = (id(mesh), "x", method, _array_digest(hb2m_cell))

    cache = meshArray.setdefault("_schrodinger_cache", {})
    solver = cache.get(cache_key)
    if solver is None:
        solver = CachedSchrodingerSolver(
            mesh=mesh,
            hb2m=hb2m_cell,
            free_dofs=mesh.interior_dofs,
            method=method,
        )
        cache[cache_key] = solver
    return solver


def schrodingerEq(
    potential: np.ndarray,
    meshArray: dict,
    fermiEnergy: float = 0.1,
    temperature: float = 300.0,
    n_eigs: int | None = None,
    min_eigs: int = 6,
    method: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Solve 1D BenDaniel-Duke Schrödinger equation with Dirichlet BCs.

    Applies kinetic prefactor hbar^2 / (2 m*(x)) on physical coordinates,
    enforces psi(x0) = psi(xf) = 0, and returns sorted eigenvalues (eV) and
    L2-normalized eigenfunctions (int |psi|^2 dx = 1).
    """
    solver = _get_cached_schrodinger_solver(meshArray, method)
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
