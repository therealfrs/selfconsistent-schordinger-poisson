"""1D effective-mass Schrödinger solver for the verification benchmark."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_CODE_DIR = Path(__file__).resolve().parent.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from fem_backend import K_B_EV, solve_schrodinger_1d


def schrodingerEq(
    potential: np.ndarray,
    meshArray: dict,
    fermiEnergy: float = 0.1,
    temperature: float = 300.0,
    n_eigs: int | None = None,
    min_eigs: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve 1D BenDaniel-Duke Schrödinger equation with Dirichlet BCs.

    Applies kinetic prefactor hbar^2 / (2 m*(x)) on physical coordinates,
    enforces psi(x0) = psi(xf) = 0, and returns sorted eigenvalues (eV) and
    L2-normalized eigenfunctions (int |psi|^2 dx = 1).
    """
    mesh = meshArray["mesh"]
    hb2m_cell = meshArray["hb2m_cell"]
    cutoff = (
        None
        if n_eigs is not None
        else float(fermiEnergy) + 20.0 * K_B_EV * float(temperature)
    )
    return solve_schrodinger_1d(
        mesh=mesh,
        hb2m=hb2m_cell,
        potential=potential,
        n_eigs=n_eigs,
        energy_cutoff=cutoff,
        min_eigs=min_eigs,
    )
