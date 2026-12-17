"""2D effective-mass Schrödinger equation solver using pure NumPy/SciPy FEM."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_CODE_DIR = Path(__file__).resolve().parent.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from fem_backend import K_B_EV, solve_schrodinger_2d


def schrodingerEq(
    potential: np.ndarray,
    meshArray: dict,
    fermiEnergy: float,
    temperature: float = 4.0,
    n_eigs: int | None = None,
    min_eigs: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve the 2D BenDaniel-Duke Schrödinger equation (Dirichlet in x, periodic in y).

    Returns L2-normalized eigenfunctions (iint |psi|^2 dx dy = 1) and sorted
    eigenvalues (eV) covering all states up to E_F + 20 * k_B * T.
    """
    mesh = meshArray["mesh"]
    hb2m_cell = meshArray["hb2m_cell"]
    cutoff = None if n_eigs is not None else float(fermiEnergy) + 20.0 * K_B_EV * float(temperature)
    return solve_schrodinger_2d(
        mesh=mesh,
        hb2m=hb2m_cell,
        potential=potential,
        n_eigs=n_eigs,
        energy_cutoff=cutoff,
        min_eigs=min_eigs,
        dirichlet_all_boundaries=False,
    )
