"""1D confinement (2D electron gas) Fermi-Dirac subband occupation and density."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_CODE_DIR = Path(__file__).resolve().parent.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from fem_backend import HB2_OVER_2M0, K_B_EV

T = 4.0  # Default temperature (K)
M_EFF_RATIO = 0.063  # GaAs electron effective mass ratio m* / m_e


def electronOccupationState(
    eigenvalues: np.ndarray,
    fermiEnergy: float,
    temperature: float = T,
    m_eff_ratio: float = M_EFF_RATIO,
) -> np.ndarray:
    """Compute 2D sheet occupation n_k (1/A^2) per subband E_k (eV).

    Uses the exact analytical Fermi-Dirac integral over 2D free in-plane states:
        n_k = (m* k_B T / (pi hbar^2)) * ln(1 + exp((E_F - E_k) / (k_B T)))
    where m* / (pi hbar^2) = (m*/m_e) / (2 * pi * (hbar^2 / 2 m_e)).
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    ek_arr = np.asarray(eigenvalues, dtype=float)
    kT = K_B_EV * float(temperature)
    dos_2d = float(m_eff_ratio) / (2.0 * np.pi * HB2_OVER_2M0)  # 1 / (eV * A^2)
    eta = (float(fermiEnergy) - ek_arr) / kT
    return dos_2d * kT * np.logaddexp(0.0, eta)


def electronDensityFunction(
    eigenvectors: np.ndarray, nk: np.ndarray
) -> np.ndarray:
    """Compute 3D electron density n(x) (1/A^3) from L2-normalized psi_k (1/A^(1/2))."""
    psi = np.asarray(eigenvectors, dtype=float)
    occ = np.asarray(nk, dtype=float)
    if len(psi) == 0:
        raise ValueError("eigenvectors cannot be empty")
    if len(psi) != len(occ):
        raise ValueError(
            f"Mismatch between eigenvectors ({len(psi)}) and nk ({len(occ)})"
        )
    return np.sum(occ[:, None] * (psi ** 2), axis=0)
