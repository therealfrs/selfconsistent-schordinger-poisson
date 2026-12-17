"""2D confinement (1D quantum wire along z) Fermi-Dirac subband occupation and density."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import expit

_CODE_DIR = Path(__file__).resolve().parent.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from fem_backend import HB2_OVER_2M0, K_B_EV

T = 4.0  # Default temperature (K)
M_EFF_RATIO = 0.063  # GaAs electron effective mass ratio m* / m_e


def _fermi_dirac_minus_half(eta: float) -> float:
    """Evaluate int_0^inf (2 / (1 + exp(u^2 - eta))) du accurately."""
    if eta > 0.0:
        u0 = float(np.sqrt(eta))
        v1, _ = quad(lambda u: 2.0 * expit(eta - u * u), 0.0, u0)
        v2, _ = quad(lambda u: 2.0 * expit(eta - u * u), u0, np.inf)
        return float(v1 + v2)
    val, _ = quad(lambda u: 2.0 * expit(eta - u * u), 0.0, np.inf)
    return float(val)


def electronOccupationState(
    eigenvalues: np.ndarray,
    fermiEnergy: float,
    temperature: float = T,
    m_eff_ratio: float = M_EFF_RATIO,
) -> np.ndarray:
    """Compute 1D subband linear density n_{k,1D} (1/A) per subband E_k (eV).

    For 2D confinement in (x, y) and 1 free dimension z with spin degeneracy 2:
        n_{k,1D} = (1 / pi) * sqrt(k_B T / (hbar^2 / 2 m*))
                   * int_0^inf 2 / (1 + exp(u^2 - eta)) du
    where eta = (E_F - E_k) / (k_B T).
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    ek_arr = np.asarray(eigenvalues, dtype=float)
    kT = K_B_EV * float(temperature)
    hb2m_eff = HB2_OVER_2M0 / float(m_eff_ratio)
    prefactor = (1.0 / np.pi) * np.sqrt(kT / hb2m_eff)

    nk = np.empty(len(ek_arr), dtype=float)
    for idx, ek in enumerate(ek_arr):
        eta = (float(fermiEnergy) - float(ek)) / kT
        nk[idx] = prefactor * _fermi_dirac_minus_half(eta)
    return nk


def electronDensityFunction(
    eigenvectors: np.ndarray, nk: np.ndarray
) -> np.ndarray:
    """Compute 3D electron density n(x, y) (1/A^3) from L2-normalized psi_k (1/A)."""
    psi = np.asarray(eigenvectors, dtype=float)
    occ = np.asarray(nk, dtype=float)
    if len(psi) == 0:
        raise ValueError("eigenvectors cannot be empty")
    if len(psi) != len(occ):
        raise ValueError(
            f"Mismatch between eigenvectors ({len(psi)}) and nk ({len(occ)})"
        )
    return np.sum(occ[:, None] * (psi ** 2), axis=0)
