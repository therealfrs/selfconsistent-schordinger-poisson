"""2D confinement (1D quantum wire along z) Fermi-Dirac subband occupation and density."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import expit

_CODE_DIR = Path(__file__).resolve().parent.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from fem_backend import HB2_OVER_2M0, K_B_EV

T = 4.0  # Default temperature (K)
M_EFF_RATIO = 0.063  # GaAs electron effective mass ratio m* / m_e

# Precompute Gauss-Legendre nodes and weights mapped to [0, 1]
_GL64_XI, _GL64_W = leggauss(64)
_GL64_T = 0.5 * (_GL64_XI + 1.0)
_GL64_WT = 0.5 * _GL64_W
_GL64_U_NEG = np.sqrt(40.0) * _GL64_T
_GL64_W_NEG = np.sqrt(40.0) * _GL64_WT

_GL48_XI, _GL48_W = leggauss(48)
_GL48_T = 0.5 * (_GL48_XI + 1.0)
_GL48_WT = 0.5 * _GL48_W


def _fermi_dirac_minus_half(eta: np.ndarray | float) -> np.ndarray | float:
    """Evaluate int_0^inf (2 / (1 + exp(u^2 - eta))) du accurately (vectorized)."""
    eta_arr = np.asarray(eta, dtype=float)
    scalar_input = eta_arr.ndim == 0
    eta_1d = np.atleast_1d(eta_arr).ravel()
    out = np.zeros_like(eta_1d, dtype=float)

    mask_asymp = (eta_1d < -35.0) & (eta_1d >= -740.0)
    if np.any(mask_asymp):
        e = eta_1d[mask_asymp]
        out[mask_asymp] = np.sqrt(np.pi) * (np.exp(e) - np.exp(2.0 * e) / np.sqrt(2.0))

    mask_mid = (eta_1d >= -35.0) & (eta_1d <= 0.0)
    if np.any(mask_mid):
        e = eta_1d[mask_mid][:, None]
        u = _GL64_U_NEG[None, :]
        out[mask_mid] = (2.0 * expit(e - u * u)) @ _GL64_W_NEG

    mask_pos = eta_1d > 0.0
    if np.any(mask_pos):
        e = eta_1d[mask_pos]
        u_low = np.sqrt(np.maximum(0.0, e - 40.0))
        u0 = np.sqrt(e)
        u_high = np.sqrt(e + 40.0)

        len1 = u0 - u_low
        u1 = u_low[:, None] + len1[:, None] * _GL48_T[None, :]
        i1 = len1 * ((2.0 * expit(e[:, None] - u1 * u1)) @ _GL48_WT)

        len2 = u_high - u0
        u2 = u0[:, None] + len2[:, None] * _GL48_T[None, :]
        i2 = len2 * ((2.0 * expit(e[:, None] - u2 * u2)) @ _GL48_WT)

        out[mask_pos] = 2.0 * u_low + i1 + i2

    out = out.reshape(eta_arr.shape)
    return float(out) if scalar_input else out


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
    eta = (float(fermiEnergy) - ek_arr) / kT
    return prefactor * np.asarray(_fermi_dirac_minus_half(eta), dtype=float)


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
    return occ @ (psi ** 2)
