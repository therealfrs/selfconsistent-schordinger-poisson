"""3D Fermi-Dirac discrete-state occupation and electron density."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.special import expit

_CODE_DIR = Path(__file__).resolve().parent.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from fem_backend import K_B_EV

T = 4.0  # Default temperature (K)
M_EFF_RATIO = 0.063  # GaAs electron effective mass ratio m* / m_e


def electronOccupationState(
    eigenvalues: np.ndarray,
    fermiEnergy: float,
    temperature: float = T,
    m_eff_ratio: float = M_EFF_RATIO,
    geometry: str | None = None,
) -> np.ndarray:
    """Compute spin-degenerate 3D discrete orbital occupation n_k = 2 / (1 + exp((E_k - E_F)/(k_B T))).

    In a 3D FEM simulation where all three spatial dimensions are discretized
    and each eigenmode satisfies int |psi_k|^2 dV = 1 (units 1/A^3 for |psi_k|^2),
    every resolved eigenstate carries spin degeneracy g_s = 2 so that
    n(x, y, z) = sum_k n_k |psi_k(x, y, z)|^2 has units 1/A^3 directly.
    """
    del m_eff_ratio
    if geometry is not None and geometry.lower() not in ("slab", "wire", "dot"):
        raise ValueError(f"Unsupported geometry {geometry!r}")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    ek_arr = np.asarray(eigenvalues, dtype=float)
    kT = K_B_EV * float(temperature)
    eta = (float(fermiEnergy) - ek_arr) / kT
    return 2.0 * expit(eta)


def electronDensityFunction(
    eigenvectors: np.ndarray, nk: np.ndarray
) -> np.ndarray:
    """Compute 3D electron density n(x, y, z) (1/A^3) from L2-normalized psi_k (1/A^(3/2))."""
    psi = np.asarray(eigenvectors, dtype=float)
    occ = np.asarray(nk, dtype=float)
    if len(psi) == 0:
        raise ValueError("eigenvectors cannot be empty")
    if len(psi) != len(occ):
        raise ValueError(
            f"Mismatch between eigenvectors ({len(psi)}) and nk ({len(occ)})"
        )
    return occ @ (psi ** 2)
