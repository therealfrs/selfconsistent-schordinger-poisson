"""1D symmetric GaAs/AlGaAs quantum-well mesh and material setup for verification.

Defines a 3-layer symmetric quantum well on [0, 580] Angstroms:
    Al_0.3 Ga_0.7 As (250 A) | GaAs well (80 A) | Al_0.3 Ga_0.7 As (250 A)

Note: The legacy draft used AlGaAs effective mass 0.092*m0 in one place and
0.0879*m0 in schrodinger.py; here we use 0.0879*m0 (consistent with
code/selfcons1D and code/selfcons2D, where 0.063 + 0.083*0.3 = 0.0879).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_CODE_DIR = Path(__file__).resolve().parent.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from fem_backend import CM3_TO_ANGSTROM3, HB2_OVER_2M0, Mesh1D

# Layer thicknesses in Angstroms
dbar = 250.0  # AlGaAs barrier thickness (A)
dwell = 80.0  # GaAs quantum-well width (A)
dtot = 2.0 * dbar + dwell  # Total structure width = 580.0 A

x0 = 0.0
xf = dtot

LAYER_BOUNDS = [
    (0.0, dbar),
    (dbar, dbar + dwell),
    (dbar + dwell, dtot),
]

# Material constants per layer: [AlGaAs barrier, GaAs well, AlGaAs barrier]
M_EFF_VALUES = [0.0879, 0.063, 0.0879]  # m* / m_e
EPS_VALUES = [12.9 - 2.84 * 0.3, 12.9, 12.9 - 2.84 * 0.3]  # [12.048, 12.9, 12.048]
BAND_OFFSET_VALUE = 0.23  # conduction band offset Delta E_c (eV)
BAND_OFFSET_VALUES = [BAND_OFFSET_VALUE, 0.0, BAND_OFFSET_VALUE]


def band_offset_at_x(x: np.ndarray) -> np.ndarray:
    """Return conduction band offset Delta E_c (eV) at coordinates x (A)."""
    x_arr = np.asarray(x, dtype=float)
    in_well = (x_arr >= dbar) & (x_arr <= dbar + dwell)
    return np.where(in_well, 0.0, BAND_OFFSET_VALUE)


def meshFunc(
    nx: int = 290,
    degree: int = 2,
    nd_barrier: float = 1.0e18 * CM3_TO_ANGSTROM3,
) -> dict:
    """Create 1D symmetric quantum-well mesh, subdomain tags, and material arrays.

    With nx=290 on [0, 580] A, cell width is 2.0 A so the well interfaces
    at x=250 A and x=330 A align exactly with mesh vertices.
    """
    mesh = Mesh1D(nx=nx, x0=x0, xf=xf, degree=degree)
    mesh.mark_subdomains(LAYER_BOUNDS)

    m_eff_cell = mesh.cell_values_from_subdomains(M_EFF_VALUES)
    hb2m_cell = HB2_OVER_2M0 / m_eff_cell
    eps_cell = mesh.cell_values_from_subdomains(EPS_VALUES)
    nd_values = [float(nd_barrier), 0.0, float(nd_barrier)]
    nd_cell = mesh.cell_values_from_subdomains(nd_values)
    band_offset_cell = mesh.cell_values_from_subdomains(BAND_OFFSET_VALUES)
    band_offset_dof = band_offset_at_x(mesh.dof_coords)

    return {
        "mesh": mesh,
        "layer_bounds": LAYER_BOUNDS,
        "subdomains": mesh.subdomains,
        "m_eff_cell": m_eff_cell,
        "hb2m_cell": hb2m_cell,
        "eps_cell": eps_cell,
        "nd_cell": nd_cell,
        "band_offset_cell": band_offset_cell,
        "band_offset": band_offset_dof,
        "dbar": dbar,
        "dwell": dwell,
        "dtot": dtot,
        "bcs_endpoints": (x0, xf),
    }
