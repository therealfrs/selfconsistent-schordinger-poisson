"""2D GaAs/AlGaAs heterostructure mesh (periodic in y) and material parameters."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_CODE_DIR = Path(__file__).resolve().parent.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from fem_backend import CM3_TO_ANGSTROM3, HB2_OVER_2M0, Mesh2D

# Layer thicknesses in Angstroms (Tan et al. 1990 ordering)
gaas_thickness1 = 150.0
algaas_thickness1 = 200.0
algaas_thickness2 = 50.0
gaas_thickness2 = 500.0
total_width = gaas_thickness1 + algaas_thickness1 + algaas_thickness2 + gaas_thickness2

x0, y0 = 0.0, 0.0
xf, yf_default = total_width, 200.0

LAYER_BOUNDS = [
    (0.0, gaas_thickness1),
    (gaas_thickness1, gaas_thickness1 + algaas_thickness1),
    (
        gaas_thickness1 + algaas_thickness1,
        gaas_thickness1 + algaas_thickness1 + algaas_thickness2,
    ),
    (
        gaas_thickness1 + algaas_thickness1 + algaas_thickness2,
        total_width,
    ),
]

# Material constants per layer: [GaAs1, AlGaAs1 (doped), AlGaAs2 (spacer), GaAs2]
M_EFF_VALUES = [0.063, 0.0879, 0.0879, 0.063]  # m* / m_e
EPS_VALUES = [13.1, 12.248, 12.248, 13.1]  # relative permittivity
ND_VALUES = [1.0e18 * CM3_TO_ANGSTROM3, 1.0e18 * CM3_TO_ANGSTROM3, 0.0, 0.0]  # 1/A^3
BAND_OFFSET_VALUES = [0.0, 0.24, 0.24, 0.0]  # conduction band offset (eV)


def band_offset_at_x(x: np.ndarray) -> np.ndarray:
    """Return conduction band offset Delta E_c (eV) at x-coordinates (A)."""
    x_arr = np.asarray(x, dtype=float)
    left_algaas = gaas_thickness1
    right_algaas = gaas_thickness1 + algaas_thickness1 + algaas_thickness2
    in_algaas = (x_arr >= left_algaas) & (x_arr < right_algaas)
    return np.where(in_algaas, 0.24, 0.0)


def meshFunc(
    nx: int = 60,
    ny: int = 10,
    yf: float = yf_default,
    periodic_y: bool = True,
    xs: np.ndarray | None = None,
    ys: np.ndarray | None = None,
) -> dict:
    """Create 2D heterostructure mesh, subdomain tags, and material arrays."""
    mesh = Mesh2D(
        nx=nx,
        ny=ny,
        x0=x0,
        xf=xf,
        y0=y0,
        yf=yf,
        periodic_y=periodic_y,
        xs=xs,
        ys=ys,
    )
    mesh.mark_subdomains(LAYER_BOUNDS)

    m_eff_cell = mesh.cell_values_from_subdomains(M_EFF_VALUES)
    hb2m_cell = HB2_OVER_2M0 / m_eff_cell
    eps_cell = mesh.cell_values_from_subdomains(EPS_VALUES)
    nd_cell = mesh.cell_values_from_subdomains(ND_VALUES)
    band_offset_cell = mesh.cell_values_from_subdomains(BAND_OFFSET_VALUES)
    band_offset_dof = band_offset_at_x(mesh.dof_coords[:, 0])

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
    }
