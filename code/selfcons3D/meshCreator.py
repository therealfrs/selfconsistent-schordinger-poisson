"""3D GaAs/AlGaAs heterostructure mesh and material parameters (slab, dot, wire)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_CODE_DIR = Path(__file__).resolve().parent.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from fem_3d import Mesh3D
from fem_backend import CM3_TO_ANGSTROM3, HB2_OVER_2M0

# Layer thicknesses in Angstroms (Tan et al. 1990 ordering for slab)
gaas_thickness1 = 150.0
algaas_thickness1 = 200.0
algaas_thickness2 = 50.0
gaas_thickness2 = 500.0
total_width = gaas_thickness1 + algaas_thickness1 + algaas_thickness2 + gaas_thickness2

x0, y0, z0 = 0.0, 0.0, 0.0
xf_default, yf_default, zf_default = total_width, 200.0, 200.0
dot_box_default = 200.0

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

# Material constants per slab layer: [GaAs1, AlGaAs1 (doped), AlGaAs2 (spacer), GaAs2]
M_EFF_VALUES = [0.063, 0.0879, 0.0879, 0.063]  # m* / m_e
EPS_VALUES = [13.1, 12.248, 12.248, 13.1]  # relative permittivity
ND_VALUES = [1.0e18 * CM3_TO_ANGSTROM3, 1.0e18 * CM3_TO_ANGSTROM3, 0.0, 0.0]  # 1/A^3
BAND_OFFSET_VALUES = [0.0, 0.24, 0.24, 0.0]  # conduction band offset (eV)

# Material constants for dot/wire: [GaAs well/channel, AlGaAs doped barrier]
CONFINED_M_EFF_VALUES = [0.063, 0.0879]
CONFINED_EPS_VALUES = [13.1, 12.248]
CONFINED_ND_VALUES = [0.0, 1.0e18 * CM3_TO_ANGSTROM3]
CONFINED_BAND_OFFSET_VALUES = [0.0, 0.24]


def band_offset_at_x(x: np.ndarray) -> np.ndarray:
    """Return slab conduction band offset Delta E_c (eV) at x-coordinates (A)."""
    x_arr = np.asarray(x, dtype=float)
    left_algaas = gaas_thickness1
    right_algaas = gaas_thickness1 + algaas_thickness1 + algaas_thickness2
    in_algaas = (x_arr >= left_algaas) & (x_arr < right_algaas)
    return np.where(in_algaas, 0.24, 0.0)


def meshFunc(
    nx: int = 16,
    ny: int = 8,
    nz: int = 8,
    yf: float = yf_default,
    zf: float = zf_default,
    geometry: str = "slab",
    periodic_y: bool | None = None,
    periodic_z: bool | None = None,
    xf: float | None = None,
    xs: np.ndarray | None = None,
    ys: np.ndarray | None = None,
    zs: np.ndarray | None = None,
) -> dict:
    """Create 3D heterostructure mesh, subdomain tags, and material arrays.

    Geometries
    ----------
    - ``"slab"``: 4-layer Tan et al. 1990 GaAs/AlGaAs stack along x (900 A),
      periodic in y and z by default.
    - ``"dot"``: 3D GaAs quantum-dot box well embedded inside doped AlGaAs
      barriers, Dirichlet on all 6 faces by default.
    - ``"wire"``: 2D-confined GaAs channel in (x, y) surrounded by doped AlGaAs
      barriers, periodic along z by default.
    """
    geom = geometry.lower()
    if geom not in ("slab", "dot", "wire"):
        raise ValueError(f"Unsupported 3D geometry {geometry!r}; expected 'slab', 'dot', or 'wire'")

    if geom == "slab":
        per_y = True if periodic_y is None else bool(periodic_y)
        per_z = True if periodic_z is None else bool(periodic_z)
        xf_val = xf_default if xf is None else float(xf)
    elif geom == "dot":
        per_y = False if periodic_y is None else bool(periodic_y)
        per_z = False if periodic_z is None else bool(periodic_z)
        xf_val = dot_box_default if xf is None else float(xf)
    else:  # "wire"
        per_y = False if periodic_y is None else bool(periodic_y)
        per_z = True if periodic_z is None else bool(periodic_z)
        xf_val = dot_box_default if xf is None else float(xf)

    mesh = Mesh3D(
        nx=nx,
        ny=ny,
        nz=nz,
        x0=x0,
        xf=xf_val,
        y0=y0,
        yf=yf,
        z0=z0,
        zf=zf,
        periodic_y=per_y,
        periodic_z=per_z,
        xs=xs,
        ys=ys,
        zs=zs,
    )

    if geom == "slab":
        mesh.mark_subdomains(LAYER_BOUNDS)
        m_eff_cell = mesh.cell_values_from_subdomains(M_EFF_VALUES)
        eps_cell = mesh.cell_values_from_subdomains(EPS_VALUES)
        nd_cell = mesh.cell_values_from_subdomains(ND_VALUES)
        band_offset_cell = mesh.cell_values_from_subdomains(BAND_OFFSET_VALUES)
        band_offset_dof = band_offset_at_x(mesh.dof_coords[:, 0])
        bounds_info: object = LAYER_BOUNDS
    elif geom == "dot":
        wx0, wx1 = 0.25 * xf_val, 0.75 * xf_val
        wy0, wy1 = 0.25 * float(yf), 0.75 * float(yf)
        wz0, wz1 = 0.25 * float(zf), 0.75 * float(zf)

        def _dot_region(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
            in_well = (
                (x >= wx0) & (x <= wx1)
                & (y >= wy0) & (y <= wy1)
                & (z >= wz0) & (z <= wz1)
            )
            return np.where(in_well, 0, 1)

        mesh.mark_subdomains_fn(_dot_region)
        m_eff_cell = mesh.cell_values_from_subdomains(CONFINED_M_EFF_VALUES)
        eps_cell = mesh.cell_values_from_subdomains(CONFINED_EPS_VALUES)
        nd_cell = mesh.cell_values_from_subdomains(CONFINED_ND_VALUES)
        band_offset_cell = mesh.cell_values_from_subdomains(CONFINED_BAND_OFFSET_VALUES)
        coords = mesh.dof_coords
        in_well_dof = (
            (coords[:, 0] >= wx0) & (coords[:, 0] <= wx1)
            & (coords[:, 1] >= wy0) & (coords[:, 1] <= wy1)
            & (coords[:, 2] >= wz0) & (coords[:, 2] <= wz1)
        )
        band_offset_dof = np.where(in_well_dof, 0.0, 0.24)
        bounds_info = ((wx0, wx1), (wy0, wy1), (wz0, wz1))
    else:  # "wire"
        wx0, wx1 = 0.25 * xf_val, 0.75 * xf_val
        wy0, wy1 = 0.25 * float(yf), 0.75 * float(yf)

        def _wire_region(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
            del z
            in_well = (x >= wx0) & (x <= wx1) & (y >= wy0) & (y <= wy1)
            return np.where(in_well, 0, 1)

        mesh.mark_subdomains_fn(_wire_region)
        m_eff_cell = mesh.cell_values_from_subdomains(CONFINED_M_EFF_VALUES)
        eps_cell = mesh.cell_values_from_subdomains(CONFINED_EPS_VALUES)
        nd_cell = mesh.cell_values_from_subdomains(CONFINED_ND_VALUES)
        band_offset_cell = mesh.cell_values_from_subdomains(CONFINED_BAND_OFFSET_VALUES)
        coords = mesh.dof_coords
        in_well_dof = (
            (coords[:, 0] >= wx0) & (coords[:, 0] <= wx1)
            & (coords[:, 1] >= wy0) & (coords[:, 1] <= wy1)
        )
        band_offset_dof = np.where(in_well_dof, 0.0, 0.24)
        bounds_info = ((wx0, wx1), (wy0, wy1))

    hb2m_cell = HB2_OVER_2M0 / m_eff_cell

    return {
        "mesh": mesh,
        "geometry": geom,
        "layer_bounds": bounds_info,
        "subdomains": mesh.subdomains,
        "m_eff_cell": m_eff_cell,
        "hb2m_cell": hb2m_cell,
        "eps_cell": eps_cell,
        "nd_cell": nd_cell,
        "band_offset_cell": band_offset_cell,
        "band_offset": band_offset_dof,
    }
