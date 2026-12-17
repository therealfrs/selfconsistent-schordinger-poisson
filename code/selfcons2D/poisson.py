"""2D variable-permittivity Poisson equation solver using pure NumPy/SciPy FEM."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import spsolve

_CODE_DIR = Path(__file__).resolve().parent.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from fem_backend import Q_OVER_EPS0, solve_poisson_2d


def poissonEq(
    electronDensity: np.ndarray,
    meshArray: dict,
    phi_left: float = 0.0,
    phi_right: float = 0.0,
) -> np.ndarray:
    """Solve -div(eps_rel grad(phi)) = (q / eps0) * (N_D - n) on the 2D mesh.

    Dirichlet BCs are enforced on the exterior x = x0 and x = xf boundaries
    (with periodicity in y encoded in the Mesh2D DOF map).
    """
    mesh = meshArray["mesh"]
    eps_cell = meshArray["eps_cell"]
    nd_cell = meshArray["nd_cell"]

    n_dof = np.asarray(electronDensity, dtype=float)
    nd_dof = spsolve(mesh.assemble_mass().tocsc(), mesh.assemble_load(nd_cell))
    rhs = nd_dof - n_dof

    return solve_poisson_2d(
        mesh=mesh,
        eps_rel=eps_cell,
        rhs=rhs,
        phi_left=phi_left,
        phi_right=phi_right,
        prefactor=Q_OVER_EPS0,
    )
