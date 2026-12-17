# Feras Aldahlawi
# 2D infinite square well Schrödinger equation solver using pure NumPy/SciPy FEM.

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_CODE_DIR = Path(__file__).resolve().parent / "code"
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from fem_backend import Mesh2D, solve_schrodinger_2d


def solve_infinite_well(
    nx: int = 40, ny: int = 40, n_eigs: int = 6
) -> tuple[np.ndarray, np.ndarray, Mesh2D]:
    """Solve -nabla^2 psi = E psi on [0, 1]^2 with homogeneous Dirichlet BCs."""
    mesh = Mesh2D(nx=nx, ny=ny, x0=0.0, xf=1.0, y0=0.0, yf=1.0, periodic_y=False)
    eigenvalues, eigenvectors = solve_schrodinger_2d(
        mesh,
        hb2m=1.0,
        potential=0.0,
        n_eigs=n_eigs,
        dirichlet_all_boundaries=True,
    )
    return eigenvalues, eigenvectors, mesh


def _analytical_unit_square_eigenvalues(n_eigs: int) -> np.ndarray:
    pairs = []
    limit = max(4, int(np.ceil(np.sqrt(n_eigs))) + 3)
    for nx in range(1, limit + 1):
        for ny in range(1, limit + 1):
            pairs.append((np.pi ** 2) * (nx ** 2 + ny ** 2))
    pairs.sort()
    return np.array(pairs[:n_eigs], dtype=float)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="2D infinite square well Schrödinger FEM solver."
    )
    parser.add_argument("--nx", type=int, default=40, help="Grid cells along x")
    parser.add_argument("--ny", type=int, default=40, help="Grid cells along y")
    parser.add_argument("--n-eigs", type=int, default=6, help="Number of eigenvalues")
    parser.add_argument("--plot", action="store_true", help="Plot eigenfunctions")
    args = parser.parse_args(argv)

    eigenvalues, eigenvectors, mesh = solve_infinite_well(
        nx=args.nx, ny=args.ny, n_eigs=args.n_eigs
    )
    exact = _analytical_unit_square_eigenvalues(len(eigenvalues))
    for i, (num, ref) in enumerate(zip(eigenvalues, exact)):
        rel_err = abs(num - ref) / ref
        print(
            f"eigenvalue[{i}]: {num:.6f}  (exact pi^2*(nx^2+ny^2): {ref:.6f}, rel_err: {rel_err:.3e})"
        )

    if args.plot:
        import matplotlib.pyplot as plt

        cols = min(3, len(eigenvalues))
        rows = int(np.ceil(len(eigenvalues) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows), squeeze=False)
        x = mesh.dof_coords[:, 0].reshape(mesh.nx + 1, mesh.ny + 1)
        y = mesh.dof_coords[:, 1].reshape(mesh.nx + 1, mesh.ny + 1)
        for idx, ax in enumerate(axes.ravel()):
            if idx < len(eigenvalues):
                z = eigenvectors[idx].reshape(mesh.nx + 1, mesh.ny + 1)
                c = ax.contourf(x, y, z, levels=25, cmap="RdBu_r")
                fig.colorbar(c, ax=ax)
                ax.set_title(f"psi_{idx} (E={eigenvalues[idx]:.3f})")
            else:
                ax.axis("off")
        plt.tight_layout()
        plt.show()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
