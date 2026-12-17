"""Self-consistent 1D Schrödinger-Poisson solver for GaAs/AlGaAs heterostructures."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_CODE_DIR = _HERE.parent
for _p in (str(_HERE), str(_CODE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fem_backend import ANGSTROM3_TO_CM3, AndersonMixer, linf_error, rel_l2_error

if __package__:
    from .electronDensity import electronDensityFunction, electronOccupationState
    from .meshCreator import meshFunc
    from .poisson import poissonEq
    from .schrodinger import schrodingerEq
else:
    from electronDensity import electronDensityFunction, electronOccupationState
    from meshCreator import meshFunc
    from poisson import poissonEq
    from schrodinger import schrodingerEq


def _resolve_solver_methods(solver: str) -> tuple[str, str]:
    key = solver.lower()
    if key == "auto":
        return "auto", "auto"
    if key == "banded":
        return "banded", "banded"
    if key == "direct":
        return "direct", "shift_invert"
    if key == "mg_pcg":
        return "mg_pcg", "auto"
    if key == "shift_invert":
        return "auto", "shift_invert"
    if key == "lobpcg":
        return "auto", "lobpcg"
    if key == "dense":
        return "auto", "dense"
    raise ValueError(f"Unsupported solver {solver!r}")


def run_simulation(
    fermi_energy: float = 0.1,
    temperature: float = 4.0,
    max_iter: int = 100,
    tol: float = 1.0e-5,
    alpha: float = 0.1,
    nx: int = 180,
    degree: int = 2,
    verbose: bool = True,
    solver: str = "auto",
) -> dict:
    """Run the 1D self-consistent Schrödinger-Poisson loop and return results."""
    start = time.perf_counter()

    poisson_method, schrodinger_method = _resolve_solver_methods(solver)
    mesh_array = meshFunc(nx=nx, degree=degree)
    mesh = mesh_array["mesh"]
    band_offset = mesh_array["band_offset"]

    potential = band_offset.copy()
    n = np.zeros(mesh.n_dof, dtype=float)
    mixer = AndersonMixer(alpha=alpha, m_max=5)

    converged = False
    v_error = float("inf")
    n_error = float("inf")
    eigenvalues = np.array([], dtype=float)
    eigenvectors = np.empty((0, mesh.n_dof), dtype=float)
    new_n = n.copy()
    phi = np.zeros(mesh.n_dof, dtype=float)
    new_potential = potential.copy()

    iterations = 0
    for k in range(max_iter):
        iterations = k + 1
        eigenvalues, eigenvectors = schrodingerEq(
            potential,
            mesh_array,
            fermi_energy,
            temperature=temperature,
            method=schrodinger_method,
        )
        nk = electronOccupationState(
            eigenvalues, fermi_energy, temperature=temperature
        )
        new_n = electronDensityFunction(eigenvectors, nk)
        phi = poissonEq(new_n, mesh_array, method=poisson_method)

        # V(x) = -phi(x) + Delta E_c(x) in eV (since q = 1 e in eV/V units)
        new_potential = -phi + band_offset

        v_error = linf_error(new_potential, potential)
        n_error = rel_l2_error(new_n, n)

        if verbose:
            print(
                f"iter {iterations:3d}: v_err={v_error:.3e} eV, "
                f"n_err={n_error:.3e}, E0={eigenvalues[0]:.6f} eV, "
                f"n_max={np.max(new_n) * ANGSTROM3_TO_CM3:.3e} cm^-3"
            )

        if v_error < tol and n_error < tol:
            converged = True
            potential = new_potential
            n = new_n
            break

        potential = mixer.mix(potential, new_potential)
        n = new_n

    elapsed = time.perf_counter() - start
    n_cm3 = n * ANGSTROM3_TO_CM3

    return {
        "converged": converged,
        "iterations": iterations,
        "fermi_energy": float(fermi_energy),
        "temperature": float(temperature),
        "v_error": float(v_error),
        "n_error": float(n_error),
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "n": n,
        "n_cm3": n_cm3,
        "phi": phi,
        "potential": potential,
        "mesh": mesh,
        "elapsed_seconds": float(elapsed),
    }


def _export_density(out_path: str | Path, mesh, n_cm3: np.ndarray) -> None:
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("# x_angstrom  n_cm3\n")
        for x_val, n_val in zip(mesh.dof_coords, n_cm3):
            fh.write(f"{x_val:12.6f}  {n_val:.8e}\n")


def _plot_results(
    result: dict, show: bool = False, save_path: str | None = None
) -> None:
    import matplotlib.pyplot as plt

    mesh = result["mesh"]
    x = mesh.dof_coords
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))

    axes[0, 0].plot(x, result["n_cm3"])
    axes[0, 0].set_title("Electron Density n(x)")
    axes[0, 0].set_xlabel("x (A)")
    axes[0, 0].set_ylabel("n (cm^-3)")

    axes[0, 1].plot(x, result["potential"], label="V(x)")
    axes[0, 1].axhline(result["fermi_energy"], color="r", linestyle="--", label="E_F")
    axes[0, 1].set_title("Conduction Band Potential V(x)")
    axes[0, 1].set_xlabel("x (A)")
    axes[0, 1].set_ylabel("Energy (eV)")
    axes[0, 1].legend()

    axes[1, 0].plot(x, result["phi"])
    axes[1, 0].set_title("Electrostatic Potential phi(x)")
    axes[1, 0].set_xlabel("x (A)")
    axes[1, 0].set_ylabel("phi (V)")

    for i in range(min(3, len(result["eigenvectors"]))):
        axes[1, 1].plot(
            x,
            result["eigenvectors"][i],
            label=f"psi_{i} (E={result['eigenvalues'][i]:.4f} eV)",
        )
    axes[1, 1].set_title("Lowest Wavefunctions")
    axes[1, 1].set_xlabel("x (A)")
    axes[1, 1].legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="1D self-consistent Schrödinger-Poisson solver."
    )
    parser.add_argument(
        "fermi_pos",
        nargs="?",
        type=float,
        default=None,
        help="Optional positional Fermi energy in eV (overrides --fermi-energy)",
    )
    parser.add_argument(
        "--fermi-energy", type=float, default=0.1, help="Fermi energy in eV"
    )
    parser.add_argument(
        "--temperature", type=float, default=4.0, help="Temperature in K"
    )
    parser.add_argument(
        "--max-iter", type=int, default=100, help="Maximum self-consistent iterations"
    )
    parser.add_argument(
        "--tol", type=float, default=1.0e-5, help="Convergence tolerance"
    )
    parser.add_argument(
        "--alpha", type=float, default=0.1, help="Mixing damping factor"
    )
    parser.add_argument("--nx", type=int, default=180, help="Number of 1D elements")
    parser.add_argument(
        "--degree", type=int, default=2, choices=(1, 2), help="Lagrange polynomial degree"
    )
    parser.add_argument(
        "--solver",
        type=str,
        default="auto",
        choices=("auto", "banded", "direct", "mg_pcg", "shift_invert", "lobpcg"),
        help="Linear/eigenvalue solver backend",
    )
    parser.add_argument(
        "--out", type=str, default=None, help="Output file path for n(x)"
    )
    parser.add_argument("--plot", action="store_true", help="Display matplotlib plots")
    parser.add_argument(
        "--save-plot", type=str, default=None, help="Save matplotlib summary plot"
    )
    args = parser.parse_args(argv)

    fermi = args.fermi_energy if args.fermi_pos is None else args.fermi_pos
    result = run_simulation(
        fermi_energy=fermi,
        temperature=args.temperature,
        max_iter=args.max_iter,
        tol=args.tol,
        alpha=args.alpha,
        nx=args.nx,
        degree=args.degree,
        solver=args.solver,
    )

    print(
        f"Summary: converged={result['converged']} in {result['iterations']} iters, "
        f"v_error={result['v_error']:.3e}, n_error={result['n_error']:.3e}, "
        f"n_peak={np.max(result['n_cm3']):.3e} cm^-3, "
        f"time={result['elapsed_seconds']:.3f}s"
    )

    if args.out:
        _export_density(args.out, result["mesh"], result["n_cm3"])
    if args.plot or args.save_plot:
        _plot_results(result, show=args.plot, save_path=args.save_plot)

    return 0 if result["converged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
