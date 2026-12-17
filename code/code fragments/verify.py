"""1D verification suite: analytical BenDaniel-Duke finite well + self-consistent loop."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

_HERE = Path(__file__).resolve().parent
_CODE_DIR = _HERE.parent
for _p in (str(_HERE), str(_CODE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fem_backend import (
    ANGSTROM3_TO_CM3,
    AndersonMixer,
    CM3_TO_ANGSTROM3,
    HB2_OVER_2M0,
    linf_error,
    rel_l2_error,
)

if __package__:
    from .meshCreator2 import (
        BAND_OFFSET_VALUE,
        M_EFF_VALUES,
        dwell,
        meshFunc,
    )
    from .velectronDensity import electronDensityFunction, electronOccupationState
    from .vpoisson import poissonEq
    from .vschrodinger import schrodingerEq
else:
    from meshCreator2 import (
        BAND_OFFSET_VALUE,
        M_EFF_VALUES,
        dwell,
        meshFunc,
    )
    from velectronDensity import electronDensityFunction, electronOccupationState
    from vpoisson import poissonEq
    from vschrodinger import schrodingerEq


def exact_bendaniel_duke_eigenvalues(
    well_width: float = dwell,
    v0: float = BAND_OFFSET_VALUE,
    m_well: float = M_EFF_VALUES[1],
    m_barrier: float = M_EFF_VALUES[0],
) -> np.ndarray:
    """Compute exact bound-state energies (eV) of a symmetric BenDaniel-Duke well.

    Solves the transcendental continuity conditions for psi and (1/m*) dpsi/dx:
      Even parity: (k_w / m_w) * tan(k_w * W / 2) = kappa_b / m_b
      Odd parity: -(k_w / m_w) * cot(k_w * W / 2) = kappa_b / m_b
    for 0 < E < v0.
    """
    def _scan_roots(fn) -> list[float]:
        grid = np.linspace(1.0e-7, v0 - 1.0e-7, 4000)
        vals = np.array([fn(e) for e in grid])
        roots: list[float] = []
        for i in range(len(grid) - 1):
            if np.isfinite(vals[i]) and np.isfinite(vals[i + 1]):
                if vals[i] * vals[i + 1] < 0.0 and abs(vals[i] - vals[i + 1]) < 20.0:
                    roots.append(float(brentq(fn, grid[i], grid[i + 1])))
        return roots

    def even_res(e: float) -> float:
        kw = np.sqrt(m_well * e / HB2_OVER_2M0)
        kb = np.sqrt(m_barrier * (v0 - e) / HB2_OVER_2M0)
        return (kw / m_well) * np.tan(0.5 * kw * well_width) - (kb / m_barrier)

    def odd_res(e: float) -> float:
        kw = np.sqrt(m_well * e / HB2_OVER_2M0)
        kb = np.sqrt(m_barrier * (v0 - e) / HB2_OVER_2M0)
        return -(kw / m_well) / np.tan(0.5 * kw * well_width) - (kb / m_barrier)

    return np.sort(np.array(_scan_roots(even_res) + _scan_roots(odd_res), dtype=float))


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


def verify_bendaniel_duke(mesh_array: dict, method: str = "auto") -> dict:
    """Verify FEM Schrödinger eigenvalues at V_Hartree=0 against exact BenDaniel-Duke roots."""
    exact = exact_bendaniel_duke_eigenvalues(
        well_width=mesh_array["dwell"],
        v0=BAND_OFFSET_VALUE,
        m_well=M_EFF_VALUES[1],
        m_barrier=M_EFF_VALUES[0],
    )
    fem_evals, _ = schrodingerEq(
        mesh_array["band_offset_cell"],
        mesh_array,
        n_eigs=max(len(exact), 4),
        method=method,
    )
    fem_bound = fem_evals[: len(exact)]
    errors = np.abs(fem_bound - exact)
    return {
        "exact_eigenvalues": exact,
        "fem_eigenvalues": fem_bound,
        "abs_errors_ev": errors,
        "max_abs_error_ev": float(np.max(errors)),
    }


def run_verification(
    fermi_energy: float = 0.1,
    temperature: float = 300.0,
    max_iter: int = 100,
    tol: float = 1.0e-5,
    alpha: float = 0.1,
    nx: int = 290,
    degree: int = 2,
    nd_barrier_cm3: float = 1.0e18,
    verbose: bool = True,
    solver: str = "auto",
) -> dict:
    """Run analytical BenDaniel-Duke check and 1D self-consistent verification."""
    start = time.perf_counter()

    poisson_method, schrodinger_method = _resolve_solver_methods(solver)
    mesh_array = meshFunc(
        nx=nx, degree=degree, nd_barrier=nd_barrier_cm3 * CM3_TO_ANGSTROM3
    )
    mesh = mesh_array["mesh"]
    band_offset = mesh_array["band_offset"]

    analytical = verify_bendaniel_duke(mesh_array, method=schrodinger_method)
    if verbose:
        print(
            "BenDaniel-Duke analytical check (V_Hartree=0): "
            f"exact={analytical['exact_eigenvalues']}, "
            f"fem={analytical['fem_eigenvalues']}, "
            f"max_err={analytical['max_abs_error_ev']:.3e} eV"
        )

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
        "analytical": analytical,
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


def _plot_results(
    result: dict, show: bool = False, save_path: str | None = None
) -> None:
    import matplotlib.pyplot as plt

    x = result["mesh"].dof_coords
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
        description="1D symmetric GaAs/AlGaAs verification suite."
    )
    parser.add_argument(
        "--fermi-energy", type=float, default=0.1, help="Fermi energy in eV"
    )
    parser.add_argument(
        "--temperature", type=float, default=300.0, help="Temperature in K"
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
    parser.add_argument("--nx", type=int, default=290, help="Number of 1D elements")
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
    parser.add_argument("--plot", action="store_true", help="Display matplotlib plots")
    parser.add_argument(
        "--save-plot", type=str, default=None, help="Save matplotlib summary plot"
    )
    args = parser.parse_args(argv)

    result = run_verification(
        fermi_energy=args.fermi_energy,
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
        f"analytical_max_err={result['analytical']['max_abs_error_ev']:.3e} eV, "
        f"n_peak={np.max(result['n_cm3']):.3e} cm^-3, "
        f"time={result['elapsed_seconds']:.3f}s"
    )

    if args.plot or args.save_plot:
        _plot_results(result, show=args.plot, save_path=args.save_plot)

    passed = result["converged"] and result["analytical"]["max_abs_error_ev"] < 1.0e-3
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
