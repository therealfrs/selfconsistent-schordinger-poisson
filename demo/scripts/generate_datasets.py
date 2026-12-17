"""Generate reference 1D parity data and compact 2D/3D datasets for the web demo.

Runs the actual Galerkin FEM solvers in ``code/selfcons1D``, ``code/selfcons2D``,
``code/selfcons3D``, and ``code/code fragments/verify.py`` and writes:
- ``demo/data/parity_1d.json``: full-precision 1D Python FEM reference results.
- ``demo/data/datasets.json``: 4-sig-fig compact 2D & 3D self-consistent datasets
  plus measured solver benchmarks (< 700 KB).
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / "code"
FRAGMENTS_DIR = CODE_DIR / "code fragments"
DEMO_DATA_DIR = REPO_ROOT / "demo" / "data"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from fem_3d import solve_schrodinger_3d
from fem_backend import ANGSTROM3_TO_CM3
import selfcons1D.electronDensity as ed1d
import selfcons1D.main as main1d
import selfcons1D.meshCreator as mc1d
import selfcons2D.main as main2d
import selfcons3D.electronDensity as ed3d
import selfcons3D.main as main3d
import selfcons3D.meshCreator as mc3d

if str(FRAGMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(FRAGMENTS_DIR))

import verify as verify1d

ANGSTROM2_TO_CM2 = 1.0e16


def round_sig(val: float, sig: int = 4) -> int | float:
    """Round a finite float to ``sig`` significant digits, collapsing zero to ``0``."""
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Non-finite value encountered: {val!r}")
    if fval == 0.0:
        return 0
    rounded = float(f"{fval:.{sig}g}")
    return 0 if rounded == 0.0 else rounded


def to_clean_floats(arr: np.ndarray) -> list[float]:
    """Convert a 1D/flat array to finite Python floats."""
    flat = np.asarray(arr, dtype=float).ravel()
    if not np.all(np.isfinite(flat)):
        raise ValueError("Array contains NaN or Inf values")
    return [float(v) for v in flat]


def to_rounded_floats(arr: np.ndarray, sig: int = 4) -> list[int | float]:
    """Convert an array to finite Python numbers rounded to ``sig`` sig figs."""
    flat = np.asarray(arr, dtype=float).ravel()
    if not np.all(np.isfinite(flat)):
        raise ValueError("Array contains NaN or Inf values")
    return [round_sig(float(v), sig=sig) for v in flat]


def map_2d_dof_to_grid(vec: np.ndarray, mesh) -> list[int | float]:
    """Map a Mesh2D DOF vector onto the full (nx+1, ny+1) grid in C-order."""
    ny_dof = mesh.ny if mesh.periodic_y else mesh.ny + 1
    arr = np.asarray(vec, dtype=float).reshape(mesh.nx + 1, ny_dof)
    if mesh.periodic_y:
        arr = np.concatenate([arr, arr[:, :1]], axis=1)
    expected = (mesh.nx + 1, mesh.ny + 1)
    if arr.shape != expected:
        raise ValueError(f"Expected 2D grid shape {expected}, got {arr.shape}")
    return to_rounded_floats(arr, sig=4)


def map_3d_dof_to_grid(vec: np.ndarray, mesh) -> list[int | float]:
    """Map a Mesh3D DOF vector onto the full (nx+1, ny+1, nz+1) grid in C-order."""
    arr = np.asarray(vec, dtype=float).reshape(
        mesh._nx_dof, mesh._ny_dof, mesh._nz_dof
    )
    if mesh.periodic_y:
        arr = np.concatenate([arr, arr[:, :1, :]], axis=1)
    if mesh.periodic_z:
        arr = np.concatenate([arr, arr[:, :, :1]], axis=2)
    expected = (mesh.nx + 1, mesh.ny + 1, mesh.nz + 1)
    if arr.shape != expected:
        raise ValueError(f"Expected 3D grid shape {expected}, got {arr.shape}")
    return to_rounded_floats(arr, sig=4)


def _format_1d_entry(
    result: dict,
    band_offset: np.ndarray,
    fermi_energy: float,
    temperature: float,
) -> dict:
    nk_a2 = ed1d.electronOccupationState(
        result["eigenvalues"], fermi_energy, temperature=temperature
    )
    sheet_density_cm2 = float(result["mesh"].integrate(result["n"]) * ANGSTROM2_TO_CM2)
    return {
        "x": to_clean_floats(result["mesh"].dof_coords),
        "band_offset": to_clean_floats(band_offset),
        "potential": to_clean_floats(result["potential"]),
        "phi": to_clean_floats(result["phi"]),
        "density_cm3": to_clean_floats(result["n_cm3"]),
        "eigenvalues": to_clean_floats(result["eigenvalues"]),
        "occupations_cm2": to_clean_floats(nk_a2 * ANGSTROM2_TO_CM2),
        "sheet_density_cm2": sheet_density_cm2,
        "peak_density_cm3": float(np.max(result["n_cm3"])),
        "iterations": int(result["iterations"]),
        "converged": bool(result["converged"]),
        "v_err": float(result["v_error"]),
        "n_err": float(result["n_error"]),
    }


def _cluster_degeneracy_labels(
    eigenvalues: np.ndarray,
    geometry: str,
    tol_ev: float = 2.0e-3,
) -> list[str]:
    """Group eigenvalues within ``tol_ev`` and return human-readable degeneracy labels."""
    evals = np.asarray(eigenvalues, dtype=float)
    clusters: list[list[int]] = []
    for idx, val in enumerate(evals):
        if not clusters or (val - evals[clusters[-1][0]]) > tol_ev:
            clusters.append([idx])
        else:
            clusters[-1].append(idx)

    shell_names = ["1s", "1p", "1d", "2s", "1f", "2p", "1g", "2d"]
    labels = [""] * len(evals)
    for c_idx, member_indices in enumerate(clusters):
        if geometry == "dot" and c_idx < len(shell_names):
            base = shell_names[c_idx]
        else:
            base = f"E{c_idx}"
        mult = len(member_indices)
        label = base if mult == 1 else f"{base} (×{mult})"
        for idx in member_indices:
            labels[idx] = label
    return labels


def _make_benchmark_row(name: str, dim: str, result: dict) -> dict:
    return {
        "name": name,
        "dim": dim,
        "dofs": int(result["mesh"].n_dof),
        "iterations": int(result["iterations"]),
        "time_ms": round_sig(float(result["elapsed_seconds"]) * 1000.0, sig=4),
        "e0_ev": round_sig(float(result["eigenvalues"][0]), sig=4),
        "peak_n_cm3": round_sig(float(np.max(result["n_cm3"])), sig=4),
        "v_err": round_sig(float(result["v_error"]), sig=4),
    }


def build_parity_1d() -> tuple[dict, list[dict]]:
    """Run 1D HEMT and verification well simulations for JS<->Python parity."""
    benchmarks: list[dict] = []

    print("[1D] Running HEMT 4 K (degree=1, nx=180)...")
    r_4k_d1 = main1d.run_simulation(
        fermi_energy=0.10, temperature=4.0, nx=180, degree=1, verbose=False
    )
    assert r_4k_d1["converged"], "hemt_4k degree=1 did not converge"
    bo_d1 = mc1d.meshFunc(nx=180, degree=1)["band_offset"]
    benchmarks.append(_make_benchmark_row("1D HEMT (4 K, P1, nx=180)", "1D", r_4k_d1))

    print("[1D] Running HEMT 4 K (degree=2, nx=180)...")
    r_4k_d2 = main1d.run_simulation(
        fermi_energy=0.10, temperature=4.0, nx=180, degree=2, verbose=False
    )
    assert r_4k_d2["converged"], "hemt_4k degree=2 did not converge"
    bo_d2 = mc1d.meshFunc(nx=180, degree=2)["band_offset"]
    benchmarks.append(_make_benchmark_row("1D HEMT (4 K, P2, nx=180)", "1D", r_4k_d2))

    print("[1D] Running HEMT 77 K (degree=1, nx=180)...")
    r_77k_d1 = main1d.run_simulation(
        fermi_energy=0.15, temperature=77.0, nx=180, degree=1, verbose=False
    )
    assert r_77k_d1["converged"], "hemt_77k degree=1 did not converge"
    benchmarks.append(_make_benchmark_row("1D HEMT (77 K, P1, nx=180)", "1D", r_77k_d1))

    print("[1D] Running BenDaniel-Duke verification well (300 K, degree=2, nx=290)...")
    r_verify = verify1d.run_verification(
        fermi_energy=0.10, temperature=300.0, verbose=False
    )
    assert r_verify["converged"], "verify_well did not converge"
    benchmarks.append(
        _make_benchmark_row("1D Symmetric Well (300 K, P2, nx=290)", "1D", r_verify)
    )

    verify_sheet_cm2 = float(
        r_verify["mesh"].integrate(r_verify["n"]) * ANGSTROM2_TO_CM2
    )
    verify_entry = {
        "exact_bendaniel_duke_eigenvalues": to_clean_floats(
            r_verify["analytical"]["exact_eigenvalues"]
        ),
        "flat_band_fem_eigenvalues": to_clean_floats(
            r_verify["analytical"]["fem_eigenvalues"]
        ),
        "x": to_clean_floats(r_verify["mesh"].dof_coords),
        "potential": to_clean_floats(r_verify["potential"]),
        "phi": to_clean_floats(r_verify["phi"]),
        "density_cm3": to_clean_floats(r_verify["n_cm3"]),
        "eigenvalues": to_clean_floats(r_verify["eigenvalues"]),
        "sheet_density_cm2": verify_sheet_cm2,
        "iterations": int(r_verify["iterations"]),
        "converged": bool(r_verify["converged"]),
        "v_err": float(r_verify["v_error"]),
        "n_err": float(r_verify["n_error"]),
    }

    parity = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "hemt_4k": {
            "degree1": _format_1d_entry(r_4k_d1, bo_d1, 0.10, 4.0),
            "degree2": _format_1d_entry(r_4k_d2, bo_d2, 0.10, 4.0),
        },
        "hemt_77k": _format_1d_entry(r_77k_d1, bo_d1, 0.15, 77.0),
        "verify_well": verify_entry,
    }
    return parity, benchmarks


def _run_3d_case(
    case_id: str,
    title: str,
    subtitle: str,
    confinement: str,
    geometry: str,
    nx: int,
    ny: int,
    nz: int,
    yf: float,
    zf: float,
    fermi_energy: float,
    temperature: float,
    tol: float,
    n_modes: int = 6,
) -> tuple[dict, dict]:
    print(f"[3D] Running {case_id} ({nx}x{ny}x{nz}, E_F={fermi_energy} eV)...")
    res = main3d.run_simulation(
        geometry=geometry,
        nx=nx,
        ny=ny,
        nz=nz,
        yf=yf,
        zf=zf,
        fermi_energy=fermi_energy,
        temperature=temperature,
        tol=tol,
        solver="auto",
        verbose=False,
    )
    assert res["converged"], f"3D {case_id} did not converge"
    assert float(np.max(res["n_cm3"])) > 0.0, f"3D {case_id} has zero density"

    evals = res["eigenvalues"]
    evecs = res["eigenvectors"]
    if len(evals) < n_modes:
        ma = mc3d.meshFunc(
            nx=nx, ny=ny, nz=nz, yf=yf, zf=zf, geometry=geometry
        )
        bmode = "all" if geometry == "dot" else ("xy" if geometry == "wire" else "x")
        evals, evecs = solve_schrodinger_3d(
            res["mesh"],
            ma["hb2m_cell"],
            res["potential"],
            n_eigs=n_modes,
            boundary_mode=bmode,
        )
    else:
        evals = evals[:n_modes]
        evecs = evecs[:n_modes]

    assert len(evals) >= n_modes, f"Expected {n_modes} modes for {case_id}, got {len(evals)}"
    if case_id == "dot":
        assert abs(evals[1] - evals[2]) < 2.0e-3, f"Dot p-split |E1-E2| too large: {abs(evals[1] - evals[2])}"
        assert abs(evals[2] - evals[3]) < 2.0e-3, f"Dot p-split |E2-E3| too large: {abs(evals[2] - evals[3])}"

    occs = ed3d.electronOccupationState(evals, fermi_energy, temperature=temperature)
    labels = _cluster_degeneracy_labels(evals, geometry=geometry, tol_ev=2.0e-3)

    mesh = res["mesh"]
    nx_g, ny_g, nz_g = mesh.nx + 1, mesh.ny + 1, mesh.nz + 1

    if geometry == "dot":
        well_bounds = [
            [round_sig(0.25 * mesh.xf), round_sig(0.75 * mesh.xf)],
            [round_sig(0.25 * yf), round_sig(0.75 * yf)],
            [round_sig(0.25 * zf), round_sig(0.75 * zf)],
        ]
    elif geometry == "wire":
        well_bounds = [
            [round_sig(0.25 * mesh.xf), round_sig(0.75 * mesh.xf)],
            [round_sig(0.25 * yf), round_sig(0.75 * yf)],
            [0, round_sig(zf)],
        ]
    else:  # slab
        well_bounds = [
            [400, 900],
            [0, round_sig(yf)],
            [0, round_sig(zf)],
        ]

    entry = {
        "id": case_id,
        "title": title,
        "subtitle": subtitle,
        "confinement": confinement,
        "fermi_energy_ev": round_sig(fermi_energy),
        "temperature_k": round_sig(temperature),
        "iterations": int(res["iterations"]),
        "converged": bool(res["converged"]),
        "v_err": round_sig(float(res["v_error"])),
        "n_err": round_sig(float(res["n_error"])),
        "solve_time_s": round_sig(float(res["elapsed_seconds"])),
        "shape": [nx_g, ny_g, nz_g],
        "x": to_rounded_floats(mesh.xs, sig=4),
        "y": to_rounded_floats(mesh.ys, sig=4),
        "z": to_rounded_floats(mesh.zs, sig=4),
        "well_bounds": well_bounds,
        "eigenvalues_ev": to_rounded_floats(evals, sig=4),
        "occupations": to_rounded_floats(occs, sig=4),
        "degeneracy_labels": labels,
        "density_cm3": map_3d_dof_to_grid(res["n_cm3"], mesh),
        "potential_ev": map_3d_dof_to_grid(res["potential"], mesh),
        "psi2_modes": [map_3d_dof_to_grid(evecs[k] ** 2, mesh) for k in range(n_modes)],
    }
    if geometry == "slab":
        entry["layer_bounds"] = [[0, 150], [150, 350], [350, 400], [400, 900]]

    bench = _make_benchmark_row(
        f"3D {case_id.capitalize()} ({nx}×{ny}×{nz})", "3D", res
    )
    return entry, bench


def build_datasets_2d() -> tuple[dict, list[dict]]:
    """Run 2D periodic heterostructure E_F sweep on nx=45, ny=12."""
    nx, ny, yf, temp, tol = 45, 12, 200.0, 4.0, 1.0e-4
    fermi_sweep = [0.04, 0.10, 0.16, 0.22]
    sweeps = []
    benchmarks = []

    ref_mesh = None
    for ef in fermi_sweep:
        print(f"[2D] Running hetero2d (nx={nx}, ny={ny}, E_F={ef} eV)...")
        res = main2d.run_simulation(
            fermi_energy=ef,
            temperature=temp,
            tol=tol,
            nx=nx,
            ny=ny,
            yf=yf,
            verbose=False,
        )
        assert res["converged"], f"2D sweep at E_F={ef} did not converge"
        mesh = res["mesh"]
        if ref_mesh is None:
            ref_mesh = mesh

        n_modes = min(4, len(res["eigenvalues"]))
        sweeps.append(
            {
                "fermi_energy_ev": round_sig(ef),
                "iterations": int(res["iterations"]),
                "converged": bool(res["converged"]),
                "v_err": round_sig(float(res["v_error"])),
                "n_err": round_sig(float(res["n_error"])),
                "eigenvalues_ev": to_rounded_floats(res["eigenvalues"][:n_modes], sig=4),
                "density_cm3": map_2d_dof_to_grid(res["n_cm3"], mesh),
                "potential_ev": map_2d_dof_to_grid(res["potential"], mesh),
                "psi2_modes": [
                    map_2d_dof_to_grid(res["eigenvectors"][k] ** 2, mesh)
                    for k in range(n_modes)
                ],
            }
        )
        if abs(ef - 0.10) < 1e-9:
            benchmarks.append(
                _make_benchmark_row(
                    f"2D Periodic Heterostructure ({nx}×{ny}, E_F=0.10 eV)",
                    "2D",
                    res,
                )
            )

    assert ref_mesh is not None
    x_coords = np.linspace(ref_mesh.x0, ref_mesh.xf, ref_mesh.nx + 1)
    y_coords = np.linspace(ref_mesh.y0, ref_mesh.yf, ref_mesh.ny + 1)

    dataset_2d = {
        "id": "hetero2d",
        "title": "2D Periodic GaAs/AlGaAs Heterostructure",
        "subtitle": "900 × 200 Å 4-layer stack (Dirichlet x, periodic y), Fermi-level sweep at 4 K",
        "temperature_k": round_sig(temp),
        "shape": [ref_mesh.nx + 1, ref_mesh.ny + 1],
        "x": to_rounded_floats(x_coords, sig=4),
        "y": to_rounded_floats(y_coords, sig=4),
        "layer_bounds": [[0, 150], [150, 350], [350, 400], [400, 900]],
        "sweeps": sweeps,
    }
    return dataset_2d, benchmarks


def verify_no_nan_inf(obj: object, path: str = "root") -> None:
    """Recursively verify that no NaN or Inf floats exist in a JSON structure."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            verify_no_nan_inf(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            verify_no_nan_inf(v, f"{path}[{i}]")


def main() -> int:
    DEMO_DATA_DIR.mkdir(parents=True, exist_ok=True)

    parity, bench_1d = build_parity_1d()
    dataset_2d, bench_2d = build_datasets_2d()

    # Use E_F=0.23 eV for 3D dot so both 1s and triply-degenerate 1p states are
    # populated and |E_2 - E_3| < 2e-3 eV holds cleanly on the 14x14x14 mesh.
    dot_entry, dot_bench = _run_3d_case(
        case_id="dot",
        title="3D Quantum Dot (0D)",
        subtitle="100×100×100 Å GaAs box in n-AlGaAs barriers (Dirichlet all 6 faces)",
        confinement="0D (3D confined)",
        geometry="dot",
        nx=14,
        ny=14,
        nz=14,
        yf=200.0,
        zf=200.0,
        fermi_energy=0.23,
        temperature=4.0,
        tol=1.0e-4,
    )
    wire_entry, wire_bench = _run_3d_case(
        case_id="wire",
        title="3D Quantum Wire (1D)",
        subtitle="100×100 Å GaAs channel in n-AlGaAs barriers (periodic along z)",
        confinement="1D (2D confined, periodic z)",
        geometry="wire",
        nx=14,
        ny=14,
        nz=8,
        yf=200.0,
        zf=200.0,
        fermi_energy=0.15,
        temperature=4.0,
        tol=1.0e-4,
    )
    slab_entry, slab_bench = _run_3d_case(
        case_id="slab",
        title="3D Heterostructure Slab (2DEG)",
        subtitle="900 Å 4-layer GaAs/AlGaAs stack (periodic in y and z)",
        confinement="2DEG (1D confined, periodic y, z)",
        geometry="slab",
        nx=20,
        ny=8,
        nz=8,
        yf=200.0,
        zf=200.0,
        fermi_energy=0.10,
        temperature=4.0,
        tol=1.0e-4,
    )

    datasets = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "meta": {
            "repo": "selfconsistent-schordinger-poisson",
            "units": {
                "length": "Å",
                "energy": "eV",
                "density": "cm^-3",
                "potential": "V",
            },
        },
        "benchmarks": bench_1d + bench_2d + [dot_bench, wire_bench, slab_bench],
        "datasets_3d": [dot_entry, wire_entry, slab_entry],
        "datasets_2d": dataset_2d,
    }

    verify_no_nan_inf(parity, "parity_1d")
    verify_no_nan_inf(datasets, "datasets")

    parity_path = DEMO_DATA_DIR / "parity_1d.json"
    datasets_path = DEMO_DATA_DIR / "datasets.json"

    parity_text = json.dumps(parity, separators=(",", ":"), allow_nan=False)
    datasets_text = json.dumps(datasets, separators=(",", ":"), allow_nan=False)

    parity_path.write_text(parity_text, encoding="utf-8")
    datasets_path.write_text(datasets_text, encoding="utf-8")

    parity_kb = parity_path.stat().st_size / 1024.0
    datasets_kb = datasets_path.stat().st_size / 1024.0
    print(f"Wrote {parity_path} ({parity_kb:.1f} KB)")
    print(f"Wrote {datasets_path} ({datasets_kb:.1f} KB)")
    if datasets_path.stat().st_size >= 700 * 1024:
        raise RuntimeError(
            f"datasets.json exceeds 700 KB limit ({datasets_kb:.1f} KB)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
