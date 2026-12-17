"""Benchmark suite for 1D, 2D, and 3D Schrödinger-Poisson solvers."""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import spsolve

_HERE = Path(__file__).resolve().parent
_DIR_1D = _HERE / "selfcons1D"
_DIR_2D = _HERE / "selfcons2D"
_DIR_3D = _HERE / "selfcons3D"

if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from fem_backend import (
    Q_OVER_EPS0,
    solve_poisson_3d,
    solve_schrodinger_3d,
)
from fem_3d import Mesh3D


def _load_from_dir(directory: Path, filename: str, alias: str):
    for mod_name in (
        "meshCreator",
        "schrodinger",
        "electronDensity",
        "poisson",
    ):
        sys.modules.pop(mod_name, None)
    sys.path.insert(0, str(directory))
    try:
        spec = importlib.util.spec_from_file_location(alias, directory / filename)
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        return mod
    finally:
        if str(directory) in sys.path:
            sys.path.remove(str(directory))


def _fem_poisson_residual_scf(res: dict, ma: dict, free: np.ndarray) -> float:
    mesh = res["mesh"]
    asm = mesh.make_interior_assembler(free)
    A_free = asm.to_csr(asm.assemble_stiffness_data(ma["eps_cell"]))
    M_full = mesh.unit_mass_matrix()
    nd_dof = spsolve(M_full.tocsc(), mesh.assemble_load(ma["nd_cell"]))
    b = Q_OVER_EPS0 * mesh.assemble_load(nd_dof - res["n"])
    return float(np.max(np.abs(A_free @ res["phi"][free] - b[free])))


def _fem_poisson_residual_standalone(mesh, eps_cell, rhs, phi: np.ndarray, free: np.ndarray, prefactor: float = 1.0) -> float:
    asm = mesh.make_interior_assembler(free)
    A_free = asm.to_csr(asm.assemble_stiffness_data(eps_cell))
    b = prefactor * mesh.assemble_load(rhs)
    return float(np.max(np.abs(A_free @ phi[free] - b[free])))


def _measure(fn, separate_mem_pass: bool = True):
    if not separate_mem_pass:
        tracemalloc.start()
        t0 = time.perf_counter()
        result = fn()
        elapsed = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return result, elapsed, peak_bytes / (1024.0 * 1024.0)

    t0 = time.perf_counter()
    result = fn()
    elapsed = time.perf_counter() - t0

    tracemalloc.start()
    _ = fn()
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, elapsed, peak_bytes / (1024.0 * 1024.0)


def _print_row(r: dict) -> None:
    print(
        f"{r['name']:<24} {r['dofs']:>8d} {r['time_s']:>9.4f} {r['iters']:>5d} "
        f"{r['peak_mb']:>9.2f} {r['residual']:>11.3e} {str(r['converged']):>5}",
        flush=True,
    )


def bench_1d(emit=None) -> list[dict]:
    main1d = _load_from_dir(_DIR_1D, "main.py", "bench_main1d")
    mc1d = _load_from_dir(_DIR_1D, "meshCreator.py", "bench_mc1d")
    rows = []
    for nx in (180, 2000, 10000):
        res, elapsed, peak_mb = _measure(
            lambda nx=nx: main1d.run_simulation(nx=nx, degree=2, verbose=False)
        )
        ma = mc1d.meshFunc(nx=nx, degree=2)
        resid = _fem_poisson_residual_scf(res, ma, res["mesh"].interior_dofs)
        row = {
            "name": f"1D SCF nx={nx} P2",
            "dofs": res["mesh"].n_dof,
            "time_s": elapsed,
            "iters": res["iterations"],
            "peak_mb": peak_mb,
            "residual": resid,
            "converged": res["converged"],
        }
        rows.append(row)
        if emit is not None:
            emit(row)
    return rows


def bench_2d(emit=None) -> list[dict]:
    main2d = _load_from_dir(_DIR_2D, "main.py", "bench_main2d")
    mc2d = _load_from_dir(_DIR_2D, "meshCreator.py", "bench_mc2d")
    rows = []
    for nx, ny in [(60, 10), (180, 40), (360, 100)]:
        res, elapsed, peak_mb = _measure(
            lambda nx=nx, ny=ny: main2d.run_simulation(nx=nx, ny=ny, verbose=False),
            separate_mem_pass=(nx * ny < 20_000),
        )
        ma = mc2d.meshFunc(nx=nx, ny=ny, yf=res["mesh"].yf, periodic_y=True)
        resid = _fem_poisson_residual_scf(res, ma, res["mesh"].x_interior_dofs)
        row = {
            "name": f"2D SCF {nx}x{ny}",
            "dofs": res["mesh"].n_dof,
            "time_s": elapsed,
            "iters": res["iterations"],
            "peak_mb": peak_mb,
            "residual": resid,
            "converged": res["converged"],
        }
        rows.append(row)
        if emit is not None:
            emit(row)
    return rows


def bench_3d(emit=None) -> list[dict]:
    main3d = _load_from_dir(_DIR_3D, "main.py", "bench_main3d")
    mc3d = _load_from_dir(_DIR_3D, "meshCreator.py", "bench_mc3d")
    rows = []

    # Standalone 3D Poisson + Schrödinger at 16^3, 24^3, 32^3
    for n in (16, 24, 32):
        def _run_ps(n=n):
            mesh = Mesh3D(
                nx=n, ny=n, nz=n,
                x0=0.0, xf=1.0, y0=0.0, yf=1.0, z0=0.0, zf=1.0,
                periodic_y=False, periodic_z=False,
            )
            x, y, z = mesh.dof_coords[:, 0], mesh.dof_coords[:, 1], mesh.dof_coords[:, 2]
            rhs = 2.0 * (
                y * (1.0 - y) * z * (1.0 - z)
                + x * (1.0 - x) * z * (1.0 - z)
                + x * (1.0 - x) * y * (1.0 - y)
            )
            phi = solve_poisson_3d(mesh, eps_rel=1.0, rhs=rhs, prefactor=1.0, dirichlet_all_boundaries=True)
            evals, _ = solve_schrodinger_3d(mesh, hb2m=1.0, potential=0.0, n_eigs=4, boundary_mode="all")
            return mesh, rhs, phi, evals

        (mesh, rhs, phi, _evals), elapsed, peak_mb = _measure(_run_ps)
        resid = _fem_poisson_residual_standalone(mesh, 1.0, rhs, phi, mesh.all_interior_dofs, prefactor=1.0)
        row = {
            "name": f"3D P+S {n}x{n}x{n}",
            "dofs": mesh.n_dof,
            "time_s": elapsed,
            "iters": 1,
            "peak_mb": peak_mb,
            "residual": resid,
            "converged": True,
        }
        rows.append(row)
        if emit is not None:
            emit(row)

    # Full 3D SCF: 16x8x8 slab and 16x16x16 dot
    for geom, nx, ny, nz, yf, zf in [
        ("slab", 16, 8, 8, 200.0, 200.0),
        ("dot", 16, 16, 16, 400.0, 400.0),
    ]:
        res, elapsed, peak_mb = _measure(
            lambda geom=geom, nx=nx, ny=ny, nz=nz, yf=yf, zf=zf: main3d.run_simulation(
                nx=nx, ny=ny, nz=nz, yf=yf, zf=zf, geometry=geom, verbose=False
            )
        )
        ma = mc3d.meshFunc(nx=nx, ny=ny, nz=nz, yf=yf, zf=zf, geometry=geom)
        free = res["mesh"].x_interior_dofs if geom == "slab" else res["mesh"].all_interior_dofs
        resid = _fem_poisson_residual_scf(res, ma, free)
        row = {
            "name": f"3D SCF {geom} {nx}x{ny}x{nz}",
            "dofs": res["mesh"].n_dof,
            "time_s": elapsed,
            "iters": res["iterations"],
            "peak_mb": peak_mb,
            "residual": resid,
            "converged": res["converged"],
        }
        rows.append(row)
        if emit is not None:
            emit(row)

    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark 1D/2D/3D Schrödinger-Poisson solvers.")
    parser.add_argument("--suite", choices=("all", "1d", "2d", "3d"), default="all")
    args = parser.parse_args(argv)

    header = f"{'Benchmark':<24} {'DOFs':>8} {'Time(s)':>9} {'Iter':>5} {'Peak(MB)':>9} {'FEM Resid':>11} {'Conv':>5}"
    print(header, flush=True)
    print("-" * len(header), flush=True)

    if args.suite in ("all", "1d"):
        bench_1d(emit=_print_row)
    if args.suite in ("all", "2d"):
        bench_2d(emit=_print_row)
    if args.suite in ("all", "3d"):
        bench_3d(emit=_print_row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
