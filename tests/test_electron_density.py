"""Tests for 1D and 2D Fermi-Dirac electron occupation and density modules."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import mpmath
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CODE_DIR = _REPO_ROOT / "code"
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from fem_backend import (
    HB2_OVER_2M0,
    K_B_EV,
    Mesh1D,
    Mesh2D,
    solve_schrodinger_1d,
    solve_schrodinger_2d,
)


def _load_module(name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(name, file_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


ed1d = _load_module("ed1d", _CODE_DIR / "selfcons1D" / "electronDensity.py")
ed2d = _load_module("ed2d", _CODE_DIR / "selfcons2D" / "electronDensity.py")


class TestElectronDensity(unittest.TestCase):
    def test_1d_sheet_occupation_matches_mpmath_and_scales_with_mass(self) -> None:
        m_eff = 0.063
        dos_2d = m_eff / (2.0 * mpmath.pi * HB2_OVER_2M0)
        ek_list = np.array([0.02, 0.10, 0.25, 0.80])
        fermi = 0.10

        with mpmath.workdps(50):
            for T in (4.0, 300.0):
                kT = K_B_EV * T
                nk = ed1d.electronOccupationState(
                    ek_list, fermi, temperature=T, m_eff_ratio=m_eff
                )
                self.assertTrue(np.all(nk >= 0.0))
                for ek, val in zip(ek_list, nk):
                    pts = sorted(set([float(ek), max(float(ek), fermi), max(float(ek), fermi) + 40.0 * kT]))
                    ref = float(
                        mpmath.quad(
                            lambda e: dos_2d / (1.0 + mpmath.exp((e - fermi) / kT)),
                            pts + [mpmath.inf],
                        )
                    )
                    self.assertLess(abs(val - ref) / max(ref, 1.0e-30), 1.0e-9)

        # Negative fermi energy (E_F < E_k) must remain strictly non-negative
        nk_neg = ed1d.electronOccupationState(
            np.array([0.05, 0.20]), -0.5, temperature=300.0, m_eff_ratio=m_eff
        )
        self.assertTrue(np.all(nk_neg >= 0.0))

        # Linear scaling with effective mass ratio
        nk_heavy = ed1d.electronOccupationState(
            ek_list, fermi, temperature=300.0, m_eff_ratio=2.0 * m_eff
        )
        nk_base = ed1d.electronOccupationState(
            ek_list, fermi, temperature=300.0, m_eff_ratio=m_eff
        )
        self.assertTrue(np.allclose(nk_heavy, 2.0 * nk_base, rtol=1.0e-12))

    def test_2d_wire_occupation_matches_mpmath_and_zero_temp_limit(self) -> None:
        m_eff = 0.063
        hb2m_eff = HB2_OVER_2M0 / m_eff
        ek_list = np.array([0.02, 0.10, 0.25])
        fermi = 0.10

        for T in (4.0, 300.0):
            kT = K_B_EV * T
            pref = float((1.0 / mpmath.pi) * mpmath.sqrt(kT / hb2m_eff))
            nk = ed2d.electronOccupationState(
                ek_list, fermi, temperature=T, m_eff_ratio=m_eff
            )
            self.assertTrue(np.all(nk >= 0.0))
            for ek, val in zip(ek_list, nk):
                eta = (fermi - ek) / kT
                u_pts = [0.0, float(mpmath.sqrt(eta))] if eta > 0.0 else [0.0]
                ref = pref * float(
                    mpmath.quad(
                        lambda u: 2.0 / (1.0 + mpmath.exp(u * u - eta)),
                        u_pts + [mpmath.inf],
                    )
                )
                self.assertLess(abs(val - ref) / max(ref, 1.0e-30), 1.0e-8)

        # Low-temperature degenerate limit: n_{k,1D} -> (2/pi) * sqrt((E_F - E_k) / hb2m_eff)
        ek_sub = 0.02
        fermi_deg = 0.12
        nk_low_t = ed2d.electronOccupationState(
            np.array([ek_sub]), fermi_deg, temperature=0.5, m_eff_ratio=m_eff
        )[0]
        t0_limit = (2.0 / np.pi) * np.sqrt((fermi_deg - ek_sub) / hb2m_eff)
        self.assertLess(abs(nk_low_t - t0_limit) / t0_limit, 1.0e-4)

    def test_large_ly_2d_periodic_sum_converges_to_1d_sheet_density(self) -> None:
        # An infinite well in x (Lx=100 A) with periodic y (large Ly=400 A) should
        # reproduce the 1D 2DEG total sheet electron density when summed over y modes.
        Lx, Ly = 100.0, 400.0
        m_eff = 0.063
        hb2m = HB2_OVER_2M0 / m_eff
        fermi = 0.15
        T = 300.0

        m1 = Mesh1D(nx=80, x0=0.0, xf=Lx, degree=2)
        ev1, _ = solve_schrodinger_1d(m1, hb2m=hb2m, potential=0.0, energy_cutoff=fermi + 20.0 * K_B_EV * T, min_eigs=6)
        sheet_1d = float(np.sum(ed1d.electronOccupationState(ev1, fermi, temperature=T, m_eff_ratio=m_eff)))

        m2 = Mesh2D(nx=24, ny=32, x0=0.0, xf=Lx, y0=0.0, yf=Ly, periodic_y=True)
        ev2, _ = solve_schrodinger_2d(
            m2, hb2m=hb2m, potential=0.0, energy_cutoff=fermi + 20.0 * K_B_EV * T, min_eigs=40
        )
        nk_1d = ed2d.electronOccupationState(ev2, fermi, temperature=T, m_eff_ratio=m_eff)
        sheet_2d = float(np.sum(nk_1d) / Ly)

        self.assertLess(abs(sheet_2d - sheet_1d) / sheet_1d, 0.05)


if __name__ == "__main__":
    unittest.main()
