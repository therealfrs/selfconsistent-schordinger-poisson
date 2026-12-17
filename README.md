# Self-Consistent 1D & 2D Schrödinger–Poisson Solver (FEM)

> **Thesis title:** *A two-dimensional Self-Consistent Solution to Schrödinger-Poisson Equation Using Finite Element Method*  
> **Author:** Feras Aldahlawi ([`thesis/feras master's thesis.pdf`](thesis/feras%20master's%20thesis.pdf))  
> **Degree & Institution:** Master of Science, Department of Physics, University of Chicago (2014)  
> **Advisor:** Prof. Woowon Kang · **Sponsor:** Saudi Arabian Cultural Mission (SACM)

This repository contains the code, figures, Mathematica notebooks, LaTeX sources, and PDF for Feras Aldahlawi's 2014 M.S. thesis on solving the coupled **Schrödinger–Poisson** equations in 1D and 2D semiconductor heterostructures using the **Finite Element Method (FEM)**.

Originally written in 2014 for Python 2 and legacy FEniCS (`dolfin` ~1.2–1.4), the core 1D/2D solvers, verification suite, and standalone examples have been modernized to **Python 3** with a zero-dependency **pure NumPy/SciPy Galerkin FEM backend** ([`code/fem_backend.py`](code/fem_backend.py)) and a 17-test verification suite ([`tests/`](tests/)).

---

## Table of Contents
1. [Overview & Thesis Context](#1-overview--thesis-context)
2. [The Physical Problem](#2-the-physical-problem)
3. [Mathematical Formulation & Numerical Method](#3-mathematical-formulation--numerical-method)
4. [Quick Start & Usage](#4-quick-start--usage)
5. [Repository Structure](#5-repository-structure)
6. [Verification, Benchmarks & Historical Errata (2014 → Modernized)](#6-verification-benchmarks--historical-errata-2014--modernized)
7. [Prior Work & References](#7-prior-work--references)

---

## 1. Overview & Thesis Context

As semiconductor devices shrink to nanometer feature sizes, classical electrostatics alone cannot predict where electrons reside or how device bands bend. Electrons confined to narrow potential wells at material interfaces form quantized subbands—such as a **two-dimensional electron gas (2DEG)** at a $\text{GaAs}/\text{Al}_{x}\text{Ga}_{1-x}\text{As}$ heterojunction—whose spatial probability densities reshape the electrostatic potential.

While earlier work largely relied on finite-difference methods (FDM) on nonuniform grids (e.g., Tan et al., 1990), the thesis formulates both the **effective-mass Schrödinger equation** and the **electrostatic Poisson equation** in weak variational form so they can be solved using **FEM**, making arbitrary multi-layer or non-rectangular geometries straightforward to model.

- **Full thesis PDF:** [`thesis/feras master's thesis.pdf`](thesis/feras%20master's%20thesis.pdf) (35 pages, including code appendices)
- **LaTeX sources:** [`thesis/thesis.tex~`](thesis/thesis.tex~) and [`thesis/codemanual.tex~`](thesis/codemanual.tex~)

---

## 2. The Physical Problem

### Why Coupled Schrödinger + Poisson?
Consider a layered semiconductor wafer built from two materials with different bandgaps: **gallium arsenide ($\text{GaAs}$)** and **aluminum gallium arsenide ($\text{Al}_{0.3}\text{Ga}_{0.7}\text{As}$)**. Because $\text{AlGaAs}$ has a wider conduction band edge than $\text{GaAs}$, placing them together creates a conduction-band offset $\Delta E_c(x) \approx 0.24\text{ eV}$ (acting as a quantum well in $\text{GaAs}$ or potential barrier in $\text{AlGaAs}$).

When donors (concentration $N_D$) are ionized:
1. **Electrostatics affects quantum states:** Ionized donors and free electrons create an electrostatic potential $\phi(\mathbf{r})$ via Poisson's equation, bending the conduction band $V(\mathbf{r}) = -q\phi(\mathbf{r}) + \Delta E_c(\mathbf{r})$.
2. **Quantum states affect electrostatics:** Electrons occupy the quantized eigenstates $\psi_k(\mathbf{r})$ of $V(\mathbf{r})$ according to Fermi–Dirac statistics, yielding the spatial electron density $n(\mathbf{r})$.

Because $V(\mathbf{r})$ depends on $n(\mathbf{r})$ and $n(\mathbf{r})$ depends on the eigenstates of $V(\mathbf{r})$, the system must be solved **self-consistently** until both $V(\mathbf{r})$ and $n(\mathbf{r})$ stop changing.

### Heterostructure Geometries in the Thesis & Code
Two heterostructures appear across the thesis and codebase:

| Stack | Layers along $x$ (total width) | Doping $N_D$ | Where Used |
| :--- | :--- | :--- | :--- |
| **Symmetric $\text{AlGaAs}/\text{GaAs}/\text{AlGaAs}$ well (Thesis Fig. 3.2)** | $20\text{ nm}$ $\text{AlGaAs}$ / $10\text{ nm}$ $\text{GaAs}$ / $20\text{ nm}$ $\text{AlGaAs}$ ($50\text{ nm}$) | $2\times 10^{18}\text{ cm}^{-3}$ in $\text{GaAs}$ ($2\times 10^{12}\text{ cm}^{-2}$ sheet) | [`thesis/wafer.png`](thesis/wafer.png) |
| **Tan et al. (1990) benchmark stack (Thesis Fig. 3.3)** | $150\text{ \AA}$ $\text{GaAs}$ / $200\text{ \AA}$ $\text{AlGaAs}$ / $50\text{ \AA}$ NID $\text{AlGaAs}$ / $5000\text{ \AA}$ NID $\text{GaAs}$ | $1\times 10^{18}\text{ cm}^{-3}$ in top two layers | [`thesis/substrate.png`](thesis/substrate.png) |
| **Modernized 1D/2D main solvers** | $150\text{ \AA}$ $\text{GaAs}$ / $200\text{ \AA}$ $\text{AlGaAs}$ / $50\text{ \AA}$ $\text{AlGaAs}$ / $500\text{ \AA}$ $\text{GaAs}$ ($900\text{ \AA}$) | $1\times 10^{18}\text{ cm}^{-3}$ ($10^{-6}\text{ \AA}^{-3}$) in first two layers | [`code/selfcons1D/`](code/selfcons1D/), [`code/selfcons2D/`](code/selfcons2D/) |
| **Modernized 1D verification well** | $250\text{ \AA}$ $\text{AlGaAs}$ / $80\text{ \AA}$ $\text{GaAs}$ / $250\text{ \AA}$ $\text{AlGaAs}$ ($580\text{ \AA}$) | $1\times 10^{18}\text{ cm}^{-3}$ in $\text{AlGaAs}$ barriers | [`code/code fragments/verify.py`](code/code%20fragments/verify.py) |

<p align="center">
  <img src="thesis/wafer.png" alt="Thesis Fig. 3.2: Symmetric AlGaAs/GaAs/AlGaAs wafer geometry" width="32%" />
  <img src="thesis/substrate.png" alt="Thesis Fig. 3.3: Tan et al. (1990) modulation-doped heterostructure" width="32%" />
  <img src="thesis/algorithm.png" alt="Thesis Fig. 3.1: Self-consistent Schrödinger-Poisson flowchart" width="26%" />
</p>

*Left: Thesis Fig. 3.2 ([`thesis/wafer.png`](thesis/wafer.png)). Center: Tan et al. (1990) stack ([`thesis/substrate.png`](thesis/substrate.png)). Right: Self-consistent loop ([`thesis/algorithm.png`](thesis/algorithm.png)).*

---

## 3. Mathematical Formulation & Numerical Method

### Governing Equations (Thesis Ch. 3.1, Eqs. 3.1–3.5)
In physical solver units of **eV** (energy), **V** (electrostatic potential), **Å** (length), and **K** (temperature):

1. **BenDaniel–Duke Effective-Mass Schrödinger Equation:**
   $$-\frac{\hbar^2}{2}\nabla \cdot \left(\frac{1}{m^*(\mathbf{r})}\nabla \psi_k(\mathbf{r})\right) + V(\mathbf{r})\psi_k(\mathbf{r}) = E_k \psi_k(\mathbf{r})$$
   with homogeneous Dirichlet boundary conditions $\psi_k = 0$ at the $x$-boundaries (and periodic $\psi_k(x,0) = \psi_k(x, L_y)$ in 2D) and $L^2$-normalization $\int_\Omega |\psi_k|^2\,d\Omega = 1$. Piecewise effective masses for $\text{GaAs}/\text{Al}_{0.3}\text{Ga}_{0.7}\text{As}$ are $m^*_{\text{GaAs}} = 0.063\,m_e$ and $m^*_{\text{AlGaAs}} = 0.0879\,m_e$, with $\hbar^2/(2m_e) \approx 3.809982\text{ eV}\cdot\text{\AA}^2$.

2. **Electrostatic Poisson Equation:**
   $$\nabla \cdot \big(\varepsilon_s(\mathbf{r})\nabla\phi(\mathbf{r})\big) = -\frac{q}{\varepsilon_0}\big[N_D(\mathbf{r}) - n(\mathbf{r})\big]$$
   where $\varepsilon_{\text{GaAs}} = 13.1$, $\varepsilon_{\text{AlGaAs}} = 12.248$ (or $12.048$ in the verification well), $q/\varepsilon_0 \approx 180.9513\text{ V}\cdot\text{\AA}$, Dirichlet BCs $\phi = 0$ at $x=0$ and $x=x_f$, and periodic BCs in $y$ in 2D.

3. **Conduction-Band Potential Energy:**
   $$V(\mathbf{r}) = -q\phi(\mathbf{r}) + \Delta E_c(\mathbf{r})$$
   (in eV, with $q = 1\,e$ when $\phi$ is in Volts: $V = -\phi + \Delta E_c$).

4. **Electron Density & Fermi–Dirac Subband Occupation:**
   $$n(\mathbf{r}) = \sum_{k} n_k |\psi_k(\mathbf{r})|^2$$
   - **1D confinement (2D free electron sheet, Eq. 3.5):** Integrating the constant 2D density of states $\frac{m^*}{\pi \hbar^2}$ over $[E_k, \infty)$ yields the exact closed form:
     $$n_k = \frac{m^*}{\pi \hbar^2}\int_{E_k}^{\infty}\frac{dE}{1 + e^{(E - E_F)/(k_B T)}} = \frac{m^* k_B T}{\pi \hbar^2} \ln\!\left(1 + e^{(E_F - E_k)/(k_B T)}\right)$$
   - **2D confinement (1D free electron wire along $z$):** Integrating the 1D DOS $\propto (E - E_k)^{-1/2}$ yields the $\mathcal{F}_{-1/2}$ Fermi–Dirac integral:
     $$n_{k,\text{1D}} = \frac{1}{\pi}\sqrt{\frac{k_B T}{\hbar^2 / (2 m^*)}} \int_0^\infty \frac{2\,du}{1 + e^{u^2 - (E_F - E_k)/(k_B T)}}$$

### Weak Variational Forms & FEM Discretization (Thesis Ch. 2 & [`code/fem_backend.py`](code/fem_backend.py))
Multiplying by test functions $v \in \hat{V}_d$ and integrating by parts gives:
- **Poisson weak form (Eq. 2.11):**
  $$\int_\Omega \varepsilon_s(\mathbf{r})\nabla\phi\cdot\nabla v\,d\Omega = \frac{q}{\varepsilon_0}\int_\Omega \big[N_D(\mathbf{r}) - n(\mathbf{r})\big]v\,d\Omega$$
- **Schrödinger weak form (Eq. 2.15):**
  $$\int_\Omega \frac{\hbar^2}{2m^*(\mathbf{r})}\nabla\psi_k\cdot\nabla v\,d\Omega + \int_\Omega V(\mathbf{r})\psi_k v\,d\Omega = E_k \int_\Omega \psi_k v\,d\Omega$$

[`code/fem_backend.py`](code/fem_backend.py) implements continuous Galerkin FEM in pure NumPy/SciPy:
- **1D (`Mesh1D`):** P1/P2 Lagrange elements on $[x_0, x_f]$ assembled with 5-point Gauss–Legendre quadrature.
- **2D (`Mesh2D`):** P1 triangular elements on $[x_0, x_f] \times [y_0, y_f]$ with exact DOF identification for periodic $y$-boundaries (or 4-wall Dirichlet BCs).
- **Eigensolver:** Shift-invert `scipy.sparse.linalg.eigsh` around $\min(V) - 1.0$ (with `scipy.linalg.eigh` fallback on small meshes), dynamically expanding the number of computed modes to capture all states below $E_F + 20\,k_B T$, with exact mass-matrix normalization $\psi^T M \psi = 1$.
- **Self-consistent acceleration (`AndersonMixer`):** Anderson DIIS mixing on $V(\mathbf{r})$ (default damping $\alpha = 0.1$, history $m_{\max} = 5$, safe damped-Picard fallback) until $\|V_{\text{new}} - V\|_\infty < \text{tol}$ and $\|n_{\text{new}} - n\|_2 / \|n_{\text{new}}\|_2 < \text{tol}$ ($\text{tol} = 10^{-5}$).

---

## 4. Quick Start & Usage

### Requirements
- **Python 3** (tested on Python 3.13)
- `numpy`, `scipy`, `matplotlib` (optional `mpmath` only for quadrature cross-checks in `tests/test_electron_density.py`)
- **No `dolfin` / FEniCS / PETSc installation is required** to run the modernized solvers or test suite.

### Running the Solvers & Tests
All commands below assume the repository root as the working directory:

```bash
# 1. Run the 1D self-consistent GaAs/AlGaAs solver (defaults: E_F=0.1 eV, T=4.0 K, tol=1e-5, alpha=0.1)
python3 code/selfcons1D/main.py
python3 code/selfcons1D/main.py --fermi-energy 0.15 --temperature 4.0 --out out_1d.txt --save-plot summary_1d.png

# 2. Run the 2D self-consistent GaAs/AlGaAs solver (periodic in y, Dirichlet in x)
python3 code/selfcons2D/main.py
python3 code/selfcons2D/main.py --fermi-energy 0.10 --temperature 4.0 --save-plot summary_2d.png

# 3. Run the 1D symmetric quantum-well verification (BenDaniel-Duke analytical check + self-consistent loop)
python3 "code/code fragments/verify.py"
python3 "code/code fragments/verify.py" --fermi-energy 0.1 --temperature 300.0 --save-plot verify.png

# 4. Run the standalone 2D infinite square well benchmark (unit square, Dirichlet on all 4 walls)
python3 schrodinger.py --nx 40 --ny 40 --n-eigs 6

# 5. Run Fermi-level sweeps (0.00 to 0.25 eV) via bash scripts
./code/selfcons1D/script.sh
./code/selfcons2D/script.sh

# 6. Run the full 17-test verification suite (zero external test runner required; pytest-compatible too)
python3 -m unittest discover -s tests -v
```

Use `--help` on any Python entry point (`main.py`, `verify.py`, `schrodinger.py`) to inspect all CLI flags.

---

## 5. Repository Structure

```text
.
├── README.md                              # Project documentation (this file)
├── .gitignore                             # Ignores __pycache__, *.pyc, out.txt, VTK artifacts, code/**/*~
├── schrodinger.py                         # Standalone 2D unit-square infinite-well FEM solver
├── poisson-shrodinger selfconsistently.nb # Original Mathematica 9.0 prototyping notebook
│
├── code/
│   ├── fem_backend.py                     # Pure NumPy/SciPy 1D (P1/P2) & 2D (P1) FEM + eigsh + AndersonMixer
│   │
│   ├── selfcons1D/                        # Modernized 1D self-consistent Schrödinger-Poisson solver
│   │   ├── main.py                        # CLI & importable run_simulation(...) driver
│   │   ├── meshCreator.py                 # 4-layer [150, 200, 50, 500] Å GaAs/AlGaAs Mesh1D setup
│   │   ├── schrodinger.py                 # 1D Schrödinger FEM solver wrapper
│   │   ├── electronDensity.py             # 2D-sheet subband Fermi-Dirac occupation & density
│   │   ├── poisson.py                     # 1D piecewise-dielectric Poisson FEM solver
│   │   ├── script.sh                      # Bash sweep over physical E_F in [0.00, 0.25] eV
│   │   └── fermi.txt                      # Historical 2014 sweep log (preserved)
│   │
│   ├── selfcons2D/                        # Modernized 2D self-consistent Schrödinger-Poisson solver
│   │   ├── main.py                        # CLI & importable run_simulation(...) driver
│   │   ├── meshCreator.py                 # 2D Mesh2D (periodic in y, Dirichlet in x) setup
│   │   ├── schrodinger.py                 # 2D Schrödinger FEM solver wrapper
│   │   ├── electronDensity.py             # 1D-wire F_{-1/2} Fermi-Dirac subband density
│   │   ├── poisson.py                     # 2D piecewise-dielectric Poisson FEM solver
│   │   ├── script.sh                      # Bash sweep over physical E_F in [0.00, 0.25] eV
│   │   └── fermi.txt                      # Historical 2014 sweep log (preserved)
│   │
│   └── code fragments/                    # 1D verification suite + 2014 prototyping/DOLFIN examples
│       ├── verify.py                      # Modernized 1D symmetric-well verification + BenDaniel-Duke check
│       ├── meshCreator2.py                # 3-layer [250, 80, 250] Å AlGaAs/GaAs/AlGaAs verification mesh
│       ├── vschrodinger.py                # Verification 1D Schrödinger solver wrapper
│       ├── velectronDensity.py            # Verification 2D-sheet Fermi-Dirac electron density
│       ├── vpoisson.py                    # Verification 1D Poisson solver wrapper
│       ├── finite_well.py                 # Legacy DOLFIN 1D finite well example (Greg von Winckel, 2013; Py3 syntax)
│       ├── twodfinite_well.py             # Legacy DOLFIN 2D finite well example (Greg von Winckel, 2013; Py3 syntax)
│       ├── demo_periodic.py               # Legacy DOLFIN periodic Poisson demo (Kristian Oelgaard, 2007; Py3 syntax)
│       ├── subdomains-poisson.py          # Legacy DOLFIN subdomain Poisson demo (Marie Rognes, 2011; Py3 syntax)
│       └── ...                            # Early 2014 prototypes (main.py, poisson.py, schrodinger.py, etc.; Py3 syntax)
│
├── tests/                                 # Automated unittest suite (17 tests)
│   ├── test_fem_backend.py                # Poisson quadratics, flux continuity, 1D/2D wells, periodic modes, M-orthonormality
│   ├── test_electron_density.py           # 1D sheet & 2D wire Fermi-Dirac integrals vs mpmath + large-L_y limit
│   ├── test_verification.py               # BenDaniel-Duke exact finite-well check, verify.py, root schrodinger.py
│   └── test_selfconsistent.py             # 1D/2D convergence, Poisson residuals, 2DEG localization, CLI/syntax checks
│
└── thesis/                                # Thesis documents, LaTeX sources, and figures (preserved verbatim)
    ├── feras master's thesis.pdf          # Final M.S. thesis (35 pp.)
    ├── thesis0.pdf, ut-thesis.pdf         # Earlier thesis drafts (17 pp. and 21 pp.)
    ├── thesis.tex~, codemanual.tex~       # Sole LaTeX sources for thesis & code manual (do not delete)
    ├── ut-thesis.tex~, ut-thesis.cls~     # UofT thesis class template files used by LaTeX sources
    ├── plots.nb, plots.pdf                # Mathematica notebook and export for Ch. 4 sweep plots
    └── *.png, *.pdf                       # Thesis figures (see Section 6)
```

---

## 6. Verification, Benchmarks & Historical Errata (2014 → Modernized)

### Benchmarks & Verification
1. **Tan et al. (1990) Comparison (Thesis Ch. 3.5):**
   - [`thesis/substrate.png`](thesis/substrate.png) (Fig. 3.3) and [`thesis/densityofelectronsinTanetalpaper.png`](thesis/densityofelectronsinTanetalpaper.png) (Fig. 3.4) show the 1D reference structure and conduction-band / electron-density curve from Tan et al. (1990), peaking near $1.3\times 10^{17}\text{ cm}^{-3}$ around $x \approx 450\text{ \AA}$.
   - [`thesis/electrondensitytan.png`](thesis/electrondensitytan.png) (Fig. 3.5) shows the thesis's 2D FEM electron density at $T = 4\text{ K}$ on a $900 \times 900$ mesh (peak $1.90\times 10^{17}\text{ cm}^{-3}$). As the thesis explicitly notes in Section 3.5, running a 2D model against a 1D benchmark yielded a qualitative order-of-magnitude/shape match rather than an exact 1D reproduction.
2. **BenDaniel–Duke Analytical Check & 1D Verification ([`code/code fragments/verify.py`](code/code%20fragments/verify.py)):**
   - Note on **"Zeldovich verification"**: *No "Zeldovich" verification exists anywhere in this repository* (0 matches across [`thesis/feras master's thesis.pdf`](thesis/feras%20master's%20thesis.pdf), [`thesis/thesis0.pdf`](thesis/thesis0.pdf), [`thesis/thesis.tex~`](thesis/thesis.tex~), [`thesis/codemanual.tex~`](thesis/codemanual.tex~), the `.nb` notebooks, Python files, or git history). The actual verification code in the repo is the 1D prototype [`code/code fragments/verify.py`](code/code%20fragments/verify.py) (+ `vpoisson.py`, `vschrodinger.py`, `velectronDensity.py`, `meshCreator2.py`), alongside the Tan et al. comparison in Thesis Ch. 3.5.
   - In the modernized [`verify.py`](code/code%20fragments/verify.py), at $V_{\text{Hartree}} = 0$ on the symmetric $250/80/250\text{ \AA}$ well ($\Delta E_c = 0.23\text{ eV}$), FEM eigenvalues match the exact BenDaniel–Duke transcendental roots ($E_0 = 0.042400\text{ eV}$, $E_1 = 0.162205\text{ eV}$) to `< 1.4e-8 eV`, and the self-consistent 1D loop converges to `< 1e-5` in 14 iterations.
3. **2D Infinite Square Well ([`schrodinger.py`](schrodinger.py)) & 1D/2D Solvers:**
   - Root [`schrodinger.py`](schrodinger.py) matches analytical unit-square eigenvalues $\pi^2(n_x^2 + n_y^2)$ (`19.770` vs `19.739` on a $40\times 40$ P1 mesh).
   - Modernized [`code/selfcons1D/main.py`](code/selfcons1D/main.py) and [`code/selfcons2D/main.py`](code/selfcons2D/main.py) converge to `< 1e-5` at $E_F = 0.1\text{ eV}, T = 4\text{ K}$ in 27 and 23 iterations respectively, exhibiting 2DEG localization at the $\text{GaAs}/\text{AlGaAs}$ heterointerface.
4. **Thesis Ch. 4 Figures:**
   - [`thesis/vnt1.pdf`](thesis/vnt1.pdf) / [`thesis/fermi5c.png`](thesis/fermi5c.png) (Fig. 4.1; draft splits [`fermi5.png`](thesis/fermi5.png), [`time5.png`](thesis/time5.png)): $E_F \in [10^4, 4\times 10^4]$ sweep (failed to converge in 25 iterations).
   - [`thesis/vnt2.pdf`](thesis/vnt2.pdf) / [`thesis/fermi4c.png`](thesis/fermi4c.png) (Fig. 4.2): $E_F \in [1000, 4000]$ sweep ($E_F \le 2000$ converged in 4 iterations).
   - [`thesis/electrondensityfermi1020.png`](thesis/electrondensityfermi1020.png) & [`thesis/v(x).png`](thesis/v%28x%29.png) (Fig. 4.3; earlier drafts [`n.png`](thesis/n.png), [`potential.png`](thesis/potential.png)): $E_F = 1020.0$ electron density and potential.
   - [`thesis/wv1.png`](thesis/wv1.png)–[`thesis/wv4.png`](thesis/wv4.png) (Figs. 4.4–4.5; earlier drafts [`wf1.png`](thesis/wf1.png), [`wf2.png`](thesis/wf2.png)): First four eigenfunctions $\psi_1\dots\psi_4$.

### Bugs Fixed from the 2014 Codebase
The original 2014 Python 2 / legacy `dolfin` (~1.2–1.4) implementation suffered from several critical runtime, API, and physics bugs that are now resolved in the modernized solvers:
- **Runtime & API:** Python 2 `print` statements, `time.clock()` (removed in Python 3.8), removed `scipy.inf`/`scipy.sqrt`, unclosed `out.txt`, and deprecated `dolfin` 1.2 APIs (`CellFunction`, `FacetFunction`, `Measure("dx")[domains]`, `Expression` without `degree`, `.vector().array()`, blocking `plot(..., interactive=True)`) replaced by Python 3 and [`code/fem_backend.py`](code/fem_backend.py).
- **Physical constants & units:** `poisson.py` used the speed of light `pc.c` instead of `pc.e` for electron charge $q$, inverted/unit-mismatched $\varepsilon_0$ (`1` in 1D vs `1/8.854e-22` in 2D), differed in doping scaling by $10^6$ between 1D and 2D, and multiplied $\phi$ by `1.602e-19` in `main.py` (`V = -q*phi` when $\phi$ was already in Volts and $V$ in eV).
- **Band offset & geometry:** `meshCreator.py` computed `(1-0.3)*1.4 + 0.3*2.7 = 1.79 eV` (the $\text{Al}_{0.3}\text{Ga}_{0.7}\text{As}$ bandgap, not the $\sim 0.24\text{ eV}$ conduction band offset) and placed `0.0` in $\text{AlGaAs}$ vs `1.79` in $\text{GaAs}$ (inverted well); 1D `IntervalMesh(nx, 1, xf)` started at `x=1` instead of `0`; 2D `PeriodicBoundary.map` had a `-DOLFIN_EPS` offset; and `selfcons2D/poisson.py` pinned an interior substrate interface to `1.4 V`.
- **Schrödinger & Fermi–Dirac density:** `schrodinger.py` assembled matrices without applying Dirichlet BCs, omitted $L^2$-normalization of $\psi_k$, had an off-by-one `while` loop with hardcoded cutoff `1.8`, and ran a full dense `lapack` eigensolve; `electronDensity.py` omitted $m^*/m_e = 0.063$ in the DOS prefactor and truncated the Fermi–Dirac integral upper bound to `[ek, 2*ek + fermiEnergy]`.
- **Convergence & mixing:** `main.py` checked the *signed mean* `abs(sum(new - old)/N)` (allowing positive and negative errors to cancel) with `10e-5` (`1e-4`), and ran undamped Picard iteration ($\alpha = 1.0$).
- **1D verification (`verify.py`/`v*.py`/`meshCreator2.py`):** Fixed Python 2 integer division collapsing layer bounds (`250/580 == 0`) and `nk_factor` (`1/2/... == 0`), missing right-endpoint Dirichlet BC, missing $\hbar^2/(2m^*)$ and $1/L^2$ scaling, missing $k_B T$ in the Fermi–Dirac exponent, missing $q/\varepsilon_0$ and $N_D$ in `vpoisson.py`, uniform `0.23 MeV` band offset in `verify.py`, and missing $1/\sqrt{L}$ normalization.

### Preserved Historical Errata in Thesis PDF & Mathematica Notebooks
The original thesis PDFs, LaTeX sources, and Mathematica `.nb` files are preserved unmodified as historical artifacts; readers should keep these errata in mind:
- **Fermi energy units & sweep captions ([`thesis/plots.nb`](thesis/plots.nb), [`thesis/feras master's thesis.pdf`](thesis/feras%20master's%20thesis.pdf) Ch. 4):** [`plots.nb`](thesis/plots.nb) labels the x-axis `Fermi Energy (MeV)` (and [`thesis0.pdf`](thesis/thesis0.pdf) writes `MeV`), while the final thesis PDF changed the text to `eV` ($1000\text{–}2000\text{ eV}$); in physical GaAs/AlGaAs devices, Fermi energies are on the order of $\text{meV}$ ($\sim 0.01\text{–}0.25\text{ eV}$). Also `plots.nb` computes `time = 1/60 * timedata` (minutes) while labeling the legend `"Time (hrs)"` (reproduced in Fig. 4.1), and Figs. 4.1–4.2 captions swap $O(10^4)/O(10^3)$ for $O(10^5)/O(10^4)$.
- **2D vs 1D DOS description (Thesis Ch. 3.2, Eqs. 3.5–3.7):** Eq. (3.5) is the 2D-sheet subband integral ($j = 0$, appropriate for 1D confinement), whereas Section 3.2 refers to $j = -1/2$ (1D quantum-wire DOS) and writes $x = E - E_F$ with reversed sign/asymptotics.
- **Band offset value (Thesis Ch. 3.5 / Appendix 5.2):** Quotes $\Delta E_c = 1.8\text{ eV}$ from the bandgap formula `(1-0.3)*1.4 + 0.3*2.7 = 1.79 eV` rather than the conduction-band offset ($\approx 0.24\text{ eV}$).
- **Mathematica notebook [`poisson-shrodinger selfconsistently.nb`](poisson-shrodinger%20selfconsistently.nb):** Contains early exploratory cells (1D Poisson, QHO hitting `$RecursionLimit::reclim`, and a linear $V(x)=x$ Airy trial potential with unphysical boundary parameterization and non-iterated integration constants).
- **Other minor artifacts:** [`thesis/codemanual.tex~`](thesis/codemanual.tex~) leaves sections 1.2–1.4 empty (their content appears in Ch. 5 of [`thesis/feras master's thesis.pdf`](thesis/feras%20master's%20thesis.pdf)); Appendix 5.1 shows `while k < 10:` and `python main.py 0.0` whereas [`fermi.txt`](code/selfcons1D/fermi.txt) logged 25-iteration runs for $1000\text{–}40000$; and `thesis.tex~` uses the University of Toronto `ut-thesis.cls~` template for a University of Chicago thesis.

---

## 7. Prior Work & References

### Thesis Bibliography
1. **Tan, I.-H., Snider, G. L., Chang, L. D., & Hu, E. L. (1990).** "A self-consistent solution of Schrödinger-Poisson equations using a nonuniform mesh." *Journal of Applied Physics*, 68(8), 4071–4076. DOI: [10.1063/1.346245](https://doi.org/10.1063/1.346245)
2. **Trellakis, A., Andlauer, T., & Vogl, P. (2006).** "Efficient Solution of the Schrödinger-Poisson Equations in Semiconductor Device Simulations." In *Large-Scale Scientific Computing* (Lecture Notes in Computer Science, vol. 3743, pp. 602–609). Springer, Berlin, Heidelberg. DOI: [10.1007/11666806_69](https://doi.org/10.1007/11666806_69)
3. **Cruz Serra, A. M., & Abreu Santos, H. (1991).** "A one-dimensional, self-consistent numerical solution of Schrödinger and Poisson equations." *Journal of Applied Physics*, 70(5), 2734–2738. DOI: [10.1063/1.349389](https://doi.org/10.1063/1.349389)
4. **Huang, C.-K., & Goldsman, N. (2001).** "Self-Consistent Solution of Schrödinger Equation, Boltzmann Transport Equation, Poisson and Current-continuity Equation for MOSFET." In *Simulation of Semiconductor Processes and Devices 2001 (SISPAD '01)*, pp. 148–151. Springer Vienna. DOI: [10.1007/978-3-7091-6244-6_33](https://doi.org/10.1007/978-3-7091-6244-6_33)
5. **Ruić, D., & Jungemann, C. (2013).** "A self-consistent solution of the Poisson, Schrödinger and Boltzmann equations by a full Newton-Raphson approach for nanoscale semiconductor devices." *2013 International Conference on Simulation of Semiconductor Processes and Devices (SISPAD)*, pp. 356–359. DOI: [10.1109/SISPAD.2013.6650648](https://doi.org/10.1109/SISPAD.2013.6650648)
6. **Kittel, C. (with Chapter 18 by McEuen, P. L.) (2004).** *Introduction to Solid State Physics* (8th ed.). John Wiley & Sons. ISBN: `978-0471415268` *(cited in the thesis bibliography with 1986 alongside McEuen)*.
7. **Simon, S. H. (2013).** *The Oxford Solid State Basics*. Oxford University Press. ISBN: `978-0199680771`.

### Foundational Software & Code Provenance
- **FEniCS Project:** Logg, A., Mardal, K.-A., & Wells, G. N. (Eds.) (2012). *Automated Solution of Differential Equations by the Finite Element Method: The FEniCS Book*. Springer. DOI: [10.1007/978-3-642-23099-8](https://doi.org/10.1007/978-3-642-23099-8) · [fenicsproject.org](https://fenicsproject.org)
- **SLEPc:** Hernández, V., Román, J. E., & Vidal, V. (2005). "SLEPc: A scalable and flexible toolkit for the solution of eigenvalue problems." *ACM Transactions on Mathematical Software*, 31(3), 351–362. DOI: [10.1145/1089014.1089019](https://doi.org/10.1145/1089014.1089019)
- **Finite-well FEniCS reference scripts:** Greg von Winckel (2013), [`gregvw/FEniCS-examples`](https://github.com/gregvw/FEniCS-examples) (`finite_well.py`, GPLv3) — adapted in [`code/code fragments/finite_well.py`](code/code%20fragments/finite_well.py) and [`code/code fragments/twodfinite_well.py`](code/code%20fragments/twodfinite_well.py).
- **DOLFIN official demos:** Kristian B. Oelgaard (2007), [`code/code fragments/demo_periodic.py`](code/code%20fragments/demo_periodic.py); Marie E. Rognes (2011), [`code/code fragments/subdomains-poisson.py`](code/code%20fragments/subdomains-poisson.py).
