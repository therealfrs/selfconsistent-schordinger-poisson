/**
 * Heterostructure device presets for the 1D P1 Galerkin FEM Schrödinger–Poisson solver.
 *
 * Units:
 *   thickness  : Å
 *   mEff       : dimensionless (m* / m0)
 *   eps        : relative permittivity ε_r
 *   ndCm3      : ionized donor concentration (cm^-3)
 *   bandOffset : conduction band offset ΔE_c (eV)
 */

export const PRESETS = [
  {
    id: 'hemt',
    name: 'GaAs / AlGaAs HEMT (2DEG)',
    shortName: 'HEMT 2DEG',
    subtitle: 'Modulation-doped single heterojunction (Tan et al. 1990)',
    description:
      'A modulation-doped n-AlGaAs donor layer separated by a 50 Å undoped spacer induces a high-mobility two-dimensional electron gas (2DEG) in the triangular potential well at the AlGaAs/i-GaAs interface (x = 400 Å).',
    layers: [
      {
        name: 'n-GaAs Cap',
        material: 'GaAs',
        thickness: 150,
        mEff: 0.063,
        eps: 13.1,
        ndCm3: 1.0e18,
        bandOffset: 0.0,
      },
      {
        name: 'n-AlGaAs Donor',
        material: 'AlGaAs',
        thickness: 200,
        mEff: 0.0879,
        eps: 12.248,
        ndCm3: 1.0e18,
        bandOffset: 0.24,
      },
      {
        name: 'AlGaAs Spacer',
        material: 'AlGaAs',
        thickness: 50,
        mEff: 0.0879,
        eps: 12.248,
        ndCm3: 0.0,
        bandOffset: 0.24,
      },
      {
        name: 'i-GaAs Buffer',
        material: 'GaAs',
        thickness: 500,
        mEff: 0.063,
        eps: 13.1,
        ndCm3: 0.0,
        bandOffset: 0.0,
      },
    ],
    defaults: {
      fermiEnergy: 0.1,
      temperature: 4.0,
      dopingScale: 1.0,
      bias: 0.0,
      nx: 180,
      selfConsistent: true,
    },
    hasExactAnalytical: false,
    highlightNote:
      '50 Å undoped AlGaAs spacer separates ionized donors from the triangular 2DEG channel at x = 400 Å.',
  },
  {
    id: 'well',
    name: 'Symmetric Finite Quantum Well',
    shortName: 'Quantum Well',
    subtitle: '80 Å GaAs well in n-Al₀.₃Ga₀.₇As barriers (verify.py benchmark)',
    description:
      'Symmetric 80 Å i-GaAs quantum well clad by 250 Å n-AlGaAs barriers (ΔE_c = 0.23 eV). At flat band, bound states match the exact BenDaniel–Duke transcendental equation.',
    layers: [
      {
        name: 'n-AlGaAs Left Barrier',
        material: 'AlGaAs',
        thickness: 250,
        mEff: 0.0879,
        eps: 12.048,
        ndCm3: 1.0e18,
        bandOffset: 0.23,
      },
      {
        name: 'i-GaAs Well',
        material: 'GaAs',
        thickness: 80,
        mEff: 0.063,
        eps: 13.1,
        ndCm3: 0.0,
        bandOffset: 0.0,
      },
      {
        name: 'n-AlGaAs Right Barrier',
        material: 'AlGaAs',
        thickness: 250,
        mEff: 0.0879,
        eps: 12.048,
        ndCm3: 1.0e18,
        bandOffset: 0.23,
      },
    ],
    defaults: {
      fermiEnergy: 0.1,
      temperature: 300.0,
      dopingScale: 1.0,
      bias: 0.0,
      nx: 174,
      selfConsistent: true,
    },
    hasExactAnalytical: true,
    highlightNote:
      'Turn off Self-Consistent (Hartree) to compare FEM subbands against exact BenDaniel–Duke roots (0.042400 eV, 0.162205 eV).',
  },
  {
    id: 'double-well',
    name: 'Coupled Double Quantum Well',
    shortName: 'Double Well',
    subtitle: 'Two 70 Å GaAs wells coupled through a 25 Å AlGaAs tunnel barrier',
    description:
      'Quantum tunneling through the central 25 Å AlGaAs barrier hybridizes isolated well eigenstates into closely spaced symmetric (ψ₀) and antisymmetric (ψ₁) doublets; small bias breaks symmetry.',
    layers: [
      {
        name: 'n-AlGaAs Left Barrier',
        material: 'AlGaAs',
        thickness: 200,
        mEff: 0.0879,
        eps: 12.248,
        ndCm3: 0.8e18,
        bandOffset: 0.24,
      },
      {
        name: 'i-GaAs Left Well',
        material: 'GaAs',
        thickness: 70,
        mEff: 0.063,
        eps: 13.1,
        ndCm3: 0.0,
        bandOffset: 0.0,
      },
      {
        name: 'i-AlGaAs Tunnel Barrier',
        material: 'AlGaAs',
        thickness: 25,
        mEff: 0.0879,
        eps: 12.248,
        ndCm3: 0.0,
        bandOffset: 0.24,
      },
      {
        name: 'i-GaAs Right Well',
        material: 'GaAs',
        thickness: 70,
        mEff: 0.063,
        eps: 13.1,
        ndCm3: 0.0,
        bandOffset: 0.0,
      },
      {
        name: 'n-AlGaAs Right Barrier',
        material: 'AlGaAs',
        thickness: 200,
        mEff: 0.0879,
        eps: 12.248,
        ndCm3: 0.8e18,
        bandOffset: 0.24,
      },
    ],
    defaults: {
      fermiEnergy: 0.11,
      temperature: 10.0,
      dopingScale: 1.0,
      bias: 0.0,
      nx: 180,
      selfConsistent: true,
    },
    hasExactAnalytical: false,
    highlightNote:
      'Tunnel coupling splits the ground state into symmetric (ψ₀) and antisymmetric (ψ₁) bonding/antibonding doublets.',
  },
  {
    id: 'wafer',
    name: '50 nm Doped GaAs Wafer (Thesis Fig. 3.2)',
    shortName: '50 nm Wafer',
    subtitle: '100 Å heavily doped n-GaAs core clad by 200 Å i-AlGaAs barriers',
    description:
      'Direct reproduction of thesis Fig. 3.2: a 10 nm heavily doped GaAs core (2.0×10¹⁸ cm⁻³) inside undoped AlGaAs barriers, where self-consistent electrostatics reshapes the well bottom.',
    layers: [
      {
        name: 'i-AlGaAs Left Cladding',
        material: 'AlGaAs',
        thickness: 200,
        mEff: 0.0879,
        eps: 12.248,
        ndCm3: 0.0,
        bandOffset: 0.24,
      },
      {
        name: 'n-GaAs Core',
        material: 'GaAs',
        thickness: 100,
        mEff: 0.063,
        eps: 13.1,
        ndCm3: 2.0e18,
        bandOffset: 0.0,
      },
      {
        name: 'i-AlGaAs Right Cladding',
        material: 'AlGaAs',
        thickness: 200,
        mEff: 0.0879,
        eps: 12.248,
        ndCm3: 0.0,
        bandOffset: 0.24,
      },
    ],
    defaults: {
      fermiEnergy: 0.12,
      temperature: 4.0,
      dopingScale: 1.0,
      bias: 0.0,
      nx: 200,
      selfConsistent: true,
    },
    hasExactAnalytical: false,
    highlightNote:
      '2.0×10¹⁸ cm⁻³ core doping produces strong Hartree screening and symmetric band bending across the 100 Å well.',
  },
];

export const PRESET_MAP = Object.fromEntries(PRESETS.map((preset) => [preset.id, preset]));
