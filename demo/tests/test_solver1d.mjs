import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { PRESETS, PRESET_MAP } from '../js/presets.js';
import { CONSTANTS, exactBenDanielDukeEigenvalues, solve1D } from '../js/solver1d.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PARITY_PATH = path.resolve(__dirname, '../data/parity_1d.json');

/**
 * Independently assemble P1 FEM operators (H, M, Poisson stiffness K and load b)
 * directly from the returned mesh & potential to verify exact discrete residuals.
 */
function buildVerificationOperators(result) {
  const { x, phi, densityCm3, layers } = result;
  const nNodes = x.length;
  const nCells = nNodes - 1;
  const nInt = nNodes - 2;
  const { HB2_OVER_2M0, Q_OVER_EPS0, CM3_TO_ANGSTROM3 } = CONSTANTS;

  const md = new Float64Array(nInt);
  const mo = new Float64Array(Math.max(0, nInt - 1));
  const hd = new Float64Array(nInt);
  const ho = new Float64Array(Math.max(0, nInt - 1));

  const kd = new Float64Array(nInt);
  const ko = new Float64Array(Math.max(0, nInt - 1));
  const rhsP = new Float64Array(nInt);

  const findLayer = (xMid) => {
    for (const layer of layers) {
      if (xMid >= layer.x0 - 1e-9 && xMid <= layer.x1 + 1e-9) {
        return layer;
      }
    }
    throw new Error(`No layer found containing xMid=${xMid}`);
  };

  for (let e = 0; e < nCells; e++) {
    const h = x[e + 1] - x[e];
    const layer = findLayer(0.5 * (x[e] + x[e + 1]));
    const cKin = HB2_OVER_2M0 / layer.mEff;
    const dEc = layer.bandOffset || 0;
    const v0 = -phi[e];
    const v1 = -phi[e + 1];

    const m00 = (h / 3);
    const m01 = (h / 6);

    const h00 = cKin / h + (h / 12) * (3 * v0 + v1 + 4 * dEc);
    const h01 = -cKin / h + (h / 12) * (v0 + v1 + 2 * dEc);
    const h11 = cKin / h + (h / 12) * (v0 + 3 * v1 + 4 * dEc);

    const kP = layer.eps / h;
    const ndA3 = (layer.ndCm3 || 0) * CM3_TO_ANGSTROM3;
    const n0 = densityCm3[e] * CM3_TO_ANGSTROM3;
    const n1 = densityCm3[e + 1] * CM3_TO_ANGSTROM3;
    const b0 = Q_OVER_EPS0 * (ndA3 * 0.5 * h - (h / 6) * (2 * n0 + n1));
    const b1 = Q_OVER_EPS0 * (ndA3 * 0.5 * h - (h / 6) * (n0 + 2 * n1));

    const i0 = e - 1;
    const i1 = e;

    if (i0 >= 0) {
      md[i0] += m00;
      hd[i0] += h00;
      kd[i0] += kP;
      rhsP[i0] += b0;
    } else {
      // e == 0: left boundary coupling to phi[0]
      rhsP[i1] += kP * phi[0];
    }

    if (i1 < nInt) {
      md[i1] += m00;
      hd[i1] += h11;
      kd[i1] += kP;
      rhsP[i1] += b1;
    } else {
      // e == nCells - 1: right boundary coupling to phi[nNodes - 1]
      rhsP[i0] += kP * phi[nNodes - 1];
    }

    if (i0 >= 0 && i1 < nInt) {
      mo[i0] += m01;
      ho[i0] += h01;
      ko[i0] -= kP;
    }
  }

  const mulTridiag = (diag, off, vec) => {
    const out = new Float64Array(nInt);
    for (let i = 0; i < nInt; i++) {
      let s = diag[i] * vec[i];
      if (i > 0) s += off[i - 1] * vec[i - 1];
      if (i < nInt - 1) s += off[i] * vec[i + 1];
      out[i] = s;
    }
    return out;
  };

  return {
    nInt,
    applyM: (v) => mulTridiag(md, mo, v),
    applyH: (v) => mulTridiag(hd, ho, v),
    poissonResidual: () => {
      const phiInt = phi.subarray(1, nNodes - 1);
      const kPhi = mulTridiag(kd, ko, phiInt);
      let maxRes = 0;
      for (let i = 0; i < nInt; i++) {
        const r = Math.abs(kPhi[i] - rhsP[i]);
        if (r > maxRes) maxRes = r;
      }
      return maxRes;
    },
  };
}

test('Exact BenDaniel-Duke transcendental roots and flat-band P1 FEM accuracy', () => {
  const roots = exactBenDanielDukeEigenvalues({
    wellWidth: 80,
    v0: 0.23,
    mWell: 0.063,
    mBarrier: 0.0879,
  });

  assert.equal(roots.length, 2);
  assert.ok(Math.abs(roots[0] - 0.042400) < 1e-6, `E0=${roots[0]}`);
  assert.ok(Math.abs(roots[1] - 0.162205) < 1e-6, `E1=${roots[1]}`);

  const flat = solve1D(PRESET_MAP.well, { selfConsistent: false });
  assert.equal(flat.converged, true);
  assert.equal(flat.iterations, 1);
  assert.ok(Array.isArray(flat.exactEigenvalues));
  assert.equal(flat.exactEigenvalues.length, 2);

  for (let k = 0; k < 2; k++) {
    const err = Math.abs(flat.eigenvalues[k] - roots[k]);
    assert.ok(err < 5e-4, `Flat-band P1 FEM E${k} error ${err} >= 5e-4 eV`);
  }
});

test('Interface-aligned mesh places every layer boundary on an exact node', () => {
  for (const preset of PRESETS) {
    const res = solve1D(preset, { selfConsistent: false });
    const xArr = Array.from(res.x);
    for (const layer of res.layers) {
      const hasStart = xArr.some((xv) => Math.abs(xv - layer.x0) < 1e-11);
      const hasEnd = xArr.some((xv) => Math.abs(xv - layer.x1) < 1e-11);
      assert.ok(hasStart && hasEnd, `${preset.id} missing interface for ${layer.name}`);
    }
  }

  // hemt at nx=180 gives uniform h = 5 Å
  const hemt = solve1D(PRESET_MAP.hemt, { nx: 180, selfConsistent: false });
  assert.equal(hemt.x.length, 181);
  for (let i = 0; i < hemt.x.length - 1; i++) {
    const h = hemt.x[i + 1] - hemt.x[i];
    assert.ok(Math.abs(h - 5.0) < 1e-12, `Expected uniform h=5, got ${h}`);
  }
});

test('M-orthonormality (<1e-10) and eigenresiduals (<1e-9) on all 4 presets + thick-barrier double well', () => {
  const cases = [
    ...PRESETS.map((p) => ({ name: p.id, input: p, opts: {} })),
    {
      name: 'near-degenerate-double-well',
      input: [
        { name: 'B1', material: 'AlGaAs', thickness: 150, mEff: 0.0879, eps: 12.248, ndCm3: 0, bandOffset: 0.24 },
        { name: 'W1', material: 'GaAs', thickness: 70, mEff: 0.063, eps: 13.1, ndCm3: 0, bandOffset: 0 },
        { name: 'Mid', material: 'AlGaAs', thickness: 80, mEff: 0.0879, eps: 12.248, ndCm3: 0, bandOffset: 0.24 },
        { name: 'W2', material: 'GaAs', thickness: 70, mEff: 0.063, eps: 13.1, ndCm3: 0, bandOffset: 0 },
        { name: 'B2', material: 'AlGaAs', thickness: 150, mEff: 0.0879, eps: 12.248, ndCm3: 0, bandOffset: 0.24 },
      ],
      opts: { selfConsistent: false, nx: 200 },
    },
  ];

  for (const { name, input, opts } of cases) {
    const res = solve1D(input, opts);
    const ops = buildVerificationOperators(res);
    const m = res.eigenvalues.length;

    for (let i = 0; i < m; i++) {
      assert.equal(res.eigenvectors[i][0], 0);
      assert.equal(res.eigenvectors[i][res.x.length - 1], 0);
      const vi = res.eigenvectors[i].subarray(1, res.x.length - 1);
      const Mvi = ops.applyM(vi);
      const Hvi = ops.applyH(vi);

      let resNormSq = 0;
      let mNormSq = 0;
      for (let r = 0; r < ops.nInt; r++) {
        const diff = Hvi[r] - res.eigenvalues[i] * Mvi[r];
        resNormSq += diff * diff;
        mNormSq += Mvi[r] * Mvi[r];
      }
      const relRes = Math.sqrt(resNormSq / mNormSq);
      assert.ok(relRes < 1e-9, `${name} mode ${i} eigenresidual ${relRes} >= 1e-9`);

      for (let j = i; j < m; j++) {
        const vj = res.eigenvectors[j].subarray(1, res.x.length - 1);
        let dot = 0;
        for (let r = 0; r < ops.nInt; r++) dot += vj[r] * Mvi[r];
        const expected = i === j ? 1.0 : 0.0;
        const orthoErr = Math.abs(dot - expected);
        assert.ok(
          orthoErr < 1e-10,
          `${name} <psi_${i}|M|psi_${j}> error ${orthoErr} >= 1e-10`
        );
      }
    }
  }
});

test('Discrete Poisson residual (<1e-11) with zero and nonzero gate bias', () => {
  for (const preset of PRESETS) {
    for (const bias of [0.0, 0.25, -0.2]) {
      const res = solve1D(preset, { bias });
      assert.equal(res.converged, true, `${preset.id} bias=${bias} did not converge`);
      assert.equal(res.phi[0], 0.0);
      assert.ok(Math.abs(res.phi[res.phi.length - 1] - bias) < 1e-15);

      const ops = buildVerificationOperators(res);
      const pRes = ops.poissonResidual();
      assert.ok(pRes < 1e-11, `${preset.id} bias=${bias} Poisson residual ${pRes} >= 1e-11`);
    }
  }
});

test('Convergence, recordHistory snapshots, and <50 ms solve time on all 4 presets', () => {
  // Warm up V8 JIT once before timing assertions
  solve1D(PRESETS[0]);

  for (const preset of PRESETS) {
    const res = solve1D(preset, { recordHistory: true });
    assert.equal(res.converged, true, `${preset.id} failed to converge`);
    assert.ok(res.vError < 1e-5, `${preset.id} vError=${res.vError}`);
    assert.ok(res.nError < 1e-5, `${preset.id} nError=${res.nError}`);
    assert.ok(res.elapsedMs < 50, `${preset.id} took ${res.elapsedMs.toFixed(2)} ms >= 50 ms`);
    assert.equal(res.history.length, res.iterations);

    for (let i = 0; i < res.history.length; i++) {
      const snap = res.history[i];
      assert.equal(snap.iter, i + 1);
      assert.ok(Number.isFinite(snap.vError));
      assert.ok(Number.isFinite(snap.nError));
      assert.equal(snap.potential.length, res.x.length);
      assert.equal(snap.densityCm3.length, res.x.length);
      assert.equal(snap.phi.length, res.x.length);
      assert.ok(snap.eigenvalues.length >= 1);
      assert.ok(snap.eigenvectors.length >= 1 && snap.eigenvectors.length <= 6);
      assert.equal(snap.occupationsCm2.length, snap.eigenvalues.length);
    }

    // Verify snapshots are cloned (not aliased to final state when >1 iteration)
    if (res.history.length > 1) {
      assert.notStrictEqual(res.history[0].potential, res.history[res.history.length - 1].potential);
      assert.notDeepEqual(
        Array.from(res.history[0].potential),
        Array.from(res.history[res.history.length - 1].potential)
      );
    }
  }
});

test('Parity against Python FEM reference demo/data/parity_1d.json', (t) => {
  if (!fs.existsSync(PARITY_PATH)) {
    assert.fail(
      `Missing ${PARITY_PATH}; waiting for @datasets to generate demo/data/parity_1d.json`
    );
  }

  const parity = JSON.parse(fs.readFileSync(PARITY_PATH, 'utf8'));
  assert.ok(parity.hemt_4k?.degree1, 'parity_1d.json missing hemt_4k.degree1');

  const ref = parity.hemt_4k.degree1;
  const js = solve1D(PRESET_MAP.hemt, {
    fermiEnergy: 0.1,
    temperature: 4.0,
    nx: 180,
    selfConsistent: true,
  });

  assert.equal(js.converged, true);
  assert.equal(js.x.length, ref.x.length);

  // Eigenvalues parity (< 2e-3 eV for occupied/low states)
  const nCmp = Math.min(4, js.eigenvalues.length, ref.eigenvalues.length);
  for (let k = 0; k < nCmp; k++) {
    const errE = Math.abs(js.eigenvalues[k] - ref.eigenvalues[k]);
    assert.ok(errE < 2e-3, `hemt_4k E[${k}] diff ${errE} >= 2e-3 eV`);
  }

  // Potential V(x) parity against P2 reference (degree2, minimal interface smearing): < 3e-3 eV globally
  if (parity.hemt_4k.degree2) {
    const refD2 = parity.hemt_4k.degree2;
    for (let k = 0; k < nCmp; k++) {
      const errE = Math.abs(js.eigenvalues[k] - refD2.eigenvalues[k]);
      assert.ok(errE < 2e-3, `hemt_4k (d2) E[${k}] diff ${errE} >= 2e-3 eV`);
    }
    let maxVD2 = 0;
    for (let i = 0; i < js.x.length; i++) {
      const errV = Math.abs(js.potential[i] - refD2.potential[2 * i]);
      if (errV > maxVD2) maxVD2 = errV;
    }
    assert.ok(maxVD2 < 3e-3, `hemt_4k (d2) max |V_js - V_py| = ${maxVD2} >= 3e-3 eV`);
    const relD2 =
      Math.abs(js.sheetDensityCm2 - refD2.sheet_density_cm2) / refD2.sheet_density_cm2;
    assert.ok(relD2 < 0.02, `hemt_4k (d2) sheetDensity rel err ${(relD2 * 100).toFixed(3)}% >= 2%`);
  }

  // Potential V(x) parity against degree1: < 3e-3 eV in 2DEG channel (x >= 330 Å), < 5e-3 eV globally
  // (Python degree=1 uses nodal band_offset_dof which smears ΔEc across the 5 Å [145,150] cap cell)
  let maxVChannel = 0;
  let maxVGlobal = 0;
  for (let i = 0; i < js.x.length; i++) {
    const errV = Math.abs(js.potential[i] - ref.potential[i]);
    if (errV > maxVGlobal) maxVGlobal = errV;
    if (js.x[i] >= 330 && errV > maxVChannel) maxVChannel = errV;
  }
  assert.ok(maxVChannel < 3e-3, `hemt_4k 2DEG channel max |V_js - V_py| = ${maxVChannel} >= 3e-3 eV`);
  assert.ok(maxVGlobal < 5e-3, `hemt_4k global max |V_js - V_py| = ${maxVGlobal} >= 5e-3 eV`);

  // Sheet density parity (< 2%)
  const relSheetErr =
    Math.abs(js.sheetDensityCm2 - ref.sheet_density_cm2) / ref.sheet_density_cm2;
  assert.ok(relSheetErr < 0.02, `hemt_4k sheetDensity rel err ${(relSheetErr * 100).toFixed(3)}% >= 2%`);

  // Also check hemt_77k if present
  if (parity.hemt_77k) {
    const ref77 = parity.hemt_77k.degree1 || parity.hemt_77k;
    const js77 = solve1D(PRESET_MAP.hemt, {
      fermiEnergy: 0.15,
      temperature: 77.0,
      nx: 180,
      selfConsistent: true,
    });
    assert.equal(js77.converged, true);
    assert.ok(Math.abs(js77.eigenvalues[0] - ref77.eigenvalues[0]) < 2e-3);
    const rel77 =
      Math.abs(js77.sheetDensityCm2 - ref77.sheet_density_cm2) / ref77.sheet_density_cm2;
    assert.ok(rel77 < 0.02, `hemt_77k sheetDensity rel err ${(rel77 * 100).toFixed(3)}% >= 2%`);
  }

  // Also check verify_well if present
  if (parity.verify_well) {
    const refW = parity.verify_well;
    if (Array.isArray(refW.exact_bendaniel_duke_eigenvalues)) {
      const jsExact = exactBenDanielDukeEigenvalues({
        wellWidth: 80,
        v0: 0.23,
        mWell: 0.063,
        mBarrier: 0.0879,
      });
      for (let k = 0; k < refW.exact_bendaniel_duke_eigenvalues.length; k++) {
        assert.ok(Math.abs(jsExact[k] - refW.exact_bendaniel_duke_eigenvalues[k]) < 1e-8);
      }
    }
    const jsW = solve1D(PRESET_MAP.well, {
      fermiEnergy: 0.1,
      temperature: 300.0,
      nx: 174,
      selfConsistent: true,
    });
    assert.equal(jsW.converged, true);
    assert.ok(Math.abs(jsW.eigenvalues[0] - refW.eigenvalues[0]) < 2e-3);
  }
});
