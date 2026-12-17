/**
 * Zero-dependency 1D P1 Galerkin FEM self-consistent Schrödinger–Poisson solver.
 *
 * Units:
 *   Length   : Å
 *   Energy   : eV
 *   Potential: V (with electron potential energy -e * phi in eV)
 *   Density  : cm^-3 (3D) and cm^-2 (2D subband sheet) internally converted to/from Å^-3, Å^-2
 */

export const CONSTANTS = Object.freeze({
  HB2_OVER_2M0: 3.8099821161548606,
  Q_OVER_EPS0: 180.95128169876497,
  K_B_EV: 8.617333262145179e-5,
  ANGSTROM3_TO_CM3: 1e24,
  CM3_TO_ANGSTROM3: 1e-24,
  M_EFF_DOS: 0.063,
});

function brentRoot(fn, a0, b0, tol = 1e-13, maxIter = 80) {
  let a = a0;
  let b = b0;
  let fa = fn(a);
  let fb = fn(b);
  if (fa === 0) return a;
  if (fb === 0) return b;
  if (fa * fb > 0) return 0.5 * (a + b);

  let c = a;
  let fc = fa;
  let d = b - a;
  let e = d;

  for (let iter = 0; iter < maxIter; iter++) {
    if ((fb > 0 && fc > 0) || (fb < 0 && fc < 0)) {
      c = a;
      fc = fa;
      d = b - a;
      e = d;
    }
    if (Math.abs(fc) < Math.abs(fb)) {
      a = b;
      b = c;
      c = a;
      fa = fb;
      fb = fc;
      fc = fa;
    }
    const tol1 = 2 * Number.EPSILON * Math.abs(b) + 0.5 * tol;
    const xm = 0.5 * (c - b);
    if (Math.abs(xm) <= tol1 || fb === 0) {
      return b;
    }
    if (Math.abs(e) >= tol1 && Math.abs(fa) > Math.abs(fb)) {
      const s = fb / fa;
      let p;
      let q;
      if (a === c) {
        p = 2 * xm * s;
        q = 1 - s;
      } else {
        q = fa / fc;
        const r = fb / fc;
        p = s * (2 * xm * q * (q - r) - (b - a) * (r - 1));
        q = (q - 1) * (r - 1) * (s - 1);
      }
      if (p > 0) q = -q;
      p = Math.abs(p);
      const min1 = 3 * xm * q - Math.abs(tol1 * q);
      const min2 = Math.abs(e * q);
      if (2 * p < (min1 < min2 ? min1 : min2)) {
        e = d;
        d = p / q;
      } else {
        d = xm;
        e = d;
      }
    } else {
      d = xm;
      e = d;
    }
    a = b;
    fa = fb;
    if (Math.abs(d) > tol1) {
      b += d;
    } else {
      b += xm >= 0 ? tol1 : -tol1;
    }
    fb = fn(b);
  }
  return b;
}

/**
 * Exact bound-state eigenvalues (eV) of a symmetric BenDaniel–Duke finite quantum well.
 */
export function exactBenDanielDukeEigenvalues({
  wellWidth = 80,
  v0 = 0.23,
  mWell = 0.063,
  mBarrier = 0.0879,
} = {}) {
  const { HB2_OVER_2M0 } = CONSTANTS;
  if (!(wellWidth > 0) || !(v0 > 0) || !(mWell > 0) || !(mBarrier > 0)) {
    return [];
  }

  const evenRes = (e) => {
    const kw = Math.sqrt((mWell * e) / HB2_OVER_2M0);
    const kb = Math.sqrt((mBarrier * (v0 - e)) / HB2_OVER_2M0);
    return (kw / mWell) * Math.tan(0.5 * kw * wellWidth) - kb / mBarrier;
  };

  const oddRes = (e) => {
    const kw = Math.sqrt((mWell * e) / HB2_OVER_2M0);
    const kb = Math.sqrt((mBarrier * (v0 - e)) / HB2_OVER_2M0);
    return -(kw / mWell) / Math.tan(0.5 * kw * wellWidth) - kb / mBarrier;
  };

  const scanRoots = (fn) => {
    const nGrid = 4000;
    const eMin = 1e-7;
    const eMax = v0 - 1e-7;
    const step = (eMax - eMin) / (nGrid - 1);
    const roots = [];
    let prevE = eMin;
    let prevVal = fn(prevE);
    for (let i = 1; i < nGrid; i++) {
      const currE = eMin + i * step;
      const currVal = fn(currE);
      if (
        Number.isFinite(prevVal) &&
        Number.isFinite(currVal) &&
        prevVal * currVal < 0 &&
        Math.abs(prevVal - currVal) < 20.0
      ) {
        roots.push(brentRoot(fn, prevE, currE, 1e-13));
      }
      prevE = currE;
      prevVal = currVal;
    }
    return roots;
  };

  return [...scanRoots(evenRes), ...scanRoots(oddRes)].sort((a, b) => a - b);
}

/**
 * Distribute `nx` elements proportionally across layers so every layer interface
 * coincides with an exact mesh vertex.
 */
function buildInterfaceAlignedMesh(layers, targetNx, dopingScale) {
  const { HB2_OVER_2M0, CM3_TO_ANGSTROM3 } = CONSTANTS;
  if (!Array.isArray(layers) || layers.length === 0) {
    throw new Error('layers must be a non-empty array');
  }

  const totalThickness = layers.reduce((sum, layer) => sum + layer.thickness, 0);
  if (!(totalThickness > 0)) {
    throw new Error('Total layer thickness must be positive');
  }

  const nx = Math.max(layers.length, Math.round(targetNx));
  const ideal = layers.map((layer) => (nx * layer.thickness) / totalThickness);
  const counts = ideal.map((c) => Math.max(1, Math.floor(c)));

  let allocated = counts.reduce((sum, c) => sum + c, 0);
  if (allocated < nx) {
    const order = layers
      .map((_, idx) => ({ idx, rem: ideal[idx] - counts[idx] }))
      .sort((a, b) => b.rem - a.rem);
    let k = 0;
    while (allocated < nx) {
      counts[order[k % order.length].idx]++;
      allocated++;
      k++;
    }
  } else if (allocated > nx) {
    while (allocated > nx) {
      let bestIdx = -1;
      let smallestRem = Infinity;
      for (let i = 0; i < layers.length; i++) {
        if (counts[i] > 1) {
          const rem = ideal[i] - counts[i];
          if (rem < smallestRem) {
            smallestRem = rem;
            bestIdx = i;
          }
        }
      }
      if (bestIdx === -1) break;
      counts[bestIdx]--;
      allocated--;
    }
  }

  const nCells = allocated;
  const nNodes = nCells + 1;

  const x = new Float64Array(nNodes);
  const h = new Float64Array(nCells);
  const mEffCell = new Float64Array(nCells);
  const hb2mCell = new Float64Array(nCells);
  const epsCell = new Float64Array(nCells);
  const ndCell = new Float64Array(nCells);
  const bandOffsetCell = new Float64Array(nCells);
  const cellLayerIdx = new Int32Array(nCells);
  const resolvedLayers = [];

  let cursor = 0;
  let elemIdx = 0;
  x[0] = 0;

  for (let lIdx = 0; lIdx < layers.length; lIdx++) {
    const layer = layers[lIdx];
    const nElem = counts[lIdx];
    const dx = layer.thickness / nElem;
    const xStart = cursor;
    const xEnd = cursor + layer.thickness;
    const scaledNdCm3 = (layer.ndCm3 || 0) * dopingScale;
    const scaledNdA3 = scaledNdCm3 * CM3_TO_ANGSTROM3;
    const hb2m = HB2_OVER_2M0 / layer.mEff;

    resolvedLayers.push({
      ...layer,
      x0: xStart,
      x1: xEnd,
      elements: nElem,
      baseNdCm3: layer.ndCm3 || 0,
      ndCm3: scaledNdCm3,
    });

    for (let e = 0; e < nElem; e++) {
      x[elemIdx + 1] = e === nElem - 1 ? xEnd : xStart + (e + 1) * dx;
      h[elemIdx] = x[elemIdx + 1] - x[elemIdx];
      mEffCell[elemIdx] = layer.mEff;
      hb2mCell[elemIdx] = hb2m;
      epsCell[elemIdx] = layer.eps;
      ndCell[elemIdx] = scaledNdA3;
      bandOffsetCell[elemIdx] = layer.bandOffset || 0;
      cellLayerIdx[elemIdx] = lIdx;
      elemIdx++;
    }
    cursor = xEnd;
  }

  const bandOffset = new Float64Array(nNodes);
  const ndCm3 = new Float64Array(nNodes);
  for (let i = 0; i < nNodes; i++) {
    const cell = i < nCells ? i : nCells - 1;
    bandOffset[i] = bandOffsetCell[cell];
    ndCm3[i] = resolvedLayers[cellLayerIdx[cell]].ndCm3;
  }

  return {
    nCells,
    nNodes,
    x,
    h,
    mEffCell,
    hb2mCell,
    epsCell,
    ndCell,
    bandOffsetCell,
    cellLayerIdx,
    bandOffset,
    ndCm3,
    layers: resolvedLayers,
  };
}

/**
 * Pre-factored O(N) Thomas P1 FEM Poisson solver with variable permittivity.
 * Solves -d/dx (eps(x) dphi/dx) = (q/eps0) * (N_D(x) - n(x)) with Dirichlet BCs.
 */
function createPoissonSolver(mesh) {
  const { Q_OVER_EPS0 } = CONSTANTS;
  const { nCells, nNodes, h, epsCell, ndCell } = mesh;
  const nInt = nNodes - 2;

  if (nInt <= 0) {
    return {
      solve(nDof, phiLeft, phiRight) {
        const phi = new Float64Array(nNodes);
        phi[0] = phiLeft;
        phi[nNodes - 1] = phiRight;
        return phi;
      },
    };
  }

  const a = new Float64Array(nInt);
  const invDenom = new Float64Array(nInt);
  const cPrime = new Float64Array(nInt);
  const bNd = new Float64Array(nInt);

  for (let m = 0; m < nInt; m++) {
    const kL = epsCell[m] / h[m];
    const kR = epsCell[m + 1] / h[m + 1];
    a[m] = m > 0 ? -kL : 0;
    const bDiag = kL + kR;
    const cSup = m < nInt - 1 ? -kR : 0;

    if (m === 0) {
      invDenom[0] = 1.0 / bDiag;
      if (nInt > 1) {
        cPrime[0] = cSup * invDenom[0];
      }
    } else {
      const denom = bDiag - a[m] * cPrime[m - 1];
      invDenom[m] = 1.0 / denom;
      if (m < nInt - 1) {
        cPrime[m] = cSup * invDenom[m];
      }
    }

    bNd[m] = Q_OVER_EPS0 * 0.5 * (ndCell[m] * h[m] + ndCell[m + 1] * h[m + 1]);
  }

  const kLeft = epsCell[0] / h[0];
  const kRight = epsCell[nCells - 1] / h[nCells - 1];
  const yBuf = new Float64Array(nInt);

  return {
    solve(nDof, phiLeft, phiRight) {
      for (let m = 0; m < nInt; m++) {
        const hL = h[m];
        const hR = h[m + 1];
        const nL = nDof[m];
        const nC = nDof[m + 1];
        const nR = nDof[m + 2];
        const mLoad = (hL / 6.0) * (nL + 2.0 * nC) + (hR / 6.0) * (2.0 * nC + nR);
        let rhs = bNd[m] - Q_OVER_EPS0 * mLoad;
        if (m === 0) rhs += kLeft * phiLeft;
        if (m === nInt - 1) rhs += kRight * phiRight;
        yBuf[m] = m === 0 ? rhs * invDenom[0] : (rhs - a[m] * yBuf[m - 1]) * invDenom[m];
      }

      const phi = new Float64Array(nNodes);
      phi[0] = phiLeft;
      phi[nNodes - 1] = phiRight;
      phi[nNodes - 2] = yBuf[nInt - 1];
      for (let m = nInt - 2; m >= 0; m--) {
        phi[m + 1] = yBuf[m] - cPrime[m] * phi[m + 2];
      }
      return phi;
    },
  };
}

/**
 * Precomputed static interior P1 Schrödinger operators (kinetic + mass + cellwise band offset)
 * and workspace buffers for zero-allocation tridiagonal eigensolving.
 */
function createSchrodingerSolver(mesh) {
  const { nCells, nNodes, h, hb2mCell, bandOffsetCell } = mesh;
  const n = nNodes - 2;

  const md = new Float64Array(n);
  const mo = new Float64Array(Math.max(0, n - 1));
  const staticHd = new Float64Array(n);
  const staticHo = new Float64Array(Math.max(0, n - 1));

  for (let m = 0; m < n; m++) {
    const hL = h[m];
    const hR = h[m + 1];
    md[m] = (hL + hR) / 3.0;
    staticHd[m] =
      hb2mCell[m] / hL +
      hb2mCell[m + 1] / hR +
      (bandOffsetCell[m] * hL + bandOffsetCell[m + 1] * hR) / 3.0;
    if (m < n - 1) {
      mo[m] = hR / 6.0;
      staticHo[m] = -hb2mCell[m + 1] / hR + (bandOffsetCell[m + 1] * hR) / 6.0;
    }
  }

  const hd = new Float64Array(n);
  const ho = new Float64Array(Math.max(0, n - 1));

  // Scratch buffers for tridiagonal LU with partial pivoting
  const dl = new Float64Array(Math.max(0, n - 1));
  const dDiag = new Float64Array(n);
  const du = new Float64Array(Math.max(0, n - 1));
  const du2 = new Float64Array(Math.max(0, n - 2));
  const mult = new Float64Array(Math.max(0, n - 1));
  const piv = new Uint8Array(Math.max(0, n - 1));

  const vBuf = new Float64Array(n);
  const mvBuf = new Float64Array(n);
  const yBuf = new Float64Array(n);
  const myBuf = new Float64Array(n);
  const hyBuf = new Float64Array(n);

  function countBelow(sigma) {
    let count = 0;
    let d = hd[0] - sigma * md[0];
    if (d < 0) count++;
    for (let i = 1; i < n; i++) {
      const e = ho[i - 1] - sigma * mo[i - 1];
      const diag = hd[i] - sigma * md[i];
      if (e === 0) {
        d = diag;
      } else if (Math.abs(d) < 1e-300) {
        // 2x2 zero-pivot block has 1 negative & 1 positive eigenvalue; Schur complement on next row is 0.
        d = -Infinity;
      } else {
        d = diag - (e * e) / d;
      }
      if (d < 0) count++;
    }
    return count;
  }

  function applyM(src, dst) {
    if (n === 1) {
      dst[0] = md[0] * src[0];
      return;
    }
    dst[0] = md[0] * src[0] + mo[0] * src[1];
    for (let i = 1; i < n - 1; i++) {
      dst[i] = mo[i - 1] * src[i - 1] + md[i] * src[i] + mo[i] * src[i + 1];
    }
    dst[n - 1] = mo[n - 2] * src[n - 2] + md[n - 1] * src[n - 1];
  }

  function applyH(src, dst) {
    if (n === 1) {
      dst[0] = hd[0] * src[0];
      return;
    }
    dst[0] = hd[0] * src[0] + ho[0] * src[1];
    for (let i = 1; i < n - 1; i++) {
      dst[i] = ho[i - 1] * src[i - 1] + hd[i] * src[i] + ho[i] * src[i + 1];
    }
    dst[n - 1] = ho[n - 2] * src[n - 2] + hd[n - 1] * src[n - 1];
  }

  function dot(aArr, bArr) {
    let s = 0;
    for (let i = 0; i < n; i++) s += aArr[i] * bArr[i];
    return s;
  }

  function factorShiftedLU(sigma) {
    let maxAbs = 0;
    for (let i = 0; i < n; i++) {
      const diag = hd[i] - sigma * md[i];
      dDiag[i] = diag;
      const aDiag = Math.abs(diag);
      if (aDiag > maxAbs) maxAbs = aDiag;
      if (i < n - 1) {
        const off = ho[i] - sigma * mo[i];
        dl[i] = off;
        du[i] = off;
        const aOff = Math.abs(off);
        if (aOff > maxAbs) maxAbs = aOff;
      }
      if (i < n - 2) du2[i] = 0;
    }

    const pivFloor = 1e-15 * Math.max(maxAbs, 1e-30);
    for (let i = 0; i < n - 1; i++) {
      if (Math.abs(dl[i]) > Math.abs(dDiag[i])) {
        piv[i] = 1;
        let tmp = dDiag[i];
        dDiag[i] = dl[i];
        dl[i] = tmp;

        tmp = du[i];
        du[i] = dDiag[i + 1];
        dDiag[i + 1] = tmp;

        if (i < n - 2) {
          du2[i] = du[i + 1];
          du[i + 1] = 0;
        }
      } else {
        piv[i] = 0;
      }

      if (Math.abs(dDiag[i]) < pivFloor) {
        dDiag[i] = dDiag[i] >= 0 ? pivFloor : -pivFloor;
      }
      const m = dl[i] / dDiag[i];
      mult[i] = m;
      dDiag[i + 1] -= m * du[i];
      if (i < n - 2) {
        du[i + 1] -= m * du2[i];
      }
    }
    if (Math.abs(dDiag[n - 1]) < pivFloor) {
      dDiag[n - 1] = dDiag[n - 1] >= 0 ? pivFloor : -pivFloor;
    }
  }

  function solveLU(rhs, out) {
    out.set(rhs);
    for (let i = 0; i < n - 1; i++) {
      if (piv[i]) {
        const tmp = out[i];
        out[i] = out[i + 1];
        out[i + 1] = tmp;
      }
      out[i + 1] -= mult[i] * out[i];
    }
    out[n - 1] /= dDiag[n - 1];
    if (n >= 2) {
      out[n - 2] = (out[n - 2] - du[n - 2] * out[n - 1]) / dDiag[n - 2];
    }
    for (let i = n - 3; i >= 0; i--) {
      out[i] = (out[i] - du[i] * out[i + 1] - du2[i] * out[i + 2]) / dDiag[i];
    }
  }

  function mOrthogonalizeTwoPass(vec, basis, mBasis, count) {
    for (let pass = 0; pass < 2; pass++) {
      for (let p = 0; p < count; p++) {
        const proj = dot(vec, mBasis[p]);
        if (proj !== 0) {
          const bp = basis[p];
          for (let i = 0; i < n; i++) {
            vec[i] -= proj * bp[i];
          }
        }
      }
    }
  }

  return {
    solve(vHartree, { maxStates = 8, energyCutoff = Infinity, maxCap = 24 } = {}) {
      if (n <= 0) {
        return { eigenvalues: new Float64Array(0), eigenvectors: [] };
      }

      // Assemble H = T + V_hartree (exact P1 quadrature) + V_bandOffset (cellwise)
      let vMin = Infinity;
      for (let e = 0; e < nCells; e++) {
        const vCellMin =
          Math.min(vHartree[e], vHartree[e + 1]) + bandOffsetCell[e];
        if (vCellMin < vMin) vMin = vCellMin;
      }

      for (let m = 0; m < n; m++) {
        const hL12 = h[m] / 12.0;
        const hR12 = h[m + 1] / 12.0;
        hd[m] =
          staticHd[m] +
          hL12 * (vHartree[m] + 3.0 * vHartree[m + 1]) +
          hR12 * (3.0 * vHartree[m + 1] + vHartree[m + 2]);
        if (m < n - 1) {
          ho[m] = staticHo[m] + hR12 * (vHartree[m + 1] + vHartree[m + 2]);
        }
      }

      // Lower bound via variational minimum of potential; step down if needed
      let lo = vMin - 0.01;
      while (countBelow(lo) > 0) {
        lo -= Math.max(1.0, Math.abs(lo) * 0.5);
      }

      const kMin = Math.min(n, Math.max(1, maxStates));
      const kMax = Math.min(n, maxCap);
      const nBelowCut = Number.isFinite(energyCutoff) ? countBelow(energyCutoff) : 0;
      const kNeeded = Math.min(kMax, Math.max(kMin, nBelowCut + 1));

      let hi = Number.isFinite(energyCutoff)
        ? Math.max(energyCutoff + 0.5, lo + 1.0)
        : lo + 1.0;
      while (countBelow(hi) < kNeeded) {
        hi = lo + 2.0 * (hi - lo);
      }

      const loArr = new Float64Array(kNeeded);
      const hiArr = new Float64Array(kNeeded);
      loArr.fill(lo);
      hiArr.fill(hi);

      if (Number.isFinite(energyCutoff)) {
        for (let m = 0; m < kNeeded; m++) {
          if (m < nBelowCut && energyCutoff < hiArr[m]) hiArr[m] = energyCutoff;
          if (m >= nBelowCut && energyCutoff > loArr[m]) loArr[m] = energyCutoff;
        }
      }

      const evals = new Float64Array(kNeeded);
      for (let j = 0; j < kNeeded; j++) {
        let a = loArr[j];
        let b = hiArr[j];
        const tol = 1e-13 * Math.max(1.0, Math.abs(a) + Math.abs(b));
        for (let it = 0; it < 64 && b - a > tol; it++) {
          const mid = 0.5 * (a + b);
          const c = countBelow(mid);
          for (let m = j; m < kNeeded; m++) {
            if (m < c) {
              if (mid < hiArr[m]) hiArr[m] = mid;
            } else {
              if (mid > loArr[m]) loArr[m] = mid;
            }
          }
          a = loArr[j];
          b = hiArr[j];
        }
        evals[j] = 0.5 * (a + b);
      }

      const basis = new Array(kNeeded);
      const mBasis = new Array(kNeeded);

      for (let j = 0; j < kNeeded; j++) {
        // Keep shift slightly offset from any previously converged eigenvalue in a near-degenerate cluster
        let sigma = evals[j];
        if (j > 0 && Math.abs(sigma - evals[j - 1]) < 1e-10) {
          sigma = evals[j] + 1e-10;
        }
        factorShiftedLU(sigma);

        for (let i = 0; i < n; i++) {
          vBuf[i] = Math.sin((i + 1) * (1.234567 + 0.71 * j));
        }
        if (j > 0) {
          mOrthogonalizeTwoPass(vBuf, basis, mBasis, j);
        }
        applyM(vBuf, mvBuf);
        let initNorm = Math.sqrt(Math.max(dot(vBuf, mvBuf), 1e-300));
        for (let i = 0; i < n; i++) vBuf[i] /= initNorm;

        let rq = evals[j];
        for (let it = 0; it < 12; it++) {
          applyM(vBuf, mvBuf);
          solveLU(mvBuf, yBuf);
          if (j > 0) {
            mOrthogonalizeTwoPass(yBuf, basis, mBasis, j);
          }
          applyM(yBuf, myBuf);
          let yNormSq = dot(yBuf, myBuf);
          if (!(yNormSq > 1e-280)) {
            for (let i = 0; i < n; i++) {
              yBuf[i] = Math.sin((i + 1) * (2.718281 + 0.37 * (j + it + 1)));
            }
            if (j > 0) mOrthogonalizeTwoPass(yBuf, basis, mBasis, j);
            applyM(yBuf, myBuf);
            yNormSq = dot(yBuf, myBuf);
          }
          const invNorm = 1.0 / Math.sqrt(Math.max(yNormSq, 1e-300));
          for (let i = 0; i < n; i++) {
            yBuf[i] *= invNorm;
            myBuf[i] *= invNorm;
          }

          applyH(yBuf, hyBuf);
          rq = dot(yBuf, hyBuf);
          vBuf.set(yBuf);

          if (it >= 1) {
            let resSq = 0;
            let mySq = 0;
            for (let i = 0; i < n; i++) {
              const r = hyBuf[i] - rq * myBuf[i];
              resSq += r * r;
              mySq += myBuf[i] * myBuf[i];
            }
            if (Math.sqrt(resSq / Math.max(mySq, 1e-300)) < 1e-11) {
              break;
            }
          }
        }

        // Consistent sign convention: leftmost significant peak positive
        let maxAbs = 0;
        for (let i = 0; i < n; i++) {
          const av = Math.abs(vBuf[i]);
          if (av > maxAbs) maxAbs = av;
        }
        let sign = 1.0;
        const thresh = 0.5 * maxAbs;
        for (let i = 0; i < n; i++) {
          if (Math.abs(vBuf[i]) >= thresh) {
            if (vBuf[i] < 0) sign = -1.0;
            break;
          }
        }

        const vec = new Float64Array(n);
        const mVec = new Float64Array(n);
        for (let i = 0; i < n; i++) vec[i] = sign * vBuf[i];
        applyM(vec, mVec);
        basis[j] = vec;
        mBasis[j] = mVec;
        evals[j] = rq;
      }

      // Sort ascending by Rayleigh quotient and pad Dirichlet boundaries psi[0]=psi[N]=0
      const order = Array.from({ length: kNeeded }, (_, idx) => idx).sort(
        (aIdx, bIdx) => evals[aIdx] - evals[bIdx]
      );
      const sortedEvals = new Float64Array(kNeeded);
      const eigenvectors = new Array(kNeeded);
      for (let k = 0; k < kNeeded; k++) {
        const srcIdx = order[k];
        sortedEvals[k] = evals[srcIdx];
        const full = new Float64Array(nNodes);
        full.set(basis[srcIdx], 1);
        eigenvectors[k] = full;
      }

      return { eigenvalues: sortedEvals, eigenvectors };
    },
  };
}

/**
 * Compute 2D subband sheet occupations (1/Å^2) via exact Fermi–Dirac integral.
 */
function computeOccupationsA2(eigenvalues, fermiEnergy, temperature, mEffDos) {
  const { HB2_OVER_2M0, K_B_EV } = CONSTANTS;
  const kT = K_B_EV * temperature;
  const dos2d = mEffDos / (2.0 * Math.PI * HB2_OVER_2M0);
  const kLen = eigenvalues.length;
  const occ = new Float64Array(kLen);
  for (let k = 0; k < kLen; k++) {
    const eta = (fermiEnergy - eigenvalues[k]) / kT;
    const log1pExp = eta > 0 ? eta + Math.log1p(Math.exp(-eta)) : Math.log1p(Math.exp(eta));
    occ[k] = dos2d * kT * log1pExp;
  }
  return occ;
}

function computeDensityA3(eigenvectors, occA2, nNodes) {
  const n = new Float64Array(nNodes);
  for (let k = 0; k < eigenvectors.length; k++) {
    const nk = occA2[k];
    if (nk === 0) continue;
    const psi = eigenvectors[k];
    for (let i = 0; i < nNodes; i++) {
      const p = psi[i];
      n[i] += nk * p * p;
    }
  }
  return n;
}

function linfError(a, b) {
  let maxErr = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > maxErr) maxErr = d;
  }
  return maxErr;
}

function relL2Error(a, b) {
  let num = 0;
  let den = 0;
  for (let i = 0; i < a.length; i++) {
    const diff = a[i] - b[i];
    num += diff * diff;
    den += a[i] * a[i];
  }
  return Math.sqrt(num) / Math.max(Math.sqrt(den), 1e-30);
}

/**
 * Solve small dense linear system A * x = b via Gaussian elimination with partial pivoting.
 */
function solveSmallDense(A, b) {
  const m = b.length;
  const mat = A.map((row) => Float64Array.from(row));
  const rhs = Float64Array.from(b);

  for (let col = 0; col < m; col++) {
    let pivRow = col;
    let pivVal = Math.abs(mat[col][col]);
    for (let r = col + 1; r < m; r++) {
      const v = Math.abs(mat[r][col]);
      if (v > pivVal) {
        pivVal = v;
        pivRow = r;
      }
    }
    if (!(pivVal > 1e-300)) return null;
    if (pivRow !== col) {
      const tmpRow = mat[col];
      mat[col] = mat[pivRow];
      mat[pivRow] = tmpRow;
      const tmpRhs = rhs[col];
      rhs[col] = rhs[pivRow];
      rhs[pivRow] = tmpRhs;
    }
    const diag = mat[col][col];
    for (let r = col + 1; r < m; r++) {
      const factor = mat[r][col] / diag;
      if (factor === 0) continue;
      for (let c = col; c < m; c++) {
        mat[r][c] -= factor * mat[col][c];
      }
      rhs[r] -= factor * rhs[col];
    }
  }

  const x = new Float64Array(m);
  for (let r = m - 1; r >= 0; i_check_noop(), r--) {
    let s = rhs[r];
    for (let c = r + 1; c < m; c++) {
      s -= mat[r][c] * x[c];
    }
    x[r] = s / mat[r][r];
    if (!Number.isFinite(x[r])) return null;
  }
  return x;
}

function i_check_noop() {}

/**
 * Anderson DIIS mixer with ring buffer and damped Picard fallback.
 */
function createAndersonMixer(n, { alpha = 0.12, mMax = 5, reg = 1e-6 } = {}) {
  let xPrev = null;
  let rPrev = null;
  const dXBuf = Array.from({ length: mMax }, () => new Float64Array(n));
  const dRBuf = Array.from({ length: mMax }, () => new Float64Array(n));
  let count = 0;
  let head = 0;

  return function mix(xIn, fOut) {
    const rK = new Float64Array(n);
    for (let i = 0; i < n; i++) rK[i] = fOut[i] - xIn[i];

    if (mMax <= 0 || xPrev === null) {
      xPrev = Float64Array.from(xIn);
      rPrev = rK;
      const out = new Float64Array(n);
      for (let i = 0; i < n; i++) out[i] = xIn[i] + alpha * rK[i];
      return out;
    }

    const dXSlot = dXBuf[head];
    const dRSlot = dRBuf[head];
    for (let i = 0; i < n; i++) {
      dXSlot[i] = xIn[i] - xPrev[i];
      dRSlot[i] = rK[i] - rPrev[i];
    }
    xPrev.set(xIn);
    rPrev.set(rK);

    head = (head + 1) % mMax;
    if (count < mMax) count++;
    const m = count;

    const gram = Array.from({ length: m }, () => new Float64Array(m));
    const rhs = new Float64Array(m);
    let trace = 0;
    for (let a = 0; a < m; a++) {
      const ra = dRBuf[a];
      let raRk = 0;
      for (let i = 0; i < n; i++) raRk += ra[i] * rK[i];
      rhs[a] = raRk;
      for (let b = a; b < m; b++) {
        const rb = dRBuf[b];
        let s = 0;
        for (let i = 0; i < n; i++) s += ra[i] * rb[i];
        gram[a][b] = s;
        gram[b][a] = s;
      }
      trace += gram[a][a];
    }

    const shift = reg * (trace / m + 1e-30);
    for (let a = 0; a < m; a++) gram[a][a] += shift;

    const gamma = solveSmallDense(gram, rhs);
    let fallback = gamma === null;
    if (!fallback) {
      let l1 = 0;
      for (let a = 0; a < m; a++) l1 += Math.abs(gamma[a]);
      if (!Number.isFinite(l1) || l1 > 20.0) fallback = true;
    }

    const out = new Float64Array(n);
    if (fallback) {
      for (let i = 0; i < n; i++) out[i] = xIn[i] + alpha * rK[i];
      return out;
    }

    for (let i = 0; i < n; i++) {
      let dxComb = 0;
      let drComb = 0;
      for (let a = 0; a < m; a++) {
        const g = gamma[a];
        dxComb += g * dXBuf[a][i];
        drComb += g * dRBuf[a][i];
      }
      out[i] = xIn[i] - dxComb + alpha * (rK[i] - drComb);
    }
    return out;
  };
}

function resolveAnalyticalRoots(presetObj, layers) {
  if (!presetObj || !presetObj.hasExactAnalytical || layers.length !== 3) {
    return null;
  }
  const [left, well, right] = layers;
  const v0 = Math.max(left.bandOffset || 0, right.bandOffset || 0) - (well.bandOffset || 0);
  if (!(v0 > 0)) return null;
  return exactBenDanielDukeEigenvalues({
    wellWidth: well.thickness,
    v0,
    mWell: well.mEff,
    mBarrier: left.mEff,
  });
}

/**
 * Solve the 1D self-consistent Schrödinger–Poisson problem on an interface-aligned P1 mesh.
 *
 * @param {object|Array} presetOrLayers Preset object (with `layers`, `defaults`) or array of layer specs.
 * @param {object} [options] Solver configuration overrides.
 */
export function solve1D(presetOrLayers, options = {}) {
  const tStart = performance.now();
  const isPreset = !Array.isArray(presetOrLayers) && presetOrLayers && Array.isArray(presetOrLayers.layers);
  const presetObj = isPreset ? presetOrLayers : null;
  const baseLayers = isPreset ? presetOrLayers.layers : presetOrLayers;
  const defaults = presetObj?.defaults || {};

  const fermiEnergy = options.fermiEnergy ?? defaults.fermiEnergy ?? 0.1;
  const temperature = Math.max(1e-3, options.temperature ?? defaults.temperature ?? 4.0);
  const dopingScale = options.dopingScale ?? defaults.dopingScale ?? 1.0;
  const bias = options.bias ?? defaults.bias ?? 0.0;
  const nx = options.nx ?? defaults.nx ?? 180;
  const selfConsistent = options.selfConsistent ?? defaults.selfConsistent ?? true;
  const maxStates = options.maxStates ?? 8;
  const maxIter = options.maxIter ?? 100;
  const tol = options.tol ?? 1e-5;
  const alpha = options.alpha ?? 0.12;
  const recordHistory = Boolean(options.recordHistory);

  const mesh = buildInterfaceAlignedMesh(baseLayers, nx, dopingScale);
  const { nNodes, x, bandOffset, ndCm3, layers } = mesh;
  const schrodinger = createSchrodingerSolver(mesh);
  const exactEigenvalues = resolveAnalyticalRoots(presetObj, layers);

  const energyCutoff = fermiEnergy + 15.0 * CONSTANTS.K_B_EV * temperature;
  const phiLeft = 0.0;
  const phiRight = bias;
  const xTotal = x[nNodes - 1] - x[0];

  const makeSnapshotExtras = (potential, densityCm3, phi, eigenvalues, eigenvectors, occCm2) => {
    if (!recordHistory) return {};
    const topK = Math.min(6, eigenvectors.length);
    const clonedVecs = new Array(topK);
    for (let k = 0; k < topK; k++) {
      clonedVecs[k] = Float64Array.from(eigenvectors[k]);
    }
    return {
      potential: Float64Array.from(potential),
      densityCm3: Float64Array.from(densityCm3),
      phi: Float64Array.from(phi),
      eigenvalues: Float64Array.from(eigenvalues),
      eigenvectors: clonedVecs,
      occupationsCm2: Float64Array.from(occCm2),
    };
  };

  if (!selfConsistent) {
    const phi = new Float64Array(nNodes);
    const vHartree = new Float64Array(nNodes);
    const potential = new Float64Array(nNodes);
    for (let i = 0; i < nNodes; i++) {
      const ramp = xTotal > 0 ? phiLeft + (phiRight - phiLeft) * ((x[i] - x[0]) / xTotal) : 0;
      phi[i] = ramp;
      vHartree[i] = -ramp;
      potential[i] = vHartree[i] + bandOffset[i];
    }

    const { eigenvalues, eigenvectors } = schrodinger.solve(vHartree, {
      maxStates,
      energyCutoff,
      maxCap: 24,
    });
    const occA2 = computeOccupationsA2(eigenvalues, fermiEnergy, temperature, CONSTANTS.M_EFF_DOS);
    const occCm2 = new Float64Array(occA2.length);
    let sheetDensityCm2 = 0;
    for (let k = 0; k < occA2.length; k++) {
      occCm2[k] = occA2[k] * 1e16;
      sheetDensityCm2 += occCm2[k];
    }
    const nA3 = computeDensityA3(eigenvectors, occA2, nNodes);
    const densityCm3 = new Float64Array(nNodes);
    let peakDensityCm3 = 0;
    for (let i = 0; i < nNodes; i++) {
      const val = nA3[i] * CONSTANTS.ANGSTROM3_TO_CM3;
      densityCm3[i] = val;
      if (val > peakDensityCm3) peakDensityCm3 = val;
    }

    const history = [
      {
        iter: 1,
        vError: 0,
        nError: 0,
        ...makeSnapshotExtras(potential, densityCm3, phi, eigenvalues, eigenvectors, occCm2),
      },
    ];

    return {
      x,
      bandOffset,
      potential,
      phi,
      densityCm3,
      ndCm3,
      eigenvalues,
      eigenvectors,
      occupationsCm2: occCm2,
      sheetDensityCm2,
      peakDensityCm3,
      converged: true,
      iterations: 1,
      vError: 0,
      nError: 0,
      elapsedMs: performance.now() - tStart,
      exactEigenvalues,
      layers,
      history,
    };
  }

  const poisson = createPoissonSolver(mesh);
  const mixer = createAndersonMixer(nNodes, { alpha, mMax: 5, reg: 1e-6 });

  let vHartree = new Float64Array(nNodes);
  for (let i = 0; i < nNodes; i++) {
    const ramp = xTotal > 0 ? phiLeft + (phiRight - phiLeft) * ((x[i] - x[0]) / xTotal) : 0;
    vHartree[i] = -ramp;
  }
  let nA3 = new Float64Array(nNodes);
  let phi = new Float64Array(nNodes);
  let eigenvalues = new Float64Array(0);
  let eigenvectors = [];
  let occCm2 = new Float64Array(0);
  let densityCm3 = new Float64Array(nNodes);

  let converged = false;
  let iterations = 0;
  let vError = Infinity;
  let nError = Infinity;
  const history = [];

  for (let iter = 1; iter <= maxIter; iter++) {
    iterations = iter;
    ({ eigenvalues, eigenvectors } = schrodinger.solve(vHartree, {
      maxStates,
      energyCutoff,
      maxCap: 24,
    }));

    const occA2 = computeOccupationsA2(eigenvalues, fermiEnergy, temperature, CONSTANTS.M_EFF_DOS);
    occCm2 = new Float64Array(occA2.length);
    for (let k = 0; k < occA2.length; k++) {
      occCm2[k] = occA2[k] * 1e16;
    }

    const newNA3 = computeDensityA3(eigenvectors, occA2, nNodes);
    phi = poisson.solve(newNA3, phiLeft, phiRight);

    const newVHartree = new Float64Array(nNodes);
    const newPotential = new Float64Array(nNodes);
    const newDensityCm3 = new Float64Array(nNodes);
    for (let i = 0; i < nNodes; i++) {
      newVHartree[i] = -phi[i];
      newPotential[i] = newVHartree[i] + bandOffset[i];
      newDensityCm3[i] = newNA3[i] * CONSTANTS.ANGSTROM3_TO_CM3;
    }

    vError = linfError(newVHartree, vHartree);
    nError = relL2Error(newNA3, nA3);

    history.push({
      iter,
      vError,
      nError,
      ...makeSnapshotExtras(
        newPotential,
        newDensityCm3,
        phi,
        eigenvalues,
        eigenvectors,
        occCm2
      ),
    });

    if (vError < tol && nError < tol) {
      converged = true;
      vHartree = newVHartree;
      nA3 = newNA3;
      densityCm3 = newDensityCm3;
      // Polish eigenstates on the final converged potential so H*psi = E*M*psi holds to <1e-13
      ({ eigenvalues, eigenvectors } = schrodinger.solve(vHartree, {
        maxStates,
        energyCutoff,
        maxCap: 24,
      }));
      const finalOccA2 = computeOccupationsA2(
        eigenvalues,
        fermiEnergy,
        temperature,
        CONSTANTS.M_EFF_DOS
      );
      occCm2 = new Float64Array(finalOccA2.length);
      for (let k = 0; k < finalOccA2.length; k++) {
        occCm2[k] = finalOccA2[k] * 1e16;
      }
      break;
    }

    vHartree = mixer(vHartree, newVHartree);
    nA3 = newNA3;
    densityCm3 = newDensityCm3;
  }

  const potential = new Float64Array(nNodes);
  let peakDensityCm3 = 0;
  for (let i = 0; i < nNodes; i++) {
    potential[i] = vHartree[i] + bandOffset[i];
    if (densityCm3[i] > peakDensityCm3) peakDensityCm3 = densityCm3[i];
  }

  let sheetDensityCm2 = 0;
  for (let k = 0; k < occCm2.length; k++) {
    sheetDensityCm2 += occCm2[k];
  }

  return {
    x,
    bandOffset,
    potential,
    phi,
    densityCm3,
    ndCm3,
    eigenvalues,
    eigenvectors,
    occupationsCm2: occCm2,
    sheetDensityCm2,
    peakDensityCm3,
    converged,
    iterations,
    vError,
    nError,
    elapsedMs: performance.now() - tStart,
    exactEigenvalues,
    layers,
    history,
  };
}
