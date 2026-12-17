/**
 * Linked Dual HiDPI Canvas Renderer for 1D Self-Consistent Schrödinger–Poisson Lab.
 * Exports Plot1DController and drawConvergenceSparkline.
 */

const PAD_LEFT = 72;
const PAD_RIGHT = 64;

const FONT_MONO = 'ui-monospace, "Courier New", Consolas, monospace';
const FONT_SANS = 'Tahoma, Arial, sans-serif';

function getPalette(isDark) {
  if (isDark) {
    return {
      bg: '#201e1b',
      sparkBg: '#282521',
      text: '#ece7df',
      textMuted: '#989083',
      grid: 'rgba(236, 231, 223, 0.08)',
      axis: '#5c564d',
      algaasFill: 'rgba(224, 90, 84, 0.07)',
      gaasFill: 'rgba(255, 255, 255, 0.0)',
      layerBorder: '#3e3a34',
      vCurve: '#e05a54',
      ecCurve: 'rgba(236, 231, 223, 0.42)',
      efLine: '#e59838',
      efPillBg: '#e05a54',
      efPillText: '#ffffff',
      nCurve: '#4db6a4',
      nFill: 'rgba(77, 182, 164, 0.16)',
      ndCurve: 'rgba(236, 231, 223, 0.50)',
      phiCurve: '#e59838',
      crosshair: 'rgba(224, 90, 84, 0.38)',
      modeColors: ['#4db6a4', '#e05a54', '#e59838', '#7aa2d4', '#8fb569', '#f08a7e', '#6ec4b4', '#e8b95a'],
    };
  }
  return {
    bg: '#ffffff',
    sparkBg: '#faf9f6',
    text: '#222222',
    textMuted: '#666666',
    grid: 'rgba(124, 119, 110, 0.14)',
    axis: '#7c776e',
    algaasFill: 'rgba(128, 0, 0, 0.045)',
    gaasFill: 'rgba(255, 255, 255, 0.0)',
    layerBorder: '#d4cfc7',
    vCurve: '#800000',
    ecCurve: 'rgba(102, 102, 102, 0.55)',
    efLine: '#b85000',
    efPillBg: '#800000',
    efPillText: '#ffffff',
    nCurve: '#1b5e54',
    nFill: 'rgba(27, 94, 84, 0.14)',
    ndCurve: '#666666',
    phiCurve: '#b85000',
    crosshair: 'rgba(128, 0, 0, 0.32)',
    modeColors: ['#1b5e54', '#800000', '#b85000', '#2b4c7e', '#4d6b2a', '#9e2a2b', '#3a6b6c', '#a46312'],
  };
}

export function getModeColor(index, isDark) {
  const pal = getPalette(isDark);
  return pal.modeColors[index % pal.modeColors.length];
}

function niceTicks(min, max, targetCount = 5) {
  const span = max - min;
  if (!(span > 0) || !Number.isFinite(span)) return [min];
  const rawStep = span / Math.max(1, targetCount);
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  let step = mag;
  if (norm > 5) step = 10 * mag;
  else if (norm > 2) step = 5 * mag;
  else if (norm > 1) step = 2 * mag;

  const start = Math.ceil(min / step) * step;
  const ticks = [];
  for (let v = start; v <= max + step * 1e-6; v += step) {
    ticks.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  }
  return ticks;
}

function formatSciShort(val) {
  if (val === 0) return '0';
  const abs = Math.abs(val);
  if (abs >= 1e3 || abs < 1e-2) {
    const exp = Math.floor(Math.log10(abs));
    const mant = val / Math.pow(10, exp);
    return `${mant.toFixed(1)}e${exp}`;
  }
  return val.toFixed(2);
}

function hexToRgba(hex, alpha) {
  if (!hex.startsWith('#')) return hex;
  const raw = hex.slice(1);
  const n = parseInt(raw, 16);
  const r = (n >> 16) & 255;
  const g = (n >> 8) & 255;
  const b = n & 255;
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

export class Plot1DController {
  constructor({
    bandCanvas,
    densityCanvas,
    onFermiDrag,
    onHover,
    onModeSelect,
  }) {
    this.bandCanvas = bandCanvas;
    this.densityCanvas = densityCanvas;
    this.onFermiDrag = onFermiDrag || (() => {});
    this.onHover = onHover || (() => {});
    this.onModeSelect = onModeSelect || (() => {});

    this.state = null;
    this.options = {
      fermiEnergy: 0.10,
      signedPsi: false,
      logDensity: false,
      showPhi: true,
      selectedMode: null,
      hoveredMode: null,
      isDark: false,
    };

    this.hoverX = null;
    this.isDraggingEf = false;
    this._bandLayout = null;
    this._densityLayout = null;

    this._setupCanvases();
    this._bindEvents();
  }

  _setupCanvases() {
    this._resizeObserver = new ResizeObserver(() => {
      this.render();
    });
    if (this.bandCanvas.parentElement) {
      this._resizeObserver.observe(this.bandCanvas.parentElement);
    }
    if (this.densityCanvas.parentElement) {
      this._resizeObserver.observe(this.densityCanvas.parentElement);
    }
  }

  _bindEvents() {
    const getCanvasPos = (canvas, evt) => {
      const rect = canvas.getBoundingClientRect();
      return {
        px: evt.clientX - rect.left,
        py: evt.clientY - rect.top,
        width: rect.width,
        height: rect.height,
      };
    };

    const pxToWorldX = (px, layout) => {
      if (!layout || layout.plotW <= 0) return null;
      const frac = (px - layout.left) / layout.plotW;
      if (frac < 0 || frac > 1) return null;
      return layout.xMin + frac * (layout.xMax - layout.xMin);
    };

    this.bandCanvas.addEventListener('pointerdown', (evt) => {
      if (!this._bandLayout) return;
      const { px, py } = getCanvasPos(this.bandCanvas, evt);
      const efY = this._bandLayout.eToY(this.options.fermiEnergy);
      if (Math.abs(py - efY) <= 10 && px >= this._bandLayout.left - 4 && px <= this._bandLayout.right + 56) {
        this.isDraggingEf = true;
        this.bandCanvas.setPointerCapture(evt.pointerId);
        this.bandCanvas.style.cursor = 'ns-resize';
        evt.preventDefault();
      }
    });

    this.bandCanvas.addEventListener('pointermove', (evt) => {
      if (!this._bandLayout || !this.state) return;
      const { px, py } = getCanvasPos(this.bandCanvas, evt);
      if (this.isDraggingEf) {
        const rawEf = this._bandLayout.yToE(py);
        const clamped = Math.max(-0.05, Math.min(0.25, rawEf));
        this.options.fermiEnergy = clamped;
        this.onFermiDrag(clamped);
        return;
      }

      const efY = this._bandLayout.eToY(this.options.fermiEnergy);
      if (Math.abs(py - efY) <= 9 && px >= this._bandLayout.left && px <= this._bandLayout.right + 56) {
        this.bandCanvas.style.cursor = 'ns-resize';
      } else {
        this.bandCanvas.style.cursor = 'crosshair';
      }

      const wx = pxToWorldX(px, this._bandLayout);
      if (wx !== null) {
        this.hoverX = wx;
        this._emitHover(wx);
        this.render();
      } else if (this.hoverX !== null) {
        this.hoverX = null;
        this._emitHover(null);
        this.render();
      }
    });

    const endDrag = (evt) => {
      if (this.isDraggingEf) {
        this.isDraggingEf = false;
        try { this.bandCanvas.releasePointerCapture(evt.pointerId); } catch (_) {}
        this.bandCanvas.style.cursor = 'crosshair';
      }
    };
    this.bandCanvas.addEventListener('pointerup', endDrag);
    this.bandCanvas.addEventListener('pointercancel', endDrag);

    this.bandCanvas.addEventListener('pointerleave', () => {
      if (!this.isDraggingEf && this.hoverX !== null) {
        this.hoverX = null;
        this._emitHover(null);
        this.render();
      }
    });

    this.densityCanvas.addEventListener('pointermove', (evt) => {
      if (!this._densityLayout || !this.state) return;
      const { px } = getCanvasPos(this.densityCanvas, evt);
      this.densityCanvas.style.cursor = 'crosshair';
      const wx = pxToWorldX(px, this._densityLayout);
      if (wx !== null) {
        this.hoverX = wx;
        this._emitHover(wx);
        this.render();
      } else if (this.hoverX !== null) {
        this.hoverX = null;
        this._emitHover(null);
        this.render();
      }
    });

    this.densityCanvas.addEventListener('pointerleave', () => {
      if (this.hoverX !== null) {
        this.hoverX = null;
        this._emitHover(null);
        this.render();
      }
    });
  }

  _emitHover(wx) {
    if (wx === null || !this.state || !this.state.x || this.state.x.length === 0) {
      this.onHover(null);
      return;
    }
    const x = this.state.x;
    let idx = 0;
    let bestDist = Math.abs(x[0] - wx);
    for (let i = 1; i < x.length; i++) {
      const d = Math.abs(x[i] - wx);
      if (d < bestDist) {
        bestDist = d;
        idx = i;
      }
    }
    const xPos = x[idx];
    let layerName = '';
    if (this.state.layers) {
      let acc = 0;
      for (const l of this.state.layers) {
        acc += l.thickness;
        if (xPos <= acc + 1e-6) {
          layerName = l.name || l.material;
          break;
        }
      }
    }
    this.onHover({
      x: xPos,
      layerName,
      V: this.state.potential[idx],
      phi: this.state.phi ? this.state.phi[idx] : 0,
      n: this.state.densityCm3[idx],
      nd: this.state.ndCm3 ? this.state.ndCm3[idx] : 0,
    });
  }

  setData(state, options = {}) {
    this.state = state;
    Object.assign(this.options, options);
    this.render();
  }

  setOptions(options = {}) {
    Object.assign(this.options, options);
    this.render();
  }

  _prepareHiDPI(canvas) {
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(100, Math.round(rect.width));
    const h = Math.max(80, Math.round(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    const targetW = Math.round(w * dpr);
    const targetH = Math.round(h * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  render() {
    if (!this.state || !this.state.x || this.state.x.length === 0) return;
    const pal = getPalette(this.options.isDark);
    this._renderBandCanvas(pal);
    this._renderDensityCanvas(pal);
  }

  _drawLayerRegions(ctx, layers, xToPx, top, plotH, pal, showTopLabels) {
    if (!layers || layers.length === 0) return;
    let xStart = 0;
    ctx.save();
    for (let i = 0; i < layers.length; i++) {
      const layer = layers[i];
      const xEnd = xStart + layer.thickness;
      const px0 = xToPx(xStart);
      const px1 = xToPx(xEnd);
      const w = px1 - px0;
      const isAlGaAs = (layer.material || '').toLowerCase().includes('algaas') || (layer.bandOffset || 0) > 0.01;
      ctx.fillStyle = isAlGaAs ? pal.algaasFill : pal.gaasFill;
      if (isAlGaAs) {
        ctx.fillRect(px0, top, w, plotH);
      }
      if (i > 0) {
        ctx.strokeStyle = pal.layerBorder;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(px0, top);
        ctx.lineTo(px0, top + plotH);
        ctx.stroke();
      }
      if (showTopLabels) {
        const shortLabel = isAlGaAs ? 'AlGaAs' : 'GaAs';
        ctx.font = `600 10px ${FONT_MONO}`;
        if (w >= ctx.measureText(shortLabel).width + 8) {
          ctx.fillStyle = pal.textMuted;
          ctx.textAlign = 'center';
          ctx.textBaseline = 'top';
          ctx.fillText(shortLabel, px0 + w / 2, top + 5);
        }
      }
      xStart = xEnd;
    }
    ctx.restore();
  }

  _renderBandCanvas(pal) {
    const { ctx, w, h } = this._prepareHiDPI(this.bandCanvas);
    const { x, bandOffset, potential, eigenvalues, eigenvectors, occupationsCm2, layers } = this.state;

    const padTop = 26;
    const padBottom = 26;
    const left = PAD_LEFT;
    const right = w - PAD_RIGHT;
    const plotW = Math.max(40, right - left);
    const plotH = Math.max(40, h - padTop - padBottom);

    const xMin = x[0];
    const xMax = x[x.length - 1];
    const xToPx = (xv) => left + ((xv - xMin) / (xMax - xMin || 1)) * plotW;

    // Energy bounds
    let eMin = Math.min(this.options.fermiEnergy, 0);
    let eMax = Math.max(this.options.fermiEnergy, 0.25);
    for (let i = 0; i < potential.length; i++) {
      if (potential[i] < eMin) eMin = potential[i];
      if (potential[i] > eMax) eMax = potential[i];
      if (bandOffset && bandOffset[i] > eMax) eMax = bandOffset[i];
    }
    if (eigenvalues && eigenvalues.length > 0) {
      for (let k = 0; k < Math.min(eigenvalues.length, 6); k++) {
        if (eigenvalues[k] < eMin) eMin = eigenvalues[k];
        if (eigenvalues[k] + 0.04 > eMax) eMax = eigenvalues[k] + 0.04;
      }
    }
    const ePad = Math.max(0.03, (eMax - eMin) * 0.12);
    eMin -= ePad * 0.6;
    eMax += ePad * 0.9;

    const eToY = (ev) => padTop + (1 - (ev - eMin) / (eMax - eMin || 1)) * plotH;
    const yToE = (py) => eMin + (1 - (py - padTop) / plotH) * (eMax - eMin);
    this._bandLayout = { left, right, plotW, plotH, padTop, xMin, xMax, eMin, eMax, xToPx, eToY, yToE };

    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, w, h);

    // Layer background bands
    this._drawLayerRegions(ctx, layers, xToPx, padTop, plotH, pal, true);

    // Grid & Y ticks
    const yTicks = niceTicks(eMin, eMax, 5);
    ctx.font = `10.5px ${FONT_MONO}`;
    for (const tv of yTicks) {
      const py = eToY(tv);
      if (py < padTop - 2 || py > padTop + plotH + 2) continue;
      ctx.strokeStyle = pal.grid;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(left, py);
      ctx.lineTo(right, py);
      ctx.stroke();

      ctx.fillStyle = pal.textMuted;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(tv.toFixed(2), left - 8, py);
    }

    // Y-axis title
    ctx.save();
    ctx.translate(14, padTop + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = pal.textMuted;
    ctx.font = `600 10.5px ${FONT_SANS}`;
    ctx.textAlign = 'center';
    ctx.fillText('Energy (eV)', 0, 0);
    ctx.restore();

    // Bare band offset ΔEc(x)
    if (bandOffset && bandOffset.length === x.length) {
      ctx.save();
      ctx.strokeStyle = pal.ecCurve;
      ctx.lineWidth = 1.25;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      for (let i = 0; i < x.length; i++) {
        const px = xToPx(x[i]);
        const py = eToY(bandOffset[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    }

    // Quantized wavefunctions |psi_k(x)|^2 or signed psi_k(x)
    const numShow = Math.min(eigenvalues ? eigenvalues.length : 0, eigenvectors ? eigenvectors.length : 0, 6);
    const maxOcc = occupationsCm2 && occupationsCm2.length > 0
      ? Math.max(1e9, ...occupationsCm2.slice(0, numShow))
      : 1e12;
    const highlightIdx = this.options.hoveredMode ?? this.options.selectedMode;

    // Determine sensible energy amplitude scale for modes
    const eSpan = eMax - eMin;
    const ampEnergy = Math.min(0.085, Math.max(0.032, eSpan * 0.14));

    ctx.save();
    ctx.beginPath();
    ctx.rect(left, padTop, plotW, plotH);
    ctx.clip();

    // Draw higher states first so ground state sits cleanly on top
    const labelPlacements = [];
    for (let k = numShow - 1; k >= 0; k--) {
      const Ek = eigenvalues[k];
      const psi = eigenvectors[k];
      if (!psi || psi.length !== x.length) continue;

      const isHighlighted = highlightIdx === k;
      const isDimmed = highlightIdx !== null && highlightIdx !== k;
      const occ = occupationsCm2 ? (occupationsCm2[k] || 0) : 0;
      const occWeight = Math.min(1, Math.max(0.12, occ / maxOcc));
      const color = getModeColor(k, this.options.isDark);
      const baseY = eToY(Ek);

      // Find peak for normalization
      let maxAbs = 0;
      let maxSq = 0;
      for (let i = 0; i < psi.length; i++) {
        const a = Math.abs(psi[i]);
        if (a > maxAbs) maxAbs = a;
        const sq = a * a;
        if (sq > maxSq) maxSq = sq;
      }

      // Baseline Ek
      ctx.strokeStyle = hexToRgba(color, isDimmed ? 0.18 : 0.42);
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.moveTo(left, baseY);
      ctx.lineTo(right, baseY);
      ctx.stroke();
      ctx.setLineDash([]);

      if (maxSq <= 0) continue;

      const fillAlpha = isDimmed ? 0.04 : (isHighlighted ? 0.34 : 0.10 + 0.20 * occWeight);
      const strokeAlpha = isDimmed ? 0.25 : (isHighlighted ? 1.0 : 0.65 + 0.3 * occWeight);

      ctx.beginPath();
      ctx.moveTo(xToPx(x[0]), baseY);
      for (let i = 0; i < x.length; i++) {
        const val = this.options.signedPsi
          ? (psi[i] / (maxAbs || 1)) * ampEnergy * 0.85
          : ((psi[i] * psi[i]) / maxSq) * ampEnergy;
        ctx.lineTo(xToPx(x[i]), eToY(Ek + val));
      }
      ctx.lineTo(xToPx(x[x.length - 1]), baseY);
      ctx.closePath();
      ctx.fillStyle = hexToRgba(color, fillAlpha);
      ctx.fill();

      ctx.beginPath();
      for (let i = 0; i < x.length; i++) {
        const val = this.options.signedPsi
          ? (psi[i] / (maxAbs || 1)) * ampEnergy * 0.85
          : ((psi[i] * psi[i]) / maxSq) * ampEnergy;
        const px = xToPx(x[i]);
        const py = eToY(Ek + val);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = hexToRgba(color, strokeAlpha);
      ctx.lineWidth = isHighlighted ? 2.2 : 1.4;
      ctx.stroke();

      // Label E_k cleanly on left inside margin without colliding
      if (!isDimmed && (k < 3 || isHighlighted)) {
        const collides = labelPlacements.some((ly) => Math.abs(ly - baseY) < 12);
        if (!collides || isHighlighted) {
          labelPlacements.push(baseY);
          ctx.fillStyle = color;
          ctx.font = `600 10px ${FONT_MONO}`;
          ctx.textAlign = 'left';
          ctx.textBaseline = 'bottom';
          ctx.fillText(`E${k}`, left + 6, baseY - 2);
        }
      }
    }

    // Self-consistent V(x) solid curve
    ctx.strokeStyle = pal.vCurve;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    for (let i = 0; i < x.length; i++) {
      const px = xToPx(x[i]);
      const py = eToY(potential[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();

    ctx.restore();

    // Fermi Level EF horizontal draggable line
    const efY = Math.max(padTop + 4, Math.min(padTop + plotH - 4, eToY(this.options.fermiEnergy)));
    ctx.save();
    ctx.strokeStyle = pal.efLine;
    ctx.lineWidth = 1.6;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(left, efY);
    ctx.lineTo(right, efY);
    ctx.stroke();
    ctx.setLineDash([]);

    // EF drag handle tag in right margin (sharp archival rectangle)
    const tagW = 56;
    const tagH = 18;
    const tagX = right + 4;
    const tagY = efY - tagH / 2;
    ctx.fillStyle = pal.efPillBg;
    ctx.fillRect(tagX, tagY, tagW, tagH);
    ctx.fillStyle = pal.efPillText;
    ctx.font = `600 9.5px ${FONT_MONO}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(`EF ${this.options.fermiEnergy.toFixed(2)}`, tagX + tagW / 2, efY + 0.5);
    ctx.restore();

    // Plot border
    ctx.strokeStyle = pal.axis;
    ctx.lineWidth = 1;
    ctx.strokeRect(left, padTop, plotW, plotH);

    // Crosshair on top canvas
    if (this.hoverX !== null) {
      const hx = xToPx(this.hoverX);
      ctx.save();
      ctx.strokeStyle = pal.crosshair;
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(hx, padTop);
      ctx.lineTo(hx, padTop + plotH);
      ctx.stroke();
      ctx.restore();
    }
  }

  _renderDensityCanvas(pal) {
    const { ctx, w, h } = this._prepareHiDPI(this.densityCanvas);
    const { x, densityCm3, ndCm3, phi, layers } = this.state;

    const padTop = 14;
    const padBottom = 30;
    const left = PAD_LEFT;
    const right = w - PAD_RIGHT;
    const plotW = Math.max(40, right - left);
    const plotH = Math.max(40, h - padTop - padBottom);

    const xMin = x[0];
    const xMax = x[x.length - 1];
    const xToPx = (xv) => left + ((xv - xMin) / (xMax - xMin || 1)) * plotW;

    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, w, h);

    // Layer background bands (no top labels on bottom plot)
    this._drawLayerRegions(ctx, layers, xToPx, padTop, plotH, pal, false);

    const isLog = this.options.logDensity;
    let yMin = 0;
    let yMax = 1e18;

    if (isLog) {
      yMin = 13;
      yMax = 19;
      for (let i = 0; i < densityCm3.length; i++) {
        if (densityCm3[i] > 1) {
          const lg = Math.log10(densityCm3[i]);
          if (lg + 0.5 > yMax) yMax = Math.ceil(lg + 0.5);
        }
        if (ndCm3 && ndCm3[i] > 1) {
          const lg = Math.log10(ndCm3[i]);
          if (lg + 0.5 > yMax) yMax = Math.ceil(lg + 0.5);
        }
      }
    } else {
      let peak = 1e17;
      for (let i = 0; i < densityCm3.length; i++) {
        if (densityCm3[i] > peak) peak = densityCm3[i];
        if (ndCm3 && ndCm3[i] > peak) peak = ndCm3[i];
      }
      yMin = 0;
      yMax = peak * 1.15;
    }

    const valToY = (val) => {
      if (isLog) {
        const lg = val > 1e12 ? Math.log10(val) : yMin;
        const clamped = Math.max(yMin, Math.min(yMax, lg));
        return padTop + (1 - (clamped - yMin) / (yMax - yMin || 1)) * plotH;
      }
      return padTop + (1 - (val - yMin) / (yMax - yMin || 1)) * plotH;
    };

    this._densityLayout = { left, right, plotW, plotH, padTop, xMin, xMax, xToPx };

    // Y grid & left axis ticks
    const yTicks = isLog ? niceTicks(yMin, yMax, 4) : niceTicks(yMin, yMax, 4);
    ctx.font = `10px ${FONT_MONO}`;
    for (const tv of yTicks) {
      const py = isLog
        ? padTop + (1 - (tv - yMin) / (yMax - yMin || 1)) * plotH
        : valToY(tv);
      if (py < padTop - 2 || py > padTop + plotH + 2) continue;
      ctx.strokeStyle = pal.grid;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(left, py);
      ctx.lineTo(right, py);
      ctx.stroke();

      ctx.fillStyle = pal.textMuted;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(isLog ? `1e${Math.round(tv)}` : formatSciShort(tv), left - 8, py);
    }

    // X ticks
    const xTicks = niceTicks(xMin, xMax, 6);
    for (const tx of xTicks) {
      const px = xToPx(tx);
      ctx.strokeStyle = pal.grid;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(px, padTop);
      ctx.lineTo(px, padTop + plotH);
      ctx.stroke();

      ctx.fillStyle = pal.textMuted;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(`${Math.round(tx)}`, px, padTop + plotH + 5);
    }

    // Axis titles
    ctx.fillStyle = pal.textMuted;
    ctx.font = `600 10.5px ${FONT_SANS}`;
    ctx.textAlign = 'center';
    ctx.fillText('Position x (Å)', left + plotW / 2, h - 12);

    ctx.save();
    ctx.translate(14, padTop + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(isLog ? 'log n (cm⁻³)' : 'Density (cm⁻³)', 0, 0);
    ctx.restore();

    // Clip curves inside plot
    ctx.save();
    ctx.beginPath();
    ctx.rect(left, padTop, plotW, plotH);
    ctx.clip();

    // N_D(x) doping step curve
    if (ndCm3 && ndCm3.length === x.length) {
      ctx.strokeStyle = pal.ndCurve;
      ctx.lineWidth = 1.3;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      for (let i = 0; i < x.length; i++) {
        const px = xToPx(x[i]);
        const py = valToY(ndCm3[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // n(x) fill + stroke
    const baseLineY = padTop + plotH;
    ctx.beginPath();
    ctx.moveTo(xToPx(x[0]), baseLineY);
    for (let i = 0; i < x.length; i++) {
      ctx.lineTo(xToPx(x[i]), valToY(densityCm3[i]));
    }
    ctx.lineTo(xToPx(x[x.length - 1]), baseLineY);
    ctx.closePath();
    ctx.fillStyle = pal.nFill;
    ctx.fill();

    ctx.beginPath();
    for (let i = 0; i < x.length; i++) {
      const px = xToPx(x[i]);
      const py = valToY(densityCm3[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = pal.nCurve;
    ctx.lineWidth = 2.1;
    ctx.stroke();

    // Optional phi(x) right-axis overlay
    let phiMin = -0.05;
    let phiMax = 0.05;
    if (this.options.showPhi && phi && phi.length === x.length) {
      phiMin = Math.min(...phi);
      phiMax = Math.max(...phi);
      if (phiMax - phiMin < 1e-4) {
        phiMin -= 0.05;
        phiMax += 0.05;
      } else {
        const p = (phiMax - phiMin) * 0.12;
        phiMin -= p;
        phiMax += p;
      }
      const phiToY = (pv) => padTop + (1 - (pv - phiMin) / (phiMax - phiMin)) * plotH;
      ctx.strokeStyle = pal.phiCurve;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      for (let i = 0; i < x.length; i++) {
        const px = xToPx(x[i]);
        const py = phiToY(phi[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }

    ctx.restore();

    // Right axis ticks for phi(x)
    if (this.options.showPhi && phi && phi.length === x.length) {
      const phiToY = (pv) => padTop + (1 - (pv - phiMin) / (phiMax - phiMin)) * plotH;
      const pTicks = niceTicks(phiMin, phiMax, 3);
      ctx.fillStyle = pal.phiCurve;
      ctx.font = `10px ${FONT_MONO}`;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      for (const pv of pTicks) {
        const py = phiToY(pv);
        if (py < padTop + 4 || py > padTop + plotH - 4) continue;
        ctx.fillText(`${pv.toFixed(2)}V`, right + 6, py);
      }
      ctx.save();
      ctx.translate(w - 11, padTop + plotH / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillStyle = pal.phiCurve;
      ctx.font = `600 10px ${FONT_SANS}`;
      ctx.textAlign = 'center';
      ctx.fillText('φ (V)', 0, 0);
      ctx.restore();
    }

    // Plot border
    ctx.strokeStyle = pal.axis;
    ctx.lineWidth = 1;
    ctx.strokeRect(left, padTop, plotW, plotH);

    // Crosshair
    if (this.hoverX !== null) {
      const hx = xToPx(this.hoverX);
      ctx.save();
      ctx.strokeStyle = pal.crosshair;
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(hx, padTop);
      ctx.lineTo(hx, padTop + plotH);
      ctx.stroke();
      ctx.restore();
    }
  }
}

export function drawConvergenceSparkline(canvas, history, activeIdx, isDark) {
  if (!canvas) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  const w = canvas.clientWidth || 176;
  const h = canvas.clientHeight || 38;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const pal = getPalette(isDark);
  ctx.fillStyle = pal.sparkBg;
  ctx.fillRect(0, 0, w, h);

  if (!history || history.length === 0) return;

  const pad = 4;
  const pw = w - pad * 2;
  const ph = h - pad * 2;

  const minLog = -7;
  const maxLog = 0.5;
  const toLogY = (err) => {
    const lg = err > 0 ? Math.log10(err) : minLog;
    const clamped = Math.max(minLog, Math.min(maxLog, lg));
    return pad + (1 - (clamped - minLog) / (maxLog - minLog)) * ph;
  };
  const toX = (i) => {
    if (history.length <= 1) return pad + pw / 2;
    return pad + (i / (history.length - 1)) * pw;
  };

  // Target 1e-4 reference line
  const tolY = toLogY(1e-4);
  ctx.strokeStyle = pal.grid;
  ctx.lineWidth = 1;
  ctx.setLineDash([2, 2]);
  ctx.beginPath();
  ctx.moveTo(pad, tolY);
  ctx.lineTo(w - pad, tolY);
  ctx.stroke();
  ctx.setLineDash([]);

  // vError curve
  ctx.strokeStyle = pal.vCurve;
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  history.forEach((pt, idx) => {
    const x = toX(idx);
    const y = toLogY(pt.vError ?? 1);
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // nError curve
  ctx.strokeStyle = pal.nCurve;
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  history.forEach((pt, idx) => {
    const x = toX(idx);
    const y = toLogY(pt.nError ?? 1);
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Active iteration marker
  const clampedIdx = Math.max(0, Math.min(history.length - 1, activeIdx));
  const ax = toX(clampedIdx);
  ctx.strokeStyle = pal.efLine;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(ax, 2);
  ctx.lineTo(ax, h - 2);
  ctx.stroke();

  const cur = history[clampedIdx];
  ctx.fillStyle = pal.vCurve;
  ctx.beginPath();
  ctx.arc(ax, toLogY(cur.vError ?? 1), 2.5, 0, Math.PI * 2);
  ctx.fill();
}
