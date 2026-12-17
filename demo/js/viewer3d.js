/**
 * 2D & 3D Nanostructures Explorer (Pure Canvas 2D Perspective + Bilinear Slicer).
 * Loads ./data/datasets.json and renders 3D quantum dot/wire/slab & 2D periodic sweep.
 */

const FONT_MONO = 'ui-monospace, "Courier New", Consolas, monospace';

// Warm archival non-purple scientific colormap: deep charcoal -> maroon -> vermilion -> ochre -> cream
const COLOR_STOPS = [
  [0.00, [28, 24, 22]],
  [0.30, [128, 0, 0]],
  [0.58, [200, 62, 43]],
  [0.82, [232, 156, 49]],
  [1.00, [250, 243, 215]],
];

function sampleColor(t) {
  const u = Math.max(0, Math.min(1, t));
  for (let i = 0; i < COLOR_STOPS.length - 1; i++) {
    const [t0, c0] = COLOR_STOPS[i];
    const [t1, c1] = COLOR_STOPS[i + 1];
    if (u >= t0 && u <= t1) {
      const f = (u - t0) / (t1 - t0 || 1);
      return [
        Math.round(c0[0] + f * (c1[0] - c0[0])),
        Math.round(c0[1] + f * (c1[1] - c0[1])),
        Math.round(c0[2] + f * (c1[2] - c0[2])),
      ];
    }
  }
  return COLOR_STOPS[COLOR_STOPS.length - 1][1];
}

function formatCompact(val, unit = '') {
  if (!Number.isFinite(val)) return '—';
  const abs = Math.abs(val);
  let s;
  if (abs === 0) s = '0';
  else if (abs >= 1e5 || abs < 1e-2) s = val.toExponential(2);
  else s = val.toFixed(3);
  return unit ? `${s} ${unit}` : s;
}

function getThemeColors(isDark) {
  return isDark
    ? {
        bg: '#201e1b',
        text: '#ece7df',
        muted: '#989083',
        boxEdge: 'rgba(92, 86, 77, 0.78)',
        boxEdgeBack: 'rgba(92, 86, 77, 0.28)',
        wellEdge: 'rgba(224, 90, 84, 0.78)',
        wellFill: 'rgba(224, 90, 84, 0.07)',
        sliceXY: '#4db6a4',
        sliceXZ: '#e05a54',
        sliceYZ: '#e59838',
        axis: '#5c564d',
        grid: 'rgba(236, 231, 223, 0.08)',
        curve: '#4db6a4',
        curveAlt: '#e05a54',
      }
    : {
        bg: '#ffffff',
        text: '#222222',
        muted: '#666666',
        boxEdge: 'rgba(124, 119, 110, 0.65)',
        boxEdgeBack: 'rgba(124, 119, 110, 0.22)',
        wellEdge: 'rgba(128, 0, 0, 0.72)',
        wellFill: 'rgba(128, 0, 0, 0.05)',
        sliceXY: '#1b5e54',
        sliceXZ: '#800000',
        sliceYZ: '#b85000',
        axis: '#7c776e',
        grid: 'rgba(124, 119, 110, 0.14)',
        curve: '#1b5e54',
        curveAlt: '#800000',
      };
}

export class Viewer3DController {
  constructor({ onBenchmarksLoaded }) {
    this.onBenchmarksLoaded = onBenchmarksLoaded || (() => {});
    this.data = null;
    this.isDark = false;
    this.activeStruct = 'dot';
    this.activeMode = 0;
    this.field3D = 'psi2';
    this.showWell = true;
    this.showSlices = true;
    this.autoOrbit = false;
    this._orbitRaf = null;

    this.yaw = -0.68;
    this.pitch = 0.44;
    this.zoom = 1.0;
    this.isDragging = false;
    this.lastPtr = null;

    this.sliceIdx = { x: 0, y: 0, z: 0 };

    // 2D state
    this.sweepIdx = 1;
    this.field2D = 'density';
    this.mode2D = 0;
    this.ySlice2D = 0;
    this.hover2D = null;

    this._cacheEls();
    this._bindEvents();
  }

  _cacheEls() {
    this.statusBanner = document.getElementById('datasets-status');
    this.structMeta = document.getElementById('struct-meta');
    this.structButtons = Array.from(document.querySelectorAll('[data-struct]'));
    this.panel3D = document.getElementById('panel-3d');
    this.panel2D = document.getElementById('panel-2d');

    this.select3DField = document.getElementById('select-3d-field');
    this.toggleWell = document.getElementById('toggle-3d-well');
    this.toggleSlices = document.getElementById('toggle-3d-slices');
    this.btnOrbit = document.getElementById('btn-3d-orbit');
    this.btnReset = document.getElementById('btn-3d-reset');

    this.canvas3D = document.getElementById('canvas-3d-orbit');
    this.canvasColorbar = document.getElementById('canvas-3d-colorbar');
    this.cbMin = document.getElementById('colorbar-3d-min');
    this.cbMax = document.getElementById('colorbar-3d-max');

    this.canvasXY = document.getElementById('canvas-slice-xy');
    this.canvasXZ = document.getElementById('canvas-slice-xz');
    this.canvasYZ = document.getElementById('canvas-slice-yz');
    this.sliderX = document.getElementById('slider-slice-x');
    this.sliderY = document.getElementById('slider-slice-y');
    this.sliderZ = document.getElementById('slider-slice-z');
    this.valSliceX = document.getElementById('val-slice-x');
    this.valSliceY = document.getElementById('val-slice-y');
    this.valSliceZ = document.getElementById('val-slice-z');

    this.eigenList3D = document.getElementById('eigenstate-list-3d');
    this.summary3D = document.getElementById('struct-summary-3d');

    // 2D els
    this.sweep2DWrap = document.getElementById('sweep-2d-buttons');
    this.select2DField = document.getElementById('select-2d-field');
    this.select2DMode = document.getElementById('select-2d-mode');
    this.canvas2DHeatmap = document.getElementById('canvas-2d-heatmap');
    this.canvas2DProfile = document.getElementById('canvas-2d-profile');
    this.slider2DY = document.getElementById('slider-2d-yslice');
    this.val2DY = document.getElementById('val-2d-yslice');
    this.readout2DHover = document.getElementById('readout-2d-hover');
    this.val2DProfilePeak = document.getElementById('val-2d-profile-peak');
    this.stats2DPanel = document.getElementById('stats-2d-panel');
    this.eigenModes2DList = document.getElementById('eigenmodes-2d-list');
  }

  _bindEvents() {
    this.structButtons.forEach((btn) => {
      btn.addEventListener('click', () => {
        this.selectStructure(btn.dataset.struct);
      });
    });

    this.select3DField?.addEventListener('change', () => {
      this.field3D = this.select3DField.value;
      this.render3D();
    });
    this.toggleWell?.addEventListener('change', () => {
      this.showWell = this.toggleWell.checked;
      this.renderOrbit3D();
    });
    this.toggleSlices?.addEventListener('change', () => {
      this.showSlices = this.toggleSlices.checked;
      this.renderOrbit3D();
    });
    this.btnOrbit?.addEventListener('click', () => {
      this.setAutoOrbit(!this.autoOrbit);
    });
    this.btnReset?.addEventListener('click', () => {
      this.yaw = -0.68;
      this.pitch = 0.44;
      this.zoom = 1.0;
      this.renderOrbit3D();
    });

    // Slice sliders
    this.sliderX?.addEventListener('input', () => {
      this.sliceIdx.x = Number(this.sliderX.value);
      this.render3D();
    });
    this.sliderY?.addEventListener('input', () => {
      this.sliceIdx.y = Number(this.sliderY.value);
      this.render3D();
    });
    this.sliderZ?.addEventListener('input', () => {
      this.sliceIdx.z = Number(this.sliderZ.value);
      this.render3D();
    });

    // Orbit pointer drag & wheel zoom
    if (this.canvas3D) {
      this.canvas3D.addEventListener('pointerdown', (e) => {
        this.isDragging = true;
        this.lastPtr = { x: e.clientX, y: e.clientY };
        this.canvas3D.setPointerCapture(e.pointerId);
        if (this.autoOrbit) this.setAutoOrbit(false);
      });
      this.canvas3D.addEventListener('pointermove', (e) => {
        if (!this.isDragging || !this.lastPtr) return;
        const dx = e.clientX - this.lastPtr.x;
        const dy = e.clientY - this.lastPtr.y;
        this.lastPtr = { x: e.clientX, y: e.clientY };
        this.yaw += dx * 0.008;
        this.pitch = Math.max(-1.45, Math.min(1.45, this.pitch + dy * 0.008));
        this.renderOrbit3D();
      });
      const endDrag = (e) => {
        if (this.isDragging) {
          this.isDragging = false;
          this.lastPtr = null;
          try { this.canvas3D.releasePointerCapture(e.pointerId); } catch (_) {}
        }
      };
      this.canvas3D.addEventListener('pointerup', endDrag);
      this.canvas3D.addEventListener('pointercancel', endDrag);

      this.canvas3D.addEventListener('wheel', (e) => {
        e.preventDefault();
        const factor = e.deltaY > 0 ? 0.92 : 1.08;
        this.zoom = Math.max(0.55, Math.min(2.4, this.zoom * factor));
        this.renderOrbit3D();
      }, { passive: false });
    }

    // 2D events
    this.select2DField?.addEventListener('change', () => {
      this.field2D = this.select2DField.value;
      if (this.select2DMode) {
        this.select2DMode.hidden = this.field2D !== 'psi2';
      }
      this.render2D();
    });
    this.select2DMode?.addEventListener('change', () => {
      this.mode2D = Number(this.select2DMode.value);
      this.render2D();
    });
    this.slider2DY?.addEventListener('input', () => {
      this.ySlice2D = Number(this.slider2DY.value);
      this.render2D();
    });

    if (this.canvas2DHeatmap) {
      this.canvas2DHeatmap.addEventListener('pointermove', (e) => {
        if (!this._layout2D || !this.data?.datasets_2d) return;
        const rect = this.canvas2DHeatmap.getBoundingClientRect();
        const px = e.clientX - rect.left;
        const py = e.clientY - rect.top;
        const { left, top, plotW, plotH, xMin, xMax, yMin, yMax } = this._layout2D;
        if (px < left || px > left + plotW || py < top || py > top + plotH) {
          this.hover2D = null;
          this.readout2DHover.textContent = 'Hover heatmap to inspect';
          return;
        }
        const xVal = xMin + ((px - left) / plotW) * (xMax - xMin);
        const yVal = yMin + (1 - (py - top) / plotH) * (yMax - yMin);
        const ds2 = this.data.datasets_2d;
        const [NX, NY] = ds2.shape;
        const ix = Math.max(0, Math.min(NX - 1, Math.round(((xVal - xMin) / (xMax - xMin)) * (NX - 1))));
        const iy = Math.max(0, Math.min(NY - 1, Math.round(((yVal - yMin) / (yMax - yMin)) * (NY - 1))));
        const sweep = ds2.sweeps[this.sweepIdx];
        const arr = this._get2DFieldArray(sweep);
        const val = arr[ix * NY + iy];
        const unit = this.field2D === 'density' ? 'cm⁻³' : this.field2D === 'potential' ? 'eV' : 'Å⁻²';
        this.readout2DHover.textContent = `x=${xVal.toFixed(0)} Å, y=${yVal.toFixed(0)} Å → ${formatCompact(val, unit)}`;
      });
      this.canvas2DHeatmap.addEventListener('pointerleave', () => {
        this.readout2DHover.textContent = 'Hover heatmap to inspect';
      });
    }

    // ResizeObserver for responsive redraw
    this._ro = new ResizeObserver(() => {
      if (!this.data) return;
      if (this.activeStruct === '2d') this.render2D();
      else this.render3D();
    });
    if (this.canvas3D?.parentElement) this._ro.observe(this.canvas3D.parentElement);
    if (this.canvas2DHeatmap?.parentElement) this._ro.observe(this.canvas2DHeatmap.parentElement);
  }

  setTheme(isDark) {
    this.isDark = isDark;
    if (!this.data) return;
    if (this.activeStruct === '2d') this.render2D();
    else this.render3D();
  }

  setAutoOrbit(enabled) {
    this.autoOrbit = enabled;
    if (this.btnOrbit) {
      this.btnOrbit.setAttribute('aria-pressed', enabled ? 'true' : 'false');
      this.btnOrbit.textContent = enabled ? 'Pause Orbit' : 'Auto-Orbit';
    }
    if (this._orbitRaf) {
      cancelAnimationFrame(this._orbitRaf);
      this._orbitRaf = null;
    }
    if (enabled) {
      const tick = () => {
        if (!this.autoOrbit) return;
        this.yaw += 0.008;
        this.renderOrbit3D();
        this._orbitRaf = requestAnimationFrame(tick);
      };
      this._orbitRaf = requestAnimationFrame(tick);
    }
  }

  async load() {
    if (this.data) return this.data;
    try {
      const resp = await fetch('./data/datasets.json');
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      this.data = await resp.json();
      if (this.statusBanner) this.statusBanner.hidden = true;
      this._drawColorbar();
      this._init2DSweeps();
      this.selectStructure(this.activeStruct);
      this.onBenchmarksLoaded(this.data.benchmarks || []);
      return this.data;
    } catch (err) {
      const isFileProto = window.location.protocol === 'file:';
      if (this.statusBanner) {
        this.statusBanner.hidden = false;
        this.statusBanner.innerHTML = isFileProto
          ? '<strong>Local file access blocked by browser CORS:</strong> Serve the <code>demo/</code> directory over HTTP using <code>python3 -m http.server -d demo 8000</code> and open <code>http://localhost:8000</code> to load 2D &amp; 3D datasets.'
          : `<strong>Could not load precomputed datasets:</strong> ${err.message}. Verify <code>demo/data/datasets.json</code> exists and is served over HTTP.`;
      }
      if (this.structMeta) {
        this.structMeta.textContent = 'Precomputed 2D/3D datasets unavailable.';
      }
      return null;
    }
  }

  selectStructure(id) {
    this.activeStruct = id;
    this.structButtons.forEach((btn) => {
      btn.classList.toggle('is-active', btn.dataset.struct === id);
    });
    if (!this.data) return;

    if (id === '2d') {
      if (this.panel3D) this.panel3D.hidden = true;
      if (this.panel2D) this.panel2D.hidden = false;
      this.setAutoOrbit(false);
      const ds2 = this.data.datasets_2d;
      if (ds2) {
        const [NX, NY] = ds2.shape;
        this.ySlice2D = Math.floor(NY / 2);
        if (this.slider2DY) {
          this.slider2DY.min = '0';
          this.slider2DY.max = String(NY - 1);
          this.slider2DY.value = String(this.ySlice2D);
        }
        this.structMeta.textContent = `${ds2.subtitle} · Grid ${NX}×${NY} · T = ${ds2.temperature_k} K`;
      }
      this.render2D();
      return;
    }

    if (this.panel3D) this.panel3D.hidden = false;
    if (this.panel2D) this.panel2D.hidden = true;
    const ds = this._getCurrent3D();
    if (!ds) return;

    const [NX, NY, NZ] = ds.shape;
    // Initialize slice indices near well center
    this.sliceIdx = {
      x: this._nearestIdx(ds.x, ds.well_bounds ? 0.5 * (ds.well_bounds[0][0] + ds.well_bounds[0][1]) : ds.x[Math.floor(NX / 2)]),
      y: Math.floor(NY / 2),
      z: Math.floor(NZ / 2),
    };
    if (this.sliderX) { this.sliderX.max = String(NX - 1); this.sliderX.value = String(this.sliceIdx.x); }
    if (this.sliderY) { this.sliderY.max = String(NY - 1); this.sliderY.value = String(this.sliceIdx.y); }
    if (this.sliderZ) { this.sliderZ.max = String(NZ - 1); this.sliderZ.value = String(this.sliceIdx.z); }

    this.activeMode = 0;
    this.structMeta.textContent = `${ds.subtitle} · ${NX}×${NY}×${NZ} nodes · E_F = ${ds.fermi_energy_ev.toFixed(2)} eV · T = ${ds.temperature_k} K`;

    this._renderEigenList3D(ds);
    this._renderSummary3D(ds);
    this.render3D();
  }

  _nearestIdx(arr, target) {
    let best = 0;
    let dist = Math.abs(arr[0] - target);
    for (let i = 1; i < arr.length; i++) {
      const d = Math.abs(arr[i] - target);
      if (d < dist) { dist = d; best = i; }
    }
    return best;
  }

  _getCurrent3D() {
    if (!this.data?.datasets_3d) return null;
    return this.data.datasets_3d.find((d) => d.id === this.activeStruct) || this.data.datasets_3d[0];
  }

  _renderEigenList3D(ds) {
    if (!this.eigenList3D) return;
    const count = Math.min(ds.eigenvalues_ev.length, ds.psi2_modes.length);
    this.eigenList3D.innerHTML = '';
    for (let k = 0; k < count; k++) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.id = `btn-3d-mode-${k}`;
      btn.className = `eigenstate-btn${k === this.activeMode ? ' is-active' : ''}`;
      btn.setAttribute('role', 'option');
      btn.setAttribute('aria-selected', k === this.activeMode ? 'true' : 'false');

      const label = ds.degeneracy_labels?.[k] || `ψ${k}`;
      const ek = ds.eigenvalues_ev[k];
      btn.innerHTML = `
        <span class="eigen-left">
          <span>&psi;<sub>${k}</sub></span>
          <span class="degen-badge">${label}</span>
        </span>
        <span>${ek.toFixed(4)} eV</span>
      `;
      btn.addEventListener('click', () => {
        this.activeMode = k;
        this._renderEigenList3D(ds);
        this.render3D();
      });
      this.eigenList3D.appendChild(btn);
    }
  }

  _renderSummary3D(ds) {
    if (!this.summary3D) return;
    const [NX, NY, NZ] = ds.shape;
    const Lx = ds.x[NX - 1] - ds.x[0];
    const Ly = ds.y[NY - 1] - ds.y[0];
    const Lz = ds.z[NZ - 1] - ds.z[0];
    let nPeak = 0;
    for (let i = 0; i < ds.density_cm3.length; i++) {
      if (ds.density_cm3[i] > nPeak) nPeak = ds.density_cm3[i];
    }
    this.summary3D.innerHTML = `
      <dt>Confinement</dt><dd>${ds.confinement}</dd>
      <dt>Domain (Å)</dt><dd>${Lx.toFixed(0)} &times; ${Ly.toFixed(0)} &times; ${Lz.toFixed(0)}</dd>
      <dt>FEM Nodes</dt><dd>${(NX * NY * NZ).toLocaleString()}</dd>
      <dt>Iterations</dt><dd>${ds.iterations} (${ds.converged ? 'conv.' : 'max'})</dd>
      <dt>v_err (L&infin;)</dt><dd>${ds.v_err.toExponential(2)} eV</dd>
      <dt>Peak n(r)</dt><dd>${nPeak.toExponential(2)} cm&#8315;&sup3;</dd>
      <dt>Solve Time</dt><dd>${ds.solve_time_s.toFixed(2)} s</dd>
    `;
  }

  _get3DFieldArray(ds) {
    if (this.field3D === 'density') return ds.density_cm3;
    if (this.field3D === 'potential') return ds.potential_ev;
    return ds.psi2_modes[this.activeMode] || ds.psi2_modes[0];
  }

  _get3DFieldRange(ds, arr) {
    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < arr.length; i++) {
      if (arr[i] < min) min = arr[i];
      if (arr[i] > max) max = arr[i];
    }
    if (this.field3D !== 'potential') min = 0;
    if (max <= min) max = min + 1e-12;
    return { min, max };
  }

  _drawColorbar() {
    if (!this.canvasColorbar) return;
    const ctx = this.canvasColorbar.getContext('2d');
    const w = this.canvasColorbar.width;
    const h = this.canvasColorbar.height;
    const img = ctx.createImageData(w, h);
    for (let x = 0; x < w; x++) {
      const [r, g, b] = sampleColor(x / (w - 1));
      for (let y = 0; y < h; y++) {
        const idx = (y * w + x) * 4;
        img.data[idx] = r;
        img.data[idx + 1] = g;
        img.data[idx + 2] = b;
        img.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  render3D() {
    const ds = this._getCurrent3D();
    if (!ds) return;
    const arr = this._get3DFieldArray(ds);
    const range = this._get3DFieldRange(ds, arr);

    const unit = this.field3D === 'density' ? 'cm⁻³' : this.field3D === 'potential' ? 'eV' : 'Å⁻³';
    if (this.cbMin) this.cbMin.textContent = formatCompact(range.min);
    if (this.cbMax) this.cbMax.textContent = formatCompact(range.max, unit);

    if (this.valSliceX) this.valSliceX.textContent = `x = ${ds.x[this.sliceIdx.x].toFixed(0)} Å`;
    if (this.valSliceY) this.valSliceY.textContent = `y = ${ds.y[this.sliceIdx.y].toFixed(0)} Å`;
    if (this.valSliceZ) this.valSliceZ.textContent = `z = ${ds.z[this.sliceIdx.z].toFixed(0)} Å`;

    this.renderOrbit3D(ds, arr, range);
    this._renderSliceCanvases(ds, arr, range);
  }

  _prepareHiDPI(canvas, fallbackW = 300, fallbackH = 200) {
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(80, Math.round(rect.width || fallbackW));
    const h = Math.max(80, Math.round(rect.height || fallbackH));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const tw = Math.round(w * dpr);
    const th = Math.round(h * dpr);
    if (canvas.width !== tw || canvas.height !== th) {
      canvas.width = tw;
      canvas.height = th;
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  renderOrbit3D(dsArg, arrArg, rangeArg) {
    const ds = dsArg || this._getCurrent3D();
    if (!ds || !this.canvas3D) return;
    const arr = arrArg || this._get3DFieldArray(ds);
    const range = rangeArg || this._get3DFieldRange(ds, arr);

    const { ctx, w, h } = this._prepareHiDPI(this.canvas3D, 640, 440);
    const tc = getThemeColors(this.isDark);
    ctx.fillStyle = tc.bg;
    ctx.fillRect(0, 0, w, h);

    const [NX, NY, NZ] = ds.shape;
    const x0 = ds.x[0], x1 = ds.x[NX - 1];
    const y0 = ds.y[0], y1 = ds.y[NY - 1];
    const z0 = ds.z[0], z1 = ds.z[NZ - 1];
    const Lx = x1 - x0 || 1;
    const Ly = y1 - y0 || 1;
    const Lz = z1 - z0 || 1;
    const maxL = Math.max(Lx, Ly, Lz);

    // Keep slab elongated along X while keeping transverse faces readable
    const sx = Math.max(0.65, Lx / maxL);
    const sy = Math.max(0.65, Ly / maxL);
    const sz = Math.max(0.65, Lz / maxL);

    const toNorm = (wx, wy, wz) => [
      (((wx - x0) / Lx) - 0.5) * 2 * sx,
      (((wy - y0) / Ly) - 0.5) * 2 * sy,
      (((wz - z0) / Lz) - 0.5) * 2 * sz,
    ];

    const cy = Math.cos(this.yaw), syaw = Math.sin(this.yaw);
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const scalePx = Math.min(w, h) * 0.27 * this.zoom;
    const camDist = 4.6;

    const project = (p) => {
      const [px, py, pz] = p;
      // Rotate around Y (yaw) then X (pitch) — map Z-up aesthetics cleanly
      const x1r = px * cy - py * syaw;
      const y1r = px * syaw + py * cy;
      const z1r = pz;
      const y2r = y1r * cp - z1r * sp;
      const z2r = y1r * sp + z1r * cp;
      const persp = camDist / (camDist - y2r);
      return {
        sx: w / 2 + x1r * persp * scalePx,
        sy: h / 2 - z2r * persp * scalePx,
        depth: y2r,
        persp,
      };
    };

    const drawBox = (bounds, strokeColor, lineWidth = 1, dashed = false, fillTint = null) => {
      const [[bx0, bx1], [by0, by1], [bz0, bz1]] = bounds;
      const corners = [
        toNorm(bx0, by0, bz0), toNorm(bx1, by0, bz0),
        toNorm(bx1, by1, bz0), toNorm(bx0, by1, bz0),
        toNorm(bx0, by0, bz1), toNorm(bx1, by0, bz1),
        toNorm(bx1, by1, bz1), toNorm(bx0, by1, bz1),
      ].map(project);

      if (fillTint) {
        const faces = [
          [0, 1, 2, 3], [4, 5, 6, 7],
          [0, 1, 5, 4], [2, 3, 7, 6],
          [1, 2, 6, 5], [0, 3, 7, 4],
        ];
        ctx.fillStyle = fillTint;
        for (const f of faces) {
          ctx.beginPath();
          ctx.moveTo(corners[f[0]].sx, corners[f[0]].sy);
          for (let k = 1; k < 4; k++) ctx.lineTo(corners[f[k]].sx, corners[f[k]].sy);
          ctx.closePath();
          ctx.fill();
        }
      }

      const edges = [
        [0, 1], [1, 2], [2, 3], [3, 0],
        [4, 5], [5, 6], [6, 7], [7, 4],
        [0, 4], [1, 5], [2, 6], [3, 7],
      ];
      ctx.save();
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = lineWidth;
      if (dashed) ctx.setLineDash([4, 4]);
      ctx.beginPath();
      for (const [a, b] of edges) {
        ctx.moveTo(corners[a].sx, corners[a].sy);
        ctx.lineTo(corners[b].sx, corners[b].sy);
      }
      ctx.stroke();
      ctx.restore();
      return corners;
    };

    // Outer domain bounding box
    const domCorners = drawBox([[x0, x1], [y0, y1], [z0, z1]], tc.boxEdge, 1.1, false, null);

    // Translucent well box
    if (this.showWell && ds.well_bounds) {
      drawBox(ds.well_bounds, tc.wellEdge, 1.25, true, tc.wellFill);
    }

    // Collect volumetric splats
    const splats = [];
    const span = range.max - range.min || 1;
    const isPot = this.field3D === 'potential';
    for (let ix = 0; ix < NX; ix++) {
      for (let iy = 0; iy < NY; iy++) {
        for (let iz = 0; iz < NZ; iz++) {
          const val = arr[ix * NY * NZ + iy * NZ + iz];
          const t = (val - range.min) / span;
          const weight = isPot ? (1 - t) : t;
          if (weight < (isPot ? 0.25 : 0.045)) continue;
          const proj = project(toNorm(ds.x[ix], ds.y[iy], ds.z[iz]));
          splats.push({ proj, t, weight });
        }
      }
    }

    splats.sort((a, b) => a.proj.depth - b.proj.depth);
    const baseRadius = Math.max(7, Math.min(20, (scalePx / Math.max(NX, NY, NZ)) * 1.65));

    for (let i = 0; i < splats.length; i++) {
      const { proj, t, weight } = splats[i];
      const [r, g, b] = sampleColor(t);
      const rad = baseRadius * proj.persp * (0.65 + 0.55 * weight);
      const alpha = Math.min(0.62, 0.06 + 0.52 * Math.pow(weight, 1.15));
      const grad = ctx.createRadialGradient(proj.sx, proj.sy, 0, proj.sx, proj.sy, rad);
      grad.addColorStop(0, `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(3)})`);
      grad.addColorStop(0.55, `rgba(${r}, ${g}, ${b}, ${(alpha * 0.45).toFixed(3)})`);
      grad.addColorStop(1, `rgba(${r}, ${g}, ${b}, 0)`);
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(proj.sx, proj.sy, rad, 0, Math.PI * 2);
      ctx.fill();
    }

    // Live slice plane outlines
    if (this.showSlices) {
      const sxPos = ds.x[this.sliceIdx.x];
      const syPos = ds.y[this.sliceIdx.y];
      const szPos = ds.z[this.sliceIdx.z];

      const drawPlane = (pts, color) => {
        const pr = pts.map((p) => project(toNorm(p[0], p[1], p[2])));
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(pr[0].sx, pr[0].sy);
        for (let k = 1; k < pr.length; k++) ctx.lineTo(pr[k].sx, pr[k].sy);
        ctx.closePath();
        ctx.stroke();
        ctx.restore();
      };

      // XY at szPos
      drawPlane([[x0, y0, szPos], [x1, y0, szPos], [x1, y1, szPos], [x0, y1, szPos]], tc.sliceXY);
      // XZ at syPos
      drawPlane([[x0, syPos, z0], [x1, syPos, z0], [x1, syPos, z1], [x0, syPos, z1]], tc.sliceXZ);
      // YZ at sxPos
      drawPlane([[sxPos, y0, z0], [sxPos, y1, z0], [sxPos, y1, z1], [sxPos, y0, z1]], tc.sliceYZ);
    }

    // Axis labels placed outward from the box edges
    ctx.fillStyle = tc.muted;
    ctx.font = `600 10.5px ${FONT_MONO}`;
    const placeEdgeLabel = (pt, text) => {
      const dx = pt.sx - w / 2;
      const dy = pt.sy - h / 2;
      const len = Math.hypot(dx, dy) || 1;
      const ox = pt.sx + (dx / len) * 16;
      const oy = pt.sy + (dy / len) * 14;
      ctx.textAlign = dx < -12 ? 'right' : dx > 12 ? 'left' : 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(text, ox, oy);
    };
    placeEdgeLabel(project(toNorm(0.5 * (x0 + x1), y0, z0)), `x: 0–${x1.toFixed(0)} Å`);
    placeEdgeLabel(project(toNorm(x0, 0.5 * (y0 + y1), z0)), `y: 0–${y1.toFixed(0)} Å`);
    placeEdgeLabel(project(toNorm(x0, y0, 0.5 * (z0 + z1))), `z: 0–${z1.toFixed(0)} Å`);
    void domCorners;
  }

  _renderSliceCanvases(ds, arr, range) {
    const [NX, NY, NZ] = ds.shape;
    const span = range.max - range.min || 1;

    const sampleBilinear = (getVal, uMax, vMax, resU, resV) => {
      const off = document.createElement('canvas');
      off.width = resU;
      off.height = resV;
      const octx = off.getContext('2d');
      const img = octx.createImageData(resU, resV);
      for (let pv = 0; pv < resV; pv++) {
        const fv = (1 - pv / (resV - 1)) * vMax;
        const v0 = Math.floor(fv);
        const v1 = Math.min(vMax, v0 + 1);
        const dv = fv - v0;
        for (let pu = 0; pu < resU; pu++) {
          const fu = (pu / (resU - 1)) * uMax;
          const u0 = Math.floor(fu);
          const u1 = Math.min(uMax, u0 + 1);
          const du = fu - u0;

          const val =
            (1 - du) * (1 - dv) * getVal(u0, v0) +
            du * (1 - dv) * getVal(u1, v0) +
            (1 - du) * dv * getVal(u0, v1) +
            du * dv * getVal(u1, v1);

          const [r, g, b] = sampleColor((val - range.min) / span);
          const idx = (pv * resU + pu) * 4;
          img.data[idx] = r;
          img.data[idx + 1] = g;
          img.data[idx + 2] = b;
          img.data[idx + 3] = 255;
        }
      }
      octx.putImageData(img, 0, 0);
      return off;
    };

    const drawSlice = (canvas, getVal, uCoords, vCoords, uLabel, vLabel, wellU, wellV, crossU, crossV) => {
      if (!canvas) return;
      const { ctx, w, h } = this._prepareHiDPI(canvas, 240, 195);
      const tc = getThemeColors(this.isDark);
      ctx.fillStyle = tc.bg;
      ctx.fillRect(0, 0, w, h);

      const padL = 36, padR = 10, padT = 10, padB = 26;
      const pw = Math.max(40, w - padL - padR);
      const ph = Math.max(40, h - padT - padB);

      const off = sampleBilinear(getVal, uCoords.length - 1, vCoords.length - 1, 96, 96);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(off, padL, padT, pw, ph);

      const uMin = uCoords[0], uMax = uCoords[uCoords.length - 1];
      const vMin = vCoords[0], vMax = vCoords[vCoords.length - 1];
      const uToX = (u) => padL + ((u - uMin) / (uMax - uMin || 1)) * pw;
      const vToY = (v) => padT + (1 - (v - vMin) / (vMax - vMin || 1)) * ph;

      // Well boundary overlay
      if (wellU && wellV) {
        const wx0 = uToX(wellU[0]), wx1 = uToX(wellU[1]);
        const wy0 = vToY(wellV[1]), wy1 = vToY(wellV[0]);
        ctx.save();
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.72)';
        ctx.lineWidth = 1.1;
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(wx0, wy0, wx1 - wx0, wy1 - wy0);
        ctx.restore();
      }

      // Crosshairs for the other two slice planes
      ctx.save();
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.45)';
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.moveTo(uToX(crossU), padT);
      ctx.lineTo(uToX(crossU), padT + ph);
      ctx.moveTo(padL, vToY(crossV));
      ctx.lineTo(padL + pw, vToY(crossV));
      ctx.stroke();
      ctx.restore();

      ctx.strokeStyle = tc.axis;
      ctx.lineWidth = 1;
      ctx.strokeRect(padL, padT, pw, ph);

      // Min/max labels
      ctx.fillStyle = tc.muted;
      ctx.font = `9.5px ${FONT_MONO}`;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(`${uMin.toFixed(0)}`, padL, padT + ph + 4);
      ctx.textAlign = 'right';
      ctx.fillText(`${uMax.toFixed(0)} Å`, padL + pw, padT + ph + 4);
      ctx.textAlign = 'center';
      ctx.fillText(uLabel, padL + pw / 2, padT + ph + 13);

      ctx.textAlign = 'right';
      ctx.textBaseline = 'bottom';
      ctx.fillText(`${vMin.toFixed(0)}`, padL - 4, padT + ph);
      ctx.textBaseline = 'top';
      ctx.fillText(`${vMax.toFixed(0)}`, padL - 4, padT);

      ctx.save();
      ctx.translate(10, padT + ph / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(vLabel, 0, 0);
      ctx.restore();
    };

    const wb = ds.well_bounds;
    const { x: ixS, y: iyS, z: izS } = this.sliceIdx;
    drawSlice(
      this.canvasXY,
      (u, v) => arr[u * NY * NZ + v * NZ + izS],
      ds.x, ds.y, 'x', 'y', wb?.[0], wb?.[1], ds.x[ixS], ds.y[iyS]
    );
    drawSlice(
      this.canvasXZ,
      (u, v) => arr[u * NY * NZ + iyS * NZ + v],
      ds.x, ds.z, 'x', 'z', wb?.[0], wb?.[2], ds.x[ixS], ds.z[izS]
    );
    drawSlice(
      this.canvasYZ,
      (u, v) => arr[ixS * NY * NZ + u * NZ + v],
      ds.y, ds.z, 'y', 'z', wb?.[1], wb?.[2], ds.y[iyS], ds.z[izS]
    );
  }

  // ==================== 2D PERIODIC EXPLORER ====================
  _init2DSweeps() {
    const ds2 = this.data?.datasets_2d;
    if (!ds2 || !this.sweep2DWrap) return;
    this.sweep2DWrap.innerHTML = '';
    ds2.sweeps.forEach((sw, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.id = `btn-2d-sweep-${idx}`;
      btn.className = `mini-btn${idx === this.sweepIdx ? ' is-active' : ''}`;
      btn.textContent = `EF = ${sw.fermi_energy_ev.toFixed(2)} eV`;
      btn.addEventListener('click', () => {
        this.sweepIdx = idx;
        this._init2DSweeps();
        this.render2D();
      });
      this.sweep2DWrap.appendChild(btn);
    });
  }

  _get2DFieldArray(sweep) {
    if (this.field2D === 'potential') return sweep.potential_ev;
    if (this.field2D === 'psi2') return sweep.psi2_modes[this.mode2D] || sweep.psi2_modes[0];
    return sweep.density_cm3;
  }

  render2D() {
    const ds2 = this.data?.datasets_2d;
    if (!ds2 || !ds2.sweeps?.length) return;
    const sweep = ds2.sweeps[this.sweepIdx] || ds2.sweeps[0];
    const [NX, NY] = ds2.shape;
    const arr = this._get2DFieldArray(sweep);

    let min = Infinity, max = -Infinity;
    for (let i = 0; i < arr.length; i++) {
      if (arr[i] < min) min = arr[i];
      if (arr[i] > max) max = arr[i];
    }
    if (this.field2D !== 'potential') min = 0;
    const span = (max - min) || 1;

    if (this.val2DY) {
      this.val2DY.textContent = `${ds2.y[this.ySlice2D].toFixed(0)} Å`;
    }

    // 1. Render 2D Heatmap
    if (this.canvas2DHeatmap) {
      const { ctx, w, h } = this._prepareHiDPI(this.canvas2DHeatmap, 640, 270);
      const tc = getThemeColors(this.isDark);
      ctx.fillStyle = tc.bg;
      ctx.fillRect(0, 0, w, h);

      const padL = 66, padR = 16, padT = 16, padB = 34;
      const pw = Math.max(40, w - padL - padR);
      const ph = Math.max(40, h - padT - padB);

      const resX = 180, resY = 64;
      const off = document.createElement('canvas');
      off.width = resX;
      off.height = resY;
      const octx = off.getContext('2d');
      const img = octx.createImageData(resX, resY);
      for (let py = 0; py < resY; py++) {
        const fy = (1 - py / (resY - 1)) * (NY - 1);
        const y0 = Math.floor(fy), y1 = Math.min(NY - 1, y0 + 1), dy = fy - y0;
        for (let px = 0; px < resX; px++) {
          const fx = (px / (resX - 1)) * (NX - 1);
          const x0 = Math.floor(fx), x1 = Math.min(NX - 1, x0 + 1), dx = fx - x0;
          const val =
            (1 - dx) * (1 - dy) * arr[x0 * NY + y0] +
            dx * (1 - dy) * arr[x1 * NY + y0] +
            (1 - dx) * dy * arr[x0 * NY + y1] +
            dx * dy * arr[x1 * NY + y1];
          const [r, g, b] = sampleColor((val - min) / span);
          const idx = (py * resX + px) * 4;
          img.data[idx] = r; img.data[idx + 1] = g; img.data[idx + 2] = b; img.data[idx + 3] = 255;
        }
      }
      octx.putImageData(img, 0, 0);
      ctx.drawImage(off, padL, padT, pw, ph);

      const xMin = ds2.x[0], xMax = ds2.x[NX - 1];
      const yMin = ds2.y[0], yMax = ds2.y[NY - 1];
      const xToPx = (xv) => padL + ((xv - xMin) / (xMax - xMin || 1)) * pw;
      const yToPy = (yv) => padT + (1 - (yv - yMin) / (yMax - yMin || 1)) * ph;
      this._layout2D = { left: padL, top: padT, plotW: pw, plotH: ph, xMin, xMax, yMin, yMax };

      // Layer boundary lines
      if (ds2.layer_bounds) {
        ctx.save();
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.55)';
        ctx.lineWidth = 1;
        ctx.setLineDash([4, 4]);
        for (let i = 1; i < ds2.layer_bounds.length; i++) {
          const bx = xToPx(ds2.layer_bounds[i][0]);
          ctx.beginPath();
          ctx.moveTo(bx, padT);
          ctx.lineTo(bx, padT + ph);
          ctx.stroke();
        }
        ctx.restore();
      }

      // Active Y-slice indicator line
      const cutPy = yToPy(ds2.y[this.ySlice2D]);
      ctx.save();
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.6;
      ctx.setLineDash([5, 3]);
      ctx.beginPath();
      ctx.moveTo(padL, cutPy);
      ctx.lineTo(padL + pw, cutPy);
      ctx.stroke();
      ctx.restore();

      ctx.strokeStyle = tc.axis;
      ctx.strokeRect(padL, padT, pw, ph);

      ctx.fillStyle = tc.muted;
      ctx.font = `10px ${FONT_MONO}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      [0, 150, 350, 400, 900].forEach((tx) => {
        if (tx <= xMax) ctx.fillText(`${tx}`, xToPx(tx), padT + ph + 5);
      });
      ctx.fillText('x (Å)', padL + pw / 2, h - 11);

      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(`${yMin.toFixed(0)}`, padL - 6, padT + ph);
      ctx.fillText(`${yMax.toFixed(0)}`, padL - 6, padT);
    }

    // 2. Render Linked 1D x-profile along selected y
    if (this.canvas2DProfile) {
      const { ctx, w, h } = this._prepareHiDPI(this.canvas2DProfile, 640, 205);
      const tc = getThemeColors(this.isDark);
      ctx.fillStyle = tc.bg;
      ctx.fillRect(0, 0, w, h);

      const padL = 66, padR = 16, padT = 16, padB = 34;
      const pw = Math.max(40, w - padL - padR);
      const ph = Math.max(40, h - padT - padB);

      const prof = new Float64Array(NX);
      let pMin = Infinity, pMax = -Infinity;
      for (let ix = 0; ix < NX; ix++) {
        const v = arr[ix * NY + this.ySlice2D];
        prof[ix] = v;
        if (v < pMin) pMin = v;
        if (v > pMax) pMax = v;
      }
      if (this.field2D !== 'potential') pMin = 0;
      if (pMax <= pMin) pMax = pMin + 1e-12;
      const unit = this.field2D === 'density' ? 'cm⁻³' : this.field2D === 'potential' ? 'eV' : 'Å⁻²';
      if (this.val2DProfilePeak) {
        this.val2DProfilePeak.textContent = `Peak: ${formatCompact(pMax, unit)}`;
      }

      const xMin = ds2.x[0], xMax = ds2.x[NX - 1];
      const xToPx = (xv) => padL + ((xv - xMin) / (xMax - xMin || 1)) * pw;
      const vToPy = (v) => padT + (1 - (v - pMin) / (pMax - pMin)) * ph;

      // Grid
      ctx.strokeStyle = tc.grid;
      ctx.lineWidth = 1;
      for (let g = 0; g <= 3; g++) {
        const gv = pMin + (g / 3) * (pMax - pMin);
        const py = vToPy(gv);
        ctx.beginPath();
        ctx.moveTo(padL, py);
        ctx.lineTo(padL + pw, py);
        ctx.stroke();

        ctx.fillStyle = tc.muted;
        ctx.font = `10px ${FONT_MONO}`;
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        ctx.fillText(formatCompact(gv), padL - 6, py);
      }

      ctx.strokeStyle = tc.curve;
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let ix = 0; ix < NX; ix++) {
        const px = xToPx(ds2.x[ix]);
        const py = vToPy(prof[ix]);
        if (ix === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      ctx.strokeStyle = tc.axis;
      ctx.strokeRect(padL, padT, pw, ph);

      ctx.fillStyle = tc.muted;
      ctx.font = `10px ${FONT_MONO}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      [0, 150, 350, 400, 900].forEach((tx) => {
        if (tx <= xMax) ctx.fillText(`${tx} Å`, xToPx(tx), padT + ph + 5);
      });
    }

    // 3. Telemetry & Modes rail
    if (this.stats2DPanel) {
      let nMax = 0;
      for (let i = 0; i < sweep.density_cm3.length; i++) {
        if (sweep.density_cm3[i] > nMax) nMax = sweep.density_cm3[i];
      }
      this.stats2DPanel.innerHTML = `
        <dt>Fermi Level</dt><dd>${sweep.fermi_energy_ev.toFixed(2)} eV</dd>
        <dt>Iterations</dt><dd>${sweep.iterations} (${sweep.converged ? 'conv.' : 'max'})</dd>
        <dt>Peak n(x,y)</dt><dd>${nMax.toExponential(2)} cm&#8315;&sup3;</dd>
        <dt>Ground E<sub>0</sub></dt><dd>${sweep.eigenvalues_ev[0]?.toFixed(4) ?? '—'} eV</dd>
      `;
    }
    if (this.eigenModes2DList) {
      this.eigenModes2DList.innerHTML = '';
      (sweep.eigenvalues_ev || []).forEach((ek, k) => {
        const row = document.createElement('button');
        row.type = 'button';
        row.className = `eigenstate-btn${this.field2D === 'psi2' && this.mode2D === k ? ' is-active' : ''}`;
        row.innerHTML = `<span>&psi;<sub>${k}</sub>(x,y)</span><span>${ek.toFixed(4)} eV</span>`;
        row.addEventListener('click', () => {
          this.field2D = 'psi2';
          this.mode2D = k;
          if (this.select2DField) this.select2DField.value = 'psi2';
          if (this.select2DMode) {
            this.select2DMode.hidden = false;
            this.select2DMode.value = String(k);
          }
          this.render2D();
        });
        this.eigenModes2DList.appendChild(row);
      });
    }
  }
}
