import { PRESETS, PRESET_MAP } from './presets.js';
import { solve1D } from './solver1d.js';
import { Plot1DController, drawConvergenceSparkline, getModeColor } from './plot1d.js';
import { Viewer3DController } from './viewer3d.js';

function getInitialTheme() {
  const attr = document.documentElement.getAttribute('data-theme');
  return attr === 'dark' ? 'dark' : 'light';
}

function applyTheme(theme, plot1d, viewer3d, onSparklineRefresh, persist = true) {
  const isDark = theme === 'dark';
  document.documentElement.setAttribute('data-theme', theme);
  if (persist) {
    try { localStorage.setItem('sp-demo-theme', theme); } catch (_) {}
  }
  const lbl = document.getElementById('theme-toggle-label');
  if (lbl) lbl.textContent = isDark ? 'Light' : 'Dark';
  plot1d?.setOptions({ isDark });
  viewer3d?.setTheme(isDark);
  onSparklineRefresh?.();
}

function formatSci(val, decimals = 2) {
  if (!Number.isFinite(val) || val === 0) return '0';
  return val.toExponential(decimals);
}

function computePeakAndSheet(x, densityCm3) {
  let peak = 0;
  let sheet = 0;
  for (let i = 0; i < densityCm3.length; i++) {
    if (densityCm3[i] > peak) peak = densityCm3[i];
    if (i > 0) {
      const dx = x[i] - x[i - 1];
      // densityCm3 in cm^-3, dx in A = 1e-8 cm
      sheet += 0.5 * (densityCm3[i - 1] + densityCm3[i]) * dx * 1e-8;
    }
  }
  return { peak, sheet };
}

function main() {
  const params = new URLSearchParams(window.location.search);
  const isEmbed = params.get('embed') === '1';
  const initView = ['1d', '3d', 'method'].includes(params.get('view')) ? params.get('view') : '1d';
  const initPresetId = PRESET_MAP[params.get('preset')] ? params.get('preset') : 'hemt';

  let currentTheme = getInitialTheme();
  let currentView = initView;
  let currentPresetId = initPresetId;

  // 1D state
  let latestResult = null;
  let activeIterIdx = 0;
  let playTimer = null;
  let selectedMode = null;
  let hoveredMode = null;

  // Elements
  const navTabs = Array.from(document.querySelectorAll('.nav-tab'));
  const viewSections = {
    '1d': document.getElementById('view-1d'),
    '3d': document.getElementById('view-3d'),
    'method': document.getElementById('view-method'),
  };

  const presetButtons = Array.from(document.querySelectorAll('[data-preset]'));
  const presetPhysicsNote = document.getElementById('preset-physics-note');
  const crosshairReadout = document.getElementById('crosshair-readout');
  const legendPhiItem = document.getElementById('legend-phi-item');

  const sliderFermi = document.getElementById('slider-fermi');
  const valFermi = document.getElementById('val-fermi');
  const sliderTemp = document.getElementById('slider-temp');
  const valTemp = document.getElementById('val-temp');
  const tempQuickBtns = Array.from(document.querySelectorAll('[data-temp]'));
  const sliderDoping = document.getElementById('slider-doping');
  const valDoping = document.getElementById('val-doping');
  const sliderBias = document.getElementById('slider-bias');
  const valBias = document.getElementById('val-bias');

  const toggleSC = document.getElementById('toggle-sc');
  const toggleSignedPsi = document.getElementById('toggle-signed-psi');
  const toggleLogN = document.getElementById('toggle-log-n');
  const toggleShowPhi = document.getElementById('toggle-show-phi');

  const btnScPlay = document.getElementById('btn-sc-play');
  const btnScStep = document.getElementById('btn-sc-step');
  const btnScReset = document.getElementById('btn-sc-reset');
  const sliderScIter = document.getElementById('slider-sc-iter');
  const scIterLabel = document.getElementById('sc-iter-label');
  const sparklineCanvas = document.getElementById('canvas-convergence-sparkline');

  const statNs = document.getElementById('stat-ns');
  const statNmax = document.getElementById('stat-nmax');
  const statE0 = document.getElementById('stat-e0');
  const statDe10 = document.getElementById('stat-de10');
  const statIters = document.getElementById('stat-iters');
  const statTime = document.getElementById('stat-time');
  const subbandTbody = document.getElementById('subband-tbody');
  const subbandCol3Head = document.getElementById('subband-col3-head');

  // Controllers
  const plot1d = new Plot1DController({
    bandCanvas: document.getElementById('canvas-band-1d'),
    densityCanvas: document.getElementById('canvas-density-1d'),
    onFermiDrag: (newEf) => {
      sliderFermi.value = newEf.toFixed(3);
      updateControlReadouts();
      runSolve1D();
    },
    onHover: (info) => {
      if (!info) {
        crosshairReadout.textContent = 'Hover figure to inspect x, layer, V(x), φ(x), n(x)';
        return;
      }
      crosshairReadout.textContent =
        `x=${info.x.toFixed(0)} Å (${info.layerName}) · V=${info.V.toFixed(3)} eV · φ=${info.phi.toFixed(3)} V · n=${formatSci(info.n, 2)} cm⁻³`;
    },
  });

  const viewer3d = new Viewer3DController({
    onBenchmarksLoaded: renderBenchmarkTable,
  });

  function renderBenchmarkTable(benchmarks) {
    const tbody = document.getElementById('benchmark-tbody');
    if (!tbody) return;
    if (!benchmarks || benchmarks.length === 0) {
      tbody.innerHTML = '<tr><td colspan="8" class="table-empty">No benchmark rows found.</td></tr>';
      return;
    }
    tbody.innerHTML = benchmarks.map((b) => `
      <tr>
        <td>${b.name}</td>
        <td>${b.dim}</td>
        <td>${Number(b.dofs).toLocaleString()}</td>
        <td>${b.iterations}</td>
        <td>${Number(b.time_ms).toFixed(1)}</td>
        <td>${Number(b.e0_ev).toFixed(4)}</td>
        <td>${formatSci(b.peak_n_cm3, 2)}</td>
        <td>${formatSci(b.v_err, 2)}</td>
      </tr>
    `).join('');
  }

  function updateControlReadouts() {
    const ef = Number(sliderFermi.value);
    const temp = Number(sliderTemp.value);
    const dop = Number(sliderDoping.value);
    const bias = Number(sliderBias.value);

    valFermi.textContent = `${ef >= 0 ? '+' : ''}${ef.toFixed(3)} eV`;
    valTemp.textContent = `${Math.round(temp)} K`;
    valDoping.textContent = `${dop.toFixed(2)}×`;
    valBias.textContent = `${bias >= 0 ? '+' : ''}${bias.toFixed(2)} V`;

    tempQuickBtns.forEach((b) => {
      b.classList.toggle('is-active', Math.round(temp) === Number(b.dataset.temp));
    });
  }

  function stopPlayback() {
    if (playTimer !== null) {
      clearInterval(playTimer);
      playTimer = null;
    }
    if (btnScPlay) btnScPlay.textContent = 'Play Convergence';
  }

  function getFrameState(iterIdx) {
    if (!latestResult) return null;
    const hist = latestResult.history;
    if (!hist || hist.length === 0 || iterIdx >= hist.length - 1) {
      return latestResult;
    }
    const frame = hist[Math.max(0, iterIdx)];
    if (!frame || !frame.potential) return latestResult;
    const { peak, sheet } = computePeakAndSheet(latestResult.x, frame.densityCm3);
    return {
      ...latestResult,
      potential: frame.potential,
      densityCm3: frame.densityCm3,
      phi: frame.phi,
      eigenvalues: frame.eigenvalues,
      eigenvectors: frame.eigenvectors,
      occupationsCm2: frame.occupationsCm2,
      peakDensityCm3: peak,
      sheetDensityCm2: sheet,
    };
  }

  function renderFrame(iterIdx) {
    if (!latestResult) return;
    const hist = latestResult.history || [];
    const maxIdx = Math.max(0, hist.length - 1);
    activeIterIdx = Math.max(0, Math.min(maxIdx, iterIdx));

    if (sliderScIter) {
      sliderScIter.max = String(maxIdx);
      sliderScIter.value = String(activeIterIdx);
    }
    if (scIterLabel) {
      scIterLabel.textContent = `Iter ${activeIterIdx + 1} / ${maxIdx + 1}`;
    }

    const displayState = getFrameState(activeIterIdx);
    const ef = Number(sliderFermi.value);
    const isDark = currentTheme === 'dark';

    plot1d.setData(displayState, {
      fermiEnergy: ef,
      signedPsi: toggleSignedPsi.checked,
      logDensity: toggleLogN.checked,
      showPhi: toggleShowPhi.checked,
      selectedMode,
      hoveredMode,
      isDark,
    });

    if (legendPhiItem) {
      legendPhiItem.style.display = toggleShowPhi.checked ? 'inline-flex' : 'none';
    }

    drawConvergenceSparkline(sparklineCanvas, hist, activeIterIdx, isDark);
    updateTelemetry(displayState);
    updateSubbandTable(displayState);
  }

  function updateTelemetry(state) {
    statNs.textContent = `${formatSci(state.sheetDensityCm2, 2)} cm⁻²`;
    statNmax.textContent = `${formatSci(state.peakDensityCm3, 2)} cm⁻³`;
    const ev = state.eigenvalues || [];
    statE0.textContent = ev.length > 0 ? `${ev[0].toFixed(4)} eV` : '—';
    statDe10.textContent = ev.length > 1 ? `${((ev[1] - ev[0]) * 1000).toFixed(1)} meV` : '—';
    statIters.textContent = `${latestResult.iterations} (${latestResult.converged ? 'conv.' : 'max'})`;
    statTime.textContent = `${latestResult.elapsedMs.toFixed(1)} ms`;
  }

  function updateSubbandTable(state) {
    const preset = PRESET_MAP[currentPresetId];
    const showExact = Boolean(preset?.hasExactAnalytical && !toggleSC.checked && state.exactEigenvalues?.length);
    if (subbandCol3Head) {
      subbandCol3Head.innerHTML = showExact ? 'Exact (BD-D)' : 'n<sub>k</sub> (cm<sup>&minus;2</sup>)';
    }

    const ev = state.eigenvalues || [];
    const occ = state.occupationsCm2 || [];
    const ex = state.exactEigenvalues || [];
    const count = Math.min(ev.length, 6);
    const isDark = currentTheme === 'dark';

    subbandTbody.innerHTML = '';
    for (let k = 0; k < count; k++) {
      const tr = document.createElement('tr');
      tr.className = selectedMode === k ? 'is-selected' : '';
      const dotColor = getModeColor(k, isDark);
      const col3 = showExact
        ? (ex[k] !== undefined ? `${ex[k].toFixed(5)} eV` : '—')
        : formatSci(occ[k] || 0, 2);

      tr.innerHTML = `
        <td><span class="subband-dot" style="background:${dotColor}"></span>&psi;<sub>${k}</sub></td>
        <td>${ev[k].toFixed(5)}</td>
        <td>${col3}</td>
      `;
      tr.addEventListener('mouseenter', () => {
        hoveredMode = k;
        plot1d.setOptions({ hoveredMode });
      });
      tr.addEventListener('mouseleave', () => {
        hoveredMode = null;
        plot1d.setOptions({ hoveredMode: null });
      });
      tr.addEventListener('click', () => {
        selectedMode = selectedMode === k ? null : k;
        plot1d.setOptions({ selectedMode });
        updateSubbandTable(state);
      });
      subbandTbody.appendChild(tr);
    }
  }

  function runSolve1D({ jumpToStart = false } = {}) {
    stopPlayback();
    const preset = PRESET_MAP[currentPresetId] || PRESETS[0];

    const options = {
      fermiEnergy: Number(sliderFermi.value),
      temperature: Number(sliderTemp.value),
      dopingScale: Number(sliderDoping.value),
      bias: Number(sliderBias.value),
      nx: preset.defaults?.nx || 180,
      selfConsistent: toggleSC.checked,
      recordHistory: true,
    };

    latestResult = solve1D(preset, options);

    const histLen = latestResult.history ? latestResult.history.length : 1;
    const startIdx = jumpToStart ? 0 : Math.max(0, histLen - 1);
    renderFrame(startIdx);
  }

  function selectPreset(presetId) {
    if (!PRESET_MAP[presetId]) return;
    currentPresetId = presetId;
    selectedMode = null;
    hoveredMode = null;
    const preset = PRESET_MAP[presetId];

    presetButtons.forEach((b) => {
      b.classList.toggle('is-active', b.dataset.preset === presetId);
    });
    if (presetPhysicsNote) {
      presetPhysicsNote.textContent = preset.highlightNote || preset.description || preset.subtitle;
    }

    const d = preset.defaults || {};
    sliderFermi.value = String(d.fermiEnergy ?? 0.10);
    sliderTemp.value = String(d.temperature ?? 4.0);
    sliderDoping.value = String(d.dopingScale ?? 1.0);
    sliderBias.value = String(d.bias ?? 0.0);
    toggleSC.checked = d.selfConsistent !== false;

    updateControlReadouts();
    runSolve1D();
  }

  function switchView(viewId) {
    currentView = viewId;
    navTabs.forEach((t) => {
      const active = t.dataset.view === viewId;
      t.classList.toggle('is-active', active);
      t.setAttribute('aria-selected', active ? 'true' : 'false');
    });
    Object.entries(viewSections).forEach(([id, el]) => {
      if (el) el.hidden = id !== viewId;
    });

    if (viewId === '1d') {
      plot1d.render();
    } else if (viewId === '3d') {
      viewer3d.load().then(() => {
        if (viewer3d.activeStruct === '2d') viewer3d.render2D();
        else viewer3d.render3D();
      });
    } else if (viewId === 'method') {
      viewer3d.load();
    }
  }

  // ==================== EVENT BINDINGS ====================
  navTabs.forEach((tab) => {
    tab.addEventListener('click', () => switchView(tab.dataset.view));
  });

  presetButtons.forEach((btn) => {
    btn.addEventListener('click', () => selectPreset(btn.dataset.preset));
  });

  [sliderFermi, sliderTemp, sliderDoping, sliderBias].forEach((sl) => {
    sl.addEventListener('input', () => {
      updateControlReadouts();
      runSolve1D();
    });
  });

  tempQuickBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      sliderTemp.value = btn.dataset.temp;
      updateControlReadouts();
      runSolve1D();
    });
  });

  toggleSC.addEventListener('change', () => runSolve1D());
  [toggleSignedPsi, toggleLogN, toggleShowPhi].forEach((chk) => {
    chk.addEventListener('change', () => renderFrame(activeIterIdx));
  });

  // Stepper controls
  btnScPlay.addEventListener('click', () => {
    if (playTimer !== null) {
      stopPlayback();
      return;
    }
    const maxIdx = Math.max(0, (latestResult?.history?.length || 1) - 1);
    if (maxIdx === 0) return;
    if (activeIterIdx >= maxIdx) {
      activeIterIdx = 0;
      renderFrame(0);
    }
    btnScPlay.textContent = 'Pause';
    playTimer = setInterval(() => {
      if (activeIterIdx >= maxIdx) {
        stopPlayback();
        return;
      }
      renderFrame(activeIterIdx + 1);
    }, 180);
  });

  btnScStep.addEventListener('click', () => {
    stopPlayback();
    const maxIdx = Math.max(0, (latestResult?.history?.length || 1) - 1);
    const next = activeIterIdx >= maxIdx ? 0 : activeIterIdx + 1;
    renderFrame(next);
  });

  btnScReset.addEventListener('click', () => {
    stopPlayback();
    renderFrame(0);
  });

  sliderScIter.addEventListener('input', () => {
    stopPlayback();
    renderFrame(Number(sliderScIter.value));
  });

  // Theme toggle
  const btnTheme = document.getElementById('btn-theme-toggle');
  btnTheme?.addEventListener('click', () => {
    currentTheme = currentTheme === 'dark' ? 'light' : 'dark';
    applyTheme(currentTheme, plot1d, viewer3d, () => {
      drawConvergenceSparkline(sparklineCanvas, latestResult?.history || [], activeIterIdx, currentTheme === 'dark');
    });
  });

  // Embed modal
  const embedModal = document.getElementById('embed-modal');
  const btnEmbedOpen = document.getElementById('btn-embed-open');
  const btnEmbedClose = document.getElementById('btn-embed-close');
  const embedOptView = document.getElementById('embed-opt-view');
  const embedOptPreset = document.getElementById('embed-opt-preset');
  const embedOptTheme = document.getElementById('embed-opt-theme');
  const embedSnippet = document.getElementById('embed-snippet');
  const btnCopyEmbed = document.getElementById('btn-copy-embed');
  const embedCopyStatus = document.getElementById('embed-copy-status');

  const updateEmbedSnippet = () => {
    const base = `${window.location.origin}${window.location.pathname}`;
    const q = new URLSearchParams({
      embed: '1',
      view: embedOptView.value,
      preset: embedOptPreset.value,
      theme: embedOptTheme.value,
    });
    const url = `${base}?${q.toString()}`;
    embedSnippet.value = `<iframe id="sp-explorer" src="${url}" width="100%" height="760" style="border:0;display:block;" loading="lazy" title="Self-Consistent Schrödinger–Poisson Explorer"></iframe>`;
  };

  btnEmbedOpen?.addEventListener('click', () => {
    embedOptView.value = currentView;
    embedOptPreset.value = currentPresetId;
    embedOptTheme.value = 'light';
    embedCopyStatus.textContent = '';
    updateEmbedSnippet();
    embedModal.hidden = false;
  });

  const closeEmbed = () => {
    embedModal.hidden = true;
  };
  btnEmbedClose?.addEventListener('click', closeEmbed);
  embedModal?.addEventListener('click', (e) => {
    if (e.target === embedModal) closeEmbed();
  });
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && embedModal && !embedModal.hidden) closeEmbed();
  });

  [embedOptView, embedOptPreset, embedOptTheme].forEach((sel) => {
    sel?.addEventListener('change', () => {
      embedCopyStatus.textContent = '';
      updateEmbedSnippet();
    });
  });

  btnCopyEmbed?.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(embedSnippet.value);
      embedCopyStatus.textContent = 'Copied to clipboard';
    } catch (_) {
      embedSnippet.select();
      document.execCommand('copy');
      embedCopyStatus.textContent = 'Copied';
    }
  });

  // Embed postMessage auto-resize
  if (isEmbed && window.parent !== window) {
    const emitResize = () => {
      const height = Math.ceil(document.documentElement.scrollHeight);
      window.parent.postMessage({ type: 'sp-demo-resize', height }, '*');
    };
    const ro = new ResizeObserver(emitResize);
    ro.observe(document.body);
    setTimeout(emitResize, 80);
  }

  // ==================== INITIALIZE ====================
  applyTheme(currentTheme, plot1d, viewer3d, null, !isEmbed);
  selectPreset(currentPresetId);
  switchView(currentView);
  // Preload datasets in background for Benchmark table & instant 3D tab switch
  setTimeout(() => { viewer3d.load(); }, 30);
}

main();
