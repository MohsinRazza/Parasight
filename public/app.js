// Parasight — 100% Server-Side Parallel GPU / CPU Image Processing SPA

// -------------------------------------------------------------
// APPLICATION STATE
// -------------------------------------------------------------
const PREFS_STORAGE_KEY = 'parasight_prefs_v1';

const state = {
  isDark: false,
  activePage: 'workspace', // 'workspace' | 'history'
  selectedHistoryId: null,
  graphScale: 'linear', // 'linear' | 'log'
  engine: 'integrated', // 'integrated' | 'nvidia'
  systemInfo: {
    cpuModel: 'Host CPU',
    cpuCores: 4,
    cudaAvailable: false,
    cudaDeviceName: null,
    integratedGpuAvailable: false,
    integratedDeviceName: null,
    pythonReady: false,
  },

  files: [],
  folderName: '',
  folderKey: '',
  isServerDataset: false,
  inputIndex: 0,
  inputObjectUrl: null,
  pythonSessionId: null, // cached uploaded session for current folder

  operations: {
    resize: true,
    grayscale: true,
    gaussian: true,
    sobel: true,
  },
  targetPreset: '1920x1080',
  device: 'gpu', // 'cpu' | 'gpu'
  parallelMode: 'parallel', // 'sequential' | 'parallel'

  isProcessing: false,
  cancelRequested: false,
  activeEventSource: null,

  hasResults: false,
  resultIndex: 0,
  resultRunMeta: null,    // { engine, mode, ops, targetPreset, count, totalMs, sessionId, deviceName }
  history: [],
};

function loadSavedPrefs() {
  try {
    const raw = localStorage.getItem(PREFS_STORAGE_KEY);
    if (!raw) return;
    const prefs = JSON.parse(raw);
    if (prefs.operations && typeof prefs.operations === 'object') {
      ['resize', 'grayscale', 'gaussian', 'sobel'].forEach((k) => {
        if (typeof prefs.operations[k] === 'boolean') {
          state.operations[k] = prefs.operations[k];
        }
      });
    }
    if (typeof prefs.targetPreset === 'string') {
      state.targetPreset = prefs.targetPreset;
    }
    if (prefs.device === 'cpu' || prefs.device === 'gpu') {
      state.device = prefs.device;
    }
    if (prefs.parallelMode === 'sequential' || prefs.parallelMode === 'parallel') {
      state.parallelMode = prefs.parallelMode;
    }
    if (typeof prefs.isDark === 'boolean') {
      state.isDark = prefs.isDark;
    }
  } catch {
    // Ignore storage read failures
  }
}

function savePrefs() {
  try {
    localStorage.setItem(
      PREFS_STORAGE_KEY,
      JSON.stringify({
        operations: state.operations,
        targetPreset: state.targetPreset,
        device: state.device,
        parallelMode: state.parallelMode,
        isDark: state.isDark,
      })
    );
  } catch {
    // Ignore storage write failures
  }
}

function $(id) {
  return document.getElementById(id);
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

function getOpsLabels(opsObj) {
  const labels = [];
  if (opsObj.resize) labels.push('Resize');
  if (opsObj.grayscale) labels.push('Grayscale');
  if (opsObj.gaussian) labels.push('Gaussian 5×5');
  if (opsObj.sobel) labels.push('Sobel Edge');
  return labels;
}

function showInputPreview(index) {
  const total = state.files.length;
  const imgEl = $('inputImg');
  const emptyEl = $('inputEmpty');
  const navBar = $('inputNavBar');
  const stage = $('inputStage');

  if (total === 0) {
    stage.classList.remove('has-image');
    emptyEl.style.display = 'flex';
    imgEl.style.display = 'none';
    navBar.style.display = 'none';
    $('folderCountPill').textContent = '0 images';
    $('folderCountPill').classList.remove('orange');
    $('clearFolderBtn').style.display = 'none';
    $('processBtn').disabled = true;
    $('processBothBtn').disabled = true;
    return;
  }
  $('clearFolderBtn').style.display = 'inline-flex';

  state.inputIndex = Math.max(0, Math.min(index, total - 1));
  const file = state.files[state.inputIndex];

  if (state.inputObjectUrl) {
    URL.revokeObjectURL(state.inputObjectUrl);
    state.inputObjectUrl = null;
  }

  stage.classList.add('has-image');
  emptyEl.style.display = 'none';
  imgEl.style.display = 'block';
  navBar.style.display = 'flex';

  imgEl.onload = () => {
    $('inputFileLabel').textContent = `${state.inputIndex + 1} / ${total} · ${file.name} (${imgEl.naturalWidth}×${imgEl.naturalHeight})`;
  };
  if (file.isServerOnly && state.pythonSessionId) {
    imgEl.src = `/api/python/input-preview?sessionId=${encodeURIComponent(state.pythonSessionId)}&index=${state.inputIndex}`;
  } else {
    state.inputObjectUrl = URL.createObjectURL(file);
    imgEl.src = state.inputObjectUrl;
  }

  $('folderCountPill').textContent = state.folderName
    ? `${total} images · ${state.folderName}`
    : `${total} images`;
  $('folderCountPill').classList.add('orange');

  $('prevInputBtn').disabled = state.inputIndex === 0;
  $('nextInputBtn').disabled = state.inputIndex >= total - 1;
  $('processBtn').disabled = state.isProcessing;
  $('processBothBtn').disabled = state.isProcessing;
}

async function showResultPreview(index) {
  if (!state.hasResults || !state.resultRunMeta || !state.resultRunMeta.sessionId) return;
  const total = state.resultRunMeta.count;
  state.resultIndex = Math.max(0, Math.min(index, total - 1));
  const file = state.files[state.resultIndex];

  $('outputStage').classList.add('has-image');
  $('outputEmpty').style.display = 'none';
  $('outputNavBar').style.display = 'flex';
  $('prevOutputBtn').disabled = state.resultIndex === 0;
  $('nextOutputBtn').disabled = state.resultIndex >= total - 1;
  $('saveFolderBtn').disabled = false;

  $('outputCanvas').style.display = 'none';
  const imgEl = $('outputImg');
  imgEl.style.display = 'block';
  imgEl.onload = () => {
    $('outputFileLabel').textContent = `${state.resultIndex + 1} / ${total} · ${file ? file.name : 'output.png'} (${imgEl.naturalWidth}×${imgEl.naturalHeight})`;
  };
  imgEl.src = `/api/python/preview?sessionId=${encodeURIComponent(state.resultRunMeta.sessionId)}&index=${state.resultIndex}&t=${Date.now()}`;
}

/** Compute formal parallel efficiency (Speedup / processing units) cleanly for UI cards. */
function computeEfficiencyDisplay(speedupVal, rawOrMeta, engineLabel) {
  const smCount = Number(
    rawOrMeta?.gpuExecMeta?.cudaSms ||
    rawOrMeta?.cudaSms ||
    rawOrMeta?.hardware?.cudaSms ||
    0
  );
  if (Number.isFinite(speedupVal) && speedupVal > 0 && smCount > 0) {
    const effRatio = Number.isFinite(Number(rawOrMeta?.cudaSmEfficiency)) && Number(rawOrMeta.cudaSmEfficiency) > 0
      ? Number(rawOrMeta.cudaSmEfficiency)
      : (speedupVal / smCount);
    return {
      value: `${(effRatio * 100).toFixed(1)}%`,
      sub: `${speedupVal.toFixed(2)}× ÷ ${smCount} SMs`,
    };
  }
  const isIntegrated = /integrated|intel|uhd|iris|radeon|vega|opengl/i.test(String(engineLabel || ''));
  if (Number.isFinite(speedupVal) && speedupVal > 0 && isIntegrated) {
    return { value: '—', sub: 'iGPU shared RAM' };
  }
  return { value: '—', sub: 'Requires Process Both' };
}

function resetResultsUI() {
  state.hasResults = false;
  state.resultRunMeta = null;

  $('outputStage').classList.remove('has-image');
  $('outputEmpty').style.display = 'flex';
  $('outputCanvas').style.display = 'none';
  $('outputImg').style.display = 'none';
  $('outputNavBar').style.display = 'none';
  $('saveFolderBtn').disabled = true;

  $('resultsModePill').textContent = getArmedBackendLabel();
  $('resultsModePill').className = 'count-pill';

  $('metricCompute').textContent = '--';
  $('metricComputeSub').textContent = 'Pure compute time';
  $('metricSpeedup').textContent = '--';
  $('metricCompareSub').textContent = 'Seq ÷ Parallel';
  $('metricEfficiency').textContent = '--';
  $('metricEfficiencySub').textContent = 'Speedup ÷ Units';
  $('metricTime').textContent = '--';
  $('metricWallSub').textContent = 'End-to-end stopwatch';
  $('metricFps').textContent = '--';
  $('metricMode').textContent = 'Frames / sec';
}

function getArmedBackendLabel() {
  const hasCuda = Boolean(state.systemInfo.cudaAvailable);
  const hasIntegrated = Boolean(state.systemInfo.integratedGpuAvailable);
  if (state.device === 'cpu') {
    const execMode = state.parallelMode === 'parallel' ? 'Parallel' : 'Sequential';
    return `CPU ${execMode} · Server OpenCV`;
  }
  if (state.engine === 'nvidia') {
    return hasCuda ? 'GPU · Server CUDA' : 'CUDA Unavailable on Server';
  }
  return hasIntegrated ? 'GPU · Server Integrated' : 'Integrated GPU Unavailable';
}

function updateHeaderTogglesUI() {
  const hasCuda = Boolean(state.systemInfo.cudaAvailable);
  const hasIntegrated = Boolean(state.systemInfo.integratedGpuAvailable);
  if (state.engine === 'nvidia' && !hasCuda && hasIntegrated) {
    state.engine = 'integrated';
  } else if (state.engine === 'integrated' && !hasIntegrated && hasCuda) {
    state.engine = 'nvidia';
  }

  document.querySelectorAll('#deviceToggle .seg-toggle-btn').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.device === state.device);
  });
  document.querySelectorAll('#engineToggle .seg-toggle-btn').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.engine === state.engine);
  });
  document.querySelectorAll('#parallelToggle .seg-toggle-btn').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.parallel === state.parallelMode);
  });

  $('parallelToggle').style.display = state.device === 'cpu' ? 'inline-flex' : 'none';
  $('engineToggle').style.display = state.device === 'gpu' ? 'inline-flex' : 'none';
  $('engineToggle').classList.remove('is-disabled');

  const integratedBtn = $('engineIntegratedBtn');
  if (integratedBtn) {
    integratedBtn.disabled = !hasIntegrated;
    integratedBtn.title = hasIntegrated
      ? `Server Integrated GPU (${state.systemInfo.integratedDeviceName || 'OpenGL Shaders'})`
      : 'No Integrated GPU detected on this server';
  }

  const cudaBtn = $('engineCudaBtn');
  if (cudaBtn) {
    cudaBtn.disabled = !hasCuda;
    cudaBtn.title = hasCuda
      ? `NVIDIA CUDA GPU (${state.systemInfo.cudaDeviceName || 'Server Python'})`
      : 'NVIDIA CUDA not detected on server';
  }

  const armed = getArmedBackendLabel();
  if ($('processBtn')) $('processBtn').title = `Run ${armed}`;
  if (!state.hasResults && !state.isProcessing && $('resultsModePill')) {
    $('resultsModePill').textContent = armed;
  }
}

function updateOperationUI() {
  [
    ['opResize', 'resize'],
    ['opGrayscale', 'grayscale'],
    ['opGaussian', 'gaussian'],
    ['opSobel', 'sobel'],
  ].forEach(([id, key]) => {
    $(id).classList.toggle('active', state.operations[key]);
  });
  $('resizeSelect').disabled = !state.operations.resize;
}

function formatDuration(ms) {
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
  return `${ms.toFixed(1)} ms`;
}

async function fileToDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

async function ensurePythonSessionUploaded() {
  const total = state.files.length;
  let sessionId = state.pythonSessionId;
  let existingSet = new Set();

  if (sessionId) {
    try {
      const statusRes = await fetch(`/api/python/session-status?sessionId=${encodeURIComponent(sessionId)}`);
      if (statusRes.ok) {
        const status = await statusRes.json();
        if (status.exists) {
          existingSet = new Set(status.existingIndices || []);
          if (existingSet.size >= total) return sessionId;
        } else {
          sessionId = null;
          state.pythonSessionId = null;
        }
      }
    } catch {
      sessionId = null;
      state.pythonSessionId = null;
    }
  }

  if (!sessionId) {
    const sessRes = await fetch('/api/python/session', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ folderKey: state.folderKey, folderName: state.folderName, total }),
    });
    if (!sessRes.ok) throw new Error('Failed to create Python session');
    const sessData = await sessRes.json();
    sessionId = sessData.sessionId;
    state.pythonSessionId = sessionId;
    existingSet = new Set(sessData.existingIndices || []);
    if (existingSet.size >= total) {
      return sessionId;
    }
  }

  const missingIndices = [];
  for (let i = 0; i < total; i++) {
    if (!existingSet.has(i)) missingIndices.push(i);
  }

  const MAX_ITEMS = 60;
  const MAX_BYTES = 8 * 1024 * 1024;
  const batches = [];
  let cursor = 0;

  while (cursor < missingIndices.length) {
    const batchIndices = [];
    let batchBytes = 0;

    while (cursor < missingIndices.length && batchIndices.length < MAX_ITEMS) {
      const idx = missingIndices[cursor];
      const fSize = state.files[idx]?.size || 0;
      if (batchIndices.length > 0 && batchBytes + fSize > MAX_BYTES) break;
      batchIndices.push(idx);
      batchBytes += fSize;
      cursor++;
    }
    batches.push(batchIndices);
  }

  let nextBatch = 0;
  let uploadedNew = 0;
  const UPLOAD_CONCURRENCY = Math.min(3, Math.max(1, batches.length));

  await Promise.all(
    Array.from({ length: UPLOAD_CONCURRENCY }, async () => {
      while (nextBatch < batches.length) {
        if (state.cancelRequested) throw new Error('Cancelled');
        const batchIndices = batches[nextBatch++];
        const payloadFiles = await Promise.all(
          batchIndices.map(async (idx) => {
            const f = state.files[idx];
            return {
              index: idx,
              name: f.name,
              dataUrl: await fileToDataUrl(f),
            };
          })
        );

        const upRes = await fetch('/api/python/upload-batch', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ sessionId, files: payloadFiles }),
        });
        if (!upRes.ok) throw new Error('Failed uploading images to Python backend');

        uploadedNew += batchIndices.length;
        const uploadedCount = Math.min(total, existingSet.size + uploadedNew);
        const pct = Math.round((uploadedCount / total) * 100);
        $('progressFill').style.width = `${pct}%`;
        $('progressText').textContent = `Sending to Python backend: ${uploadedCount} / ${total}`;
      }
    })
  );

  return sessionId;
}

function computeSeriesStats(values) {
  if (!Array.isArray(values) || !values.length) return null;
  const arr = values.map(Number).filter((v) => Number.isFinite(v) && v >= 0).sort((a, b) => a - b);
  if (!arr.length) return null;
  const n = arr.length;
  const mean = arr.reduce((s, v) => s + v, 0) / n;
  const variance = arr.reduce((s, v) => s + (v - mean) * (v - mean), 0) / n;
  const mid = n % 2 === 1 ? arr[Math.floor(n / 2)] : (arr[n / 2 - 1] + arr[n / 2]) / 2;
  const p95Idx = Math.min(n - 1, Math.floor(0.95 * (n - 1)));
  return {
    minMs: +arr[0].toFixed(3),
    maxMs: +arr[n - 1].toFixed(3),
    avgMs: +mean.toFixed(3),
    medianMs: +mid.toFixed(3),
    p95Ms: +arr[p95Idx].toFixed(3),
    stdDevMs: +Math.sqrt(variance).toFixed(3),
  };
}

async function runPythonPipeline(activeMode, opsSnapshot, targetPresetSnapshot, isParallel) {
  const total = state.files.length;
  const tUploadStart = performance.now();
  const sessionId = await ensurePythonSessionUploaded();
  const uploadMs = performance.now() - tUploadStart;
  if (state.cancelRequested) return null;

  const execLabel = isParallel ? 'Parallel' : 'Sequential';
  const runLabel = activeMode === 'cpu'
    ? `CPU · ${execLabel}`
    : (activeMode === 'cuda' ? 'CUDA GPU' : 'Integrated GPU');
  $('progressFill').style.width = '0%';
  $('progressText').textContent = `Running Python (${runLabel}): 0 / ${total}`;

  const opsList = Object.entries(opsSnapshot).filter(([, v]) => v).map(([k]) => k).join(',');
  const sizeArg = opsSnapshot.resize ? targetPresetSnapshot : 'original';
  const tWallStart = performance.now();

  return new Promise((resolve, reject) => {
    const sseUrl = `/api/python/process?sessionId=${encodeURIComponent(sessionId)}&mode=${activeMode}&ops=${encodeURIComponent(opsList)}&size=${encodeURIComponent(sizeArg)}&parallel=${isParallel ? '1' : '0'}`;
    const es = new EventSource(sseUrl);
    state.activeEventSource = es;
    let settled = false;
    let lastDone = 0;

    const cleanup = () => {
      if (pollTimer) {
        clearInterval(pollTimer);
        pollTimer = null;
      }
      if (es) es.close();
      if (state.activeEventSource === es) state.activeEventSource = null;
    };

    const finishDone = (msg) => {
      if (settled) return;
      settled = true;
      cleanup();
      const perArr = Array.isArray(msg.perImageMs) ? msg.perImageMs : [];
      const clientWallMs = performance.now() - tWallStart;
      const pythonWallMs = Number(msg.wallMs) || 0;
      resolve({
        count: msg.count,
        totalMs: msg.totalMs,
        wallMs: Math.max(pythonWallMs, clientWallMs),
        uploadMs,
        deviceName: msg.deviceName,
        execMeta: msg.execMeta || null,
        stats: msg.stats || computeSeriesStats(perArr),
        perImageMs: perArr,
        sessionId,
      });
    };

    const finishError = (errMsg) => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(new Error(errMsg || 'Python processing failed'));
    };

    const applyProgress = (doneVal, totalVal, statusText) => {
      if (settled) return;
      if (doneVal > 0 && doneVal >= lastDone) {
        lastDone = doneVal;
        const tot = totalVal || total;
        const pct = Math.round((doneVal / tot) * 100);
        $('progressFill').style.width = `${pct}%`;
        $('progressText').textContent = `Processing Python (${runLabel}): ${doneVal} / ${tot}`;
      } else if (statusText && lastDone === 0) {
        $('progressText').textContent = statusText;
      }
    };

    let pollTimer = setInterval(async () => {
      if (settled) return;
      if (state.cancelRequested) {
        settled = true;
        cleanup();
        resolve(null);
        return;
      }
      try {
        const res = await fetch(`/api/python/progress?sessionId=${encodeURIComponent(sessionId)}&includeResult=1`);
        if (!res.ok || settled) return;
        const p = await res.json();
        if (!p.found || settled) return;
        applyProgress(p.done, p.total, p.status);
        if (p.finished) {
          if (p.error) finishError(p.error);
          else if (p.result) finishDone(p.result);
        }
      } catch {
        // Ignore transient poll errors while SSE/backend runs
      }
    }, 900);

    es.onmessage = (e) => {
      let msg;
      try {
        msg = JSON.parse(e.data);
      } catch {
        return;
      }
      if (msg.type === 'status') {
        applyProgress(0, total, msg.message || `Initializing ${activeMode.toUpperCase()}...`);
      } else if (msg.type === 'progress') {
        applyProgress(msg.done, msg.total, '');
      } else if (msg.type === 'done') {
        finishDone(msg);
      } else if (msg.type === 'error') {
        finishError(msg.error);
      }
    };

    es.onerror = async () => {
      if (settled) return;
      if (state.cancelRequested) {
        settled = true;
        cleanup();
        resolve(null);
        return;
      }
      try {
        const res = await fetch(`/api/python/progress?sessionId=${encodeURIComponent(sessionId)}&includeResult=1`);
        if (res.ok) {
          const p = await res.json();
          if (p.found && p.finished && p.result) {
            finishDone(p.result);
            return;
          }
          if (p.found && !p.finished) {
            // Backend is still running; let polling carry completion cleanly
            es.close();
            if (state.activeEventSource === es) state.activeEventSource = null;
            return;
          }
        }
      } catch {
        // Fall through to error
      }
      finishError('Lost connection to Python processor');
    };
  });
}

async function runEngineOnce(activeEngine, mode, opsSnapshot, targetPresetSnapshot, isParallel) {
  const pythonMode = mode === 'cpu'
    ? 'cpu'
    : (activeEngine === 'nvidia' ? 'cuda' : 'integrated');
  const summary = await runPythonPipeline(pythonMode, opsSnapshot, targetPresetSnapshot, isParallel);
  if (!summary) return null;
  summary.resLabel = opsSnapshot.resize && targetPresetSnapshot !== 'original'
    ? targetPresetSnapshot.replace('x', '×')
    : 'Original';
  return summary;
}

async function processFolder(runBoth = false) {
  if (state.isProcessing) {
    state.cancelRequested = true;
    if (state.activeEventSource) {
      state.activeEventSource.close();
      state.activeEventSource = null;
    }
    if (state.pythonSessionId) {
      fetch(`/api/python/cancel?sessionId=${encodeURIComponent(state.pythonSessionId)}`, { method: 'POST' }).catch(() => {});
    }
    return;
  }
  if (state.files.length === 0) return;

  const anyOp = Object.values(state.operations).some(Boolean);
  if (!anyOp) {
    alert('Enable at least one operation (Resize, Grayscale, Gaussian 5×5, or Sobel Edge).');
    return;
  }

  const cpuIsParallel = state.parallelMode === 'parallel';
  const cpuExecLabel = cpuIsParallel ? 'Parallel' : 'Sequential';
  const activeMode = state.device;
  const activeEngine = state.engine;
  const needsGpu = runBoth || activeMode === 'gpu';
  const hasCuda = Boolean(state.systemInfo.cudaAvailable);
  const hasIntegrated = Boolean(state.systemInfo.integratedGpuAvailable);
  const execTypeLabel = runBoth
    ? (cpuIsParallel ? 'CPU Par vs GPU' : 'CPU Seq vs GPU')
    : (activeMode === 'gpu' ? (activeEngine === 'nvidia' ? 'CUDA' : 'Integrated') : cpuExecLabel);

  if (!state.systemInfo.pythonReady) {
    alert('Python OpenCV backend was not detected on this server.');
    return;
  }
  if (needsGpu) {
    if (activeEngine === 'nvidia' && !hasCuda) {
      alert(hasIntegrated
        ? 'NVIDIA CUDA GPU is not available on this server. Switch GPU toggle to Integrated.'
        : 'No hardware GPU (CUDA or Integrated) was detected on this server.');
      return;
    }
    if (activeEngine === 'integrated' && !hasIntegrated) {
      alert(hasCuda
        ? 'No Integrated GPU hardware is available on this server. Switch GPU toggle to CUDA.'
        : 'No hardware GPU (CUDA or Integrated) was detected on this server.');
      return;
    }
  }

  const opsSnapshot = { ...state.operations };
  const targetPresetSnapshot = state.targetPreset;

  state.isProcessing = true;
  state.cancelRequested = false;

  const activeBtn = runBoth ? $('processBothBtn') : $('processBtn');
  const activeBtnText = runBoth ? $('processBothBtnText') : $('processBtnText');
  const otherBtn = runBoth ? $('processBtn') : $('processBothBtn');

  activeBtn.classList.add('cancel-mode');
  activeBtnText.textContent = 'Cancel';
  otherBtn.disabled = true;
  $('uploadFolderBtn').disabled = true;
  $('clearFolderBtn').disabled = true;
  $('progressOverlay').style.display = 'flex';
  $('outputEmpty').style.display = 'none';
  $('progressFill').style.width = '0%';
  $('resultsModePill').textContent = runBoth
    ? `Running ${execTypeLabel}...`
    : (activeMode === 'gpu' ? `Running GPU (${execTypeLabel})...` : `Running CPU (${execTypeLabel})...`);
  $('resultsModePill').className = 'count-pill orange';

  const makeServerHardwareSnapshot = () => ({
    cpuModel: state.systemInfo.cpuModel || null,
    cpuCores: state.systemInfo.cpuCores || null,
    totalMemoryGB: state.systemInfo.totalMemoryGB || null,
    cudaDeviceName: state.systemInfo.cudaDeviceName || null,
    cudaSms: state.systemInfo.cudaSms || null,
    webglRenderer: state.systemInfo.integratedDeviceName || null,
  });

  try {
    if (runBoth) {
      $('resultsModePill').textContent = `Step 1/2 · Server CPU (${cpuExecLabel})...`;
      const cpuSummary = await runEngineOnce(activeEngine, 'cpu', opsSnapshot, targetPresetSnapshot, cpuIsParallel);
      if (!cpuSummary || state.cancelRequested || cpuSummary.count === 0) return;

      $('resultsModePill').textContent = `Step 2/2 · Server GPU (${activeEngine === 'nvidia' ? 'CUDA' : 'Integrated'})...`;
      const gpuSummary = await runEngineOnce(activeEngine, 'gpu', opsSnapshot, targetPresetSnapshot, true);
      if (!gpuSummary || state.cancelRequested || gpuSummary.count === 0) return;

      const count = gpuSummary.count;
      const cpuFps = (count * 1000) / Math.max(cpuSummary.totalMs, 0.001);
      const gpuFps = (count * 1000) / Math.max(gpuSummary.totalMs, 0.001);
      const cpuWallMs = cpuSummary.wallMs || cpuSummary.totalMs;
      const gpuWallMs = gpuSummary.wallMs || gpuSummary.totalMs;
      const speedup = cpuSummary.totalMs / Math.max(gpuSummary.totalMs, 0.001);
      const wallSpeedup = cpuWallMs / Math.max(gpuWallMs, 0.001);
      const fasterPct = ((1 - gpuSummary.totalMs / Math.max(cpuSummary.totalMs, 0.001)) * 100).toFixed(1);
      const engineLabel = activeEngine === 'nvidia' ? 'OpenCV CPU vs NVIDIA CUDA' : 'OpenCV CPU vs Server Integrated GPU';

      state.hasResults = true;
      state.resultRunMeta = {
        engine: activeEngine,
        mode: 'gpu',
        executionType: execTypeLabel,
        ops: opsSnapshot,
        targetPreset: targetPresetSnapshot,
        count,
        totalMs: gpuSummary.totalMs,
        sessionId: gpuSummary.sessionId || null,
        deviceName: gpuSummary.deviceName,
        resLabel: gpuSummary.resLabel,
      };

      $('resultsModePill').textContent = execTypeLabel;
      $('resultsModePill').className = 'count-pill green';

      const eff = computeEfficiencyDisplay(speedup, {
        gpuExecMeta: gpuSummary.execMeta || null,
        hardware: state.systemInfo,
      }, `${engineLabel} ${gpuSummary.deviceName}`);

      $('metricCompute').textContent = formatDuration(gpuSummary.totalMs);
      $('metricComputeSub').textContent = `CPU ${formatDuration(cpuSummary.totalMs)}`;
      $('metricSpeedup').textContent = `${speedup.toFixed(2)}×`;
      $('metricCompareSub').textContent = speedup >= 1
        ? `Wall ${wallSpeedup.toFixed(2)}× · ${fasterPct}% faster`
        : `Wall ${wallSpeedup.toFixed(2)}× · ${(1 / speedup).toFixed(2)}× CPU edge`;
      $('metricEfficiency').textContent = eff.value;
      $('metricEfficiencySub').textContent = eff.sub;
      $('metricTime').textContent = formatDuration(gpuWallMs);
      $('metricWallSub').textContent = `CPU ${formatDuration(cpuWallMs)} · ${count}i`;
      $('metricFps').textContent = `${gpuFps.toFixed(1)} FPS`;
      $('metricMode').textContent = `CPU ${cpuFps.toFixed(1)} FPS`;

      const initialIdx = state.inputIndex < count ? state.inputIndex : 0;
      await showResultPreview(initialIdx);

      const resp = await fetch('/api/benchmarks', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          folderName: state.folderName || 'Selected Files',
          imageCount: count,
          mode: 'COMPARE',
          executionType: execTypeLabel,
          engine: engineLabel,
          deviceName: `CPU: ${cpuSummary.deviceName} · GPU: ${gpuSummary.deviceName}`,
          cpuDeviceName: cpuSummary.deviceName,
          gpuDeviceName: gpuSummary.deviceName,
          resolution: gpuSummary.resLabel,
          operations: getOpsLabels(opsSnapshot),
          totalMs: gpuSummary.totalMs,
          wallMs: gpuWallMs,
          cpuTotalMs: cpuSummary.totalMs,
          gpuTotalMs: gpuSummary.totalMs,
          cpuWallMs,
          gpuWallMs,
          speedup,
          stats: gpuSummary.stats || null,
          cpuStats: cpuSummary.stats || null,
          gpuStats: gpuSummary.stats || null,
          cpuExecMeta: cpuSummary.execMeta || null,
          gpuExecMeta: gpuSummary.execMeta || null,
          hardware: makeServerHardwareSnapshot(),
          cpuPerImageMs: cpuSummary.perImageMs || [],
          gpuPerImageMs: gpuSummary.perImageMs || [],
        }),
      });
      if (resp.ok) {
        const data = await resp.json();
        state.history = data.history || [];
        state.selectedHistoryId = state.history[0]?.id ?? null;
        renderHistoryPage();
      }
      return;
    }

    // Single-Mode Server Run (OpenCV CPU Sequential/Parallel OR Server GPU)
    const runParallel = activeMode === 'gpu' ? true : cpuIsParallel;
    const summary = await runEngineOnce(activeEngine, activeMode, opsSnapshot, targetPresetSnapshot, runParallel);
    if (!summary || summary.count === 0) return;

    state.hasResults = true;
    state.resultRunMeta = {
      engine: activeEngine,
      mode: activeMode,
      executionType: execTypeLabel,
      ops: opsSnapshot,
      targetPreset: targetPresetSnapshot,
      count: summary.count,
      totalMs: summary.totalMs,
      sessionId: summary.sessionId || null,
      deviceName: summary.deviceName,
      resLabel: summary.resLabel,
    };

    const wallMs = summary.wallMs || summary.totalMs;
    const fps = (summary.count * 1000) / Math.max(summary.totalMs, 0.001);
    const wallFps = (summary.count * 1000) / Math.max(wallMs, 0.001);
    const engineLabel = activeMode === 'gpu'
      ? (activeEngine === 'nvidia' ? 'NVIDIA CUDA' : 'Server Integrated GPU')
      : 'Server OpenCV CPU';

    $('resultsModePill').textContent = activeMode === 'gpu' ? engineLabel : `${engineLabel} · ${execTypeLabel}`;
    $('resultsModePill').className = 'count-pill green';

    $('metricCompute').textContent = formatDuration(summary.totalMs);
    $('metricComputeSub').textContent = 'Pure kernel / filter';
    $('metricSpeedup').textContent = '—';
    $('metricCompareSub').textContent = 'Single mode run';
    $('metricEfficiency').textContent = '—';
    $('metricEfficiencySub').textContent = 'Use Process Both';
    $('metricTime').textContent = formatDuration(wallMs);
    $('metricWallSub').textContent = `${summary.count} imgs · ${summary.resLabel}`;
    $('metricFps').textContent = `${fps.toFixed(1)} FPS`;
    $('metricMode').textContent = `Wall ${wallFps.toFixed(1)} FPS`;

    const initialIdx = state.inputIndex < summary.count ? state.inputIndex : 0;
    await showResultPreview(initialIdx);

    const resp = await fetch('/api/benchmarks', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        folderName: state.folderName || 'Selected Files',
        imageCount: summary.count,
        mode: activeMode.toUpperCase(),
        executionType: execTypeLabel,
        engine: engineLabel,
        deviceName: summary.deviceName,
        resolution: summary.resLabel,
        operations: getOpsLabels(opsSnapshot),
        totalMs: summary.totalMs,
        wallMs: summary.wallMs || null,
        speedup: null,
        stats: summary.stats || null,
        execMeta: summary.execMeta || null,
        hardware: makeServerHardwareSnapshot(),
        perImageMs: summary.perImageMs || [],
      }),
    });
    if (resp.ok) {
      const data = await resp.json();
      state.history = data.history || [];
      state.selectedHistoryId = state.history[0]?.id ?? null;
      renderHistoryPage();
    }
  } catch (err) {
    alert(err.message || 'Processing error');
  } finally {
    $('progressOverlay').style.display = 'none';
    state.isProcessing = false;
    state.cancelRequested = false;
    $('processBtn').classList.remove('cancel-mode');
    $('processBothBtn').classList.remove('cancel-mode');
    $('processBtnText').textContent = 'Process';
    $('processBothBtnText').textContent = 'Process Both';
    $('processBtn').disabled = state.files.length === 0;
    $('processBothBtn').disabled = state.files.length === 0;
    $('uploadFolderBtn').disabled = false;
    $('clearFolderBtn').disabled = false;
  }
}

async function saveWholeFolder() {
  if (!state.hasResults || !state.resultRunMeta || !state.resultRunMeta.sessionId) return;
  const meta = state.resultRunMeta;
  const total = meta.count;
  const folderClean = (state.folderName || 'processed').replace(/[^a-zA-Z0-9_-]/g, '_');

  const btn = $('saveFolderBtn');
  const btnText = $('saveFolderBtnText');
  btn.disabled = true;

  try {
    if (typeof window.showDirectoryPicker === 'function') {
      let dirHandle;
      try {
        dirHandle = await window.showDirectoryPicker({ mode: 'readwrite' });
      } catch (err) {
        if (err.name === 'AbortError') return;
        throw err;
      }

      const subDir = await dirHandle.getDirectoryHandle(`Parasight_${folderClean}_${meta.mode}`, { create: true });

      for (let i = 0; i < total; i++) {
        btnText.textContent = `Saving ${i + 1}/${total}...`;
        const baseName = (state.files[i]?.name || `img_${i}`).replace(/\.[^.]+$/, '');
        const outName = `${String(i + 1).padStart(4, '0')}_${baseName}.png`;

        const res = await fetch(`/api/python/preview?sessionId=${encodeURIComponent(meta.sessionId)}&index=${i}`);
        const pngBytes = new Uint8Array(await res.arrayBuffer());

        const fileHandle = await subDir.getFileHandle(outName, { create: true });
        const writable = await fileHandle.createWritable();
        await writable.write(pngBytes);
        await writable.close();
      }

      btnText.textContent = 'Saved!';
      setTimeout(() => { btnText.textContent = 'Save Folder'; }, 1800);
      return;
    }

    window.location.href = `/api/python/download-zip?sessionId=${encodeURIComponent(meta.sessionId)}&folderName=${encodeURIComponent(folderClean)}`;
  } finally {
    btn.disabled = false;
    if (btnText.textContent !== 'Saved!') btnText.textContent = 'Save Folder';
  }
}

function showPage(page) {
  const isHistory = page === 'history';
  state.activePage = isHistory ? 'history' : 'workspace';
  $('workspaceGrid').style.display = isHistory ? 'none' : 'grid';
  $('historyPage').style.display = isHistory ? 'flex' : 'none';
  $('historyBtnDefault').style.display = isHistory ? 'none' : 'inline-flex';
  $('historyBtnBack').style.display = isHistory ? 'inline-flex' : 'none';
  $('historyBtn').title = isHistory ? 'Back to Workspace' : 'View Processing History & Graphs';
  hideGraphTooltip();

  if (isHistory) {
    renderHistoryPage(true);
  }
}

function openHistoryPage() {
  showPage('history');
}

function closeHistoryPage() {
  showPage('workspace');
}

function applyThemeUI() {
  $('spaShell').classList.toggle('dark-theme', state.isDark);
  $('iconMoon').style.display = state.isDark ? 'none' : 'block';
  $('iconSun').style.display = state.isDark ? 'block' : 'none';
  if (state.activePage === 'history') {
    renderSelectedHistoryDetails();
  }
}

// -------------------------------------------------------------
// PERFORMANCE GRAPHS (PURE HiDPI CANVAS RENDERER)
// -------------------------------------------------------------
const chartHitMaps = {
  perImage: null,
  comparison: null,
  activeRun: null,
  hoverIdx: null,
};

function hideGraphTooltip() {
  const tip = $('graphsTooltip');
  if (tip) tip.style.display = 'none';
  if (chartHitMaps.hoverIdx !== null && chartHitMaps.activeRun) {
    chartHitMaps.hoverIdx = null;
    drawPerImageChart(chartHitMaps.activeRun, null);
  }
}

function getChartTheme() {
  const styles = getComputedStyle($('spaShell'));
  return {
    textPrimary: styles.getPropertyValue('--text-primary').trim() || '#1C1E21',
    textSecondary: styles.getPropertyValue('--text-secondary').trim() || '#6E7278',
    textMuted: styles.getPropertyValue('--text-muted').trim() || '#9EA2A8',
    borderColor: styles.getPropertyValue('--border-color').trim() || '#EAE9E2',
    borderSubtle: styles.getPropertyValue('--border-subtle').trim() || '#F0EFEA',
    borderMedium: styles.getPropertyValue('--border-hover').trim() || '#D4D3CC',
    bgCard: styles.getPropertyValue('--bg-card').trim() || '#FFFFFF',
    bgSubtle: styles.getPropertyValue('--bg-subtle').trim() || '#F9F9F7',
    cpu: '#3B82F6',
    cpuFill: state.isDark ? 'rgba(59, 130, 246, 0.22)' : 'rgba(59, 130, 246, 0.14)',
    gpu: '#E88338',
    gpuFill: state.isDark ? 'rgba(232, 131, 56, 0.24)' : 'rgba(232, 131, 56, 0.16)',
  };
}

function setupHiDpiCanvas(canvas) {
  const wrap = canvas.parentElement;
  const rect = wrap.getBoundingClientRect();
  const width = Math.max(240, Math.floor(rect.width));
  const height = Math.max(180, Math.floor(rect.height));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);

  if (canvas.width !== Math.floor(width * dpr) || canvas.height !== Math.floor(height * dpr)) {
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return { ctx, width, height };
}

function normalizeRunRecord(raw) {
  const folderName = raw.folderName || raw.fileName || 'Folder';
  const imageCount = Math.max(1, Number(raw.imageCount || raw.iterations || 1));
  const mode = String(
    raw.mode || (raw.gpuMs > 0 && raw.cpuMs > 0 ? 'COMPARE' : raw.gpuMs > 0 ? 'GPU' : 'CPU')
  ).toUpperCase();
  const isCompare = mode === 'COMPARE';
  const execType = raw.executionType || 'Parallel';
  const engine = raw.engine || (mode === 'GPU' ? 'Integrated GPU' : 'CPU Sequential');

  const cpuTotalMs = isCompare ? Number(raw.cpuTotalMs ?? raw.cpuMs ?? 0) : (mode === 'CPU' ? Number(raw.totalMs ?? raw.cpuMs ?? 0) : null);
  const gpuTotalMs = isCompare ? Number(raw.gpuTotalMs ?? raw.gpuMs ?? 0) : (mode === 'GPU' ? Number(raw.totalMs ?? raw.gpuMs ?? 0) : null);
  const totalMs = Number(raw.totalMs ?? gpuTotalMs ?? cpuTotalMs ?? 0);

  const cpuWallMs = isCompare ? Number(raw.cpuWallMs ?? cpuTotalMs ?? 0) : (mode === 'CPU' ? Number(raw.wallMs ?? totalMs) : null);
  const gpuWallMs = isCompare ? Number(raw.gpuWallMs ?? gpuTotalMs ?? 0) : (mode === 'GPU' ? Number(raw.wallMs ?? totalMs) : null);
  const wallMs = Number(raw.wallMs ?? gpuWallMs ?? cpuWallMs ?? totalMs);

  const cpuMsPerImg = cpuTotalMs !== null ? Number(raw.cpuMsPerImg ?? (cpuTotalMs / imageCount)) : null;
  const gpuMsPerImg = gpuTotalMs !== null ? Number(raw.gpuMsPerImg ?? (gpuTotalMs / imageCount)) : null;
  const msPerImg = Number(raw.msPerImg ?? (totalMs / imageCount));

  const cpuFps = cpuTotalMs !== null ? Number(raw.cpuFps ?? ((imageCount * 1000) / Math.max(0.001, cpuTotalMs))) : null;
  const gpuFps = gpuTotalMs !== null ? Number(raw.gpuFps ?? ((imageCount * 1000) / Math.max(0.001, gpuTotalMs))) : null;
  const fps = Number(raw.fps ?? ((imageCount * 1000) / Math.max(0.001, totalMs)));
  const speedup = isCompare && cpuTotalMs && gpuTotalMs ? Number(raw.speedup ?? (cpuTotalMs / gpuTotalMs)) : null;
  const wallSpeedup = isCompare && cpuWallMs && gpuWallMs ? Number(raw.wallSpeedup ?? (cpuWallMs / gpuWallMs)) : null;

  return {
    raw,
    id: raw.id,
    folderName,
    imageCount,
    mode,
    isCompare,
    execType,
    engine,
    totalMs,
    wallMs,
    msPerImg,
    fps,
    cpuTotalMs,
    gpuTotalMs,
    cpuWallMs,
    gpuWallMs,
    cpuMsPerImg,
    gpuMsPerImg,
    cpuFps,
    gpuFps,
    speedup,
    wallSpeedup,
    perImageMs: Array.isArray(raw.perImageMs) && raw.perImageMs.length ? raw.perImageMs : null,
    cpuPerImageMs: Array.isArray(raw.cpuPerImageMs) && raw.cpuPerImageMs.length ? raw.cpuPerImageMs : null,
    gpuPerImageMs: Array.isArray(raw.gpuPerImageMs) && raw.gpuPerImageMs.length ? raw.gpuPerImageMs : null,
  };
}

function niceUpperBound(maxVal) {
  if (!Number.isFinite(maxVal) || maxVal <= 0) return 1;
  const mag = Math.pow(10, Math.floor(Math.log10(maxVal)));
  const norm = maxVal / mag;
  if (norm <= 1.2) return 1.2 * mag;
  if (norm <= 1.5) return 1.5 * mag;
  if (norm <= 2) return 2 * mag;
  if (norm <= 2.5) return 2.5 * mag;
  if (norm <= 3) return 3 * mag;
  if (norm <= 5) return 5 * mag;
  if (norm <= 8) return 8 * mag;
  return 10 * mag;
}

function formatAxisMs(v) {
  if (v === 0) return '0';
  if (v >= 100) return `${Math.round(v)}`;
  if (v >= 10) return v.toFixed(1);
  if (v >= 1) return v.toFixed(2);
  return v.toFixed(2);
}

function drawPerImageChart(run, hoverSampleIdx = null) {
  const canvas = $('perImageChartCanvas');
  const { ctx, width, height } = setupHiDpiCanvas(canvas);
  const theme = getChartTheme();
  const isLog = state.graphScale === 'log';

  const seriesList = [];
  if (run.isCompare) {
    if (run.cpuPerImageMs) {
      seriesList.push({
        key: 'cpu',
        label: `CPU · ${run.cpuMsPerImg.toFixed(2)} ms avg`,
        color: theme.cpu,
        fill: theme.cpuFill,
        values: run.cpuPerImageMs,
        avg: run.cpuMsPerImg,
      });
    }
    if (run.gpuPerImageMs) {
      seriesList.push({
        key: 'gpu',
        label: `GPU · ${run.gpuMsPerImg.toFixed(2)} ms avg`,
        color: theme.gpu,
        fill: theme.gpuFill,
        values: run.gpuPerImageMs,
        avg: run.gpuMsPerImg,
      });
    }
  } else if (run.perImageMs) {
    const isGpu = run.mode === 'GPU';
    const peak = Math.max(...run.perImageMs);
    seriesList.push({
      key: isGpu ? 'gpu' : 'cpu',
      label: `${run.mode} ${run.execType} · ${run.msPerImg.toFixed(2)} ms avg · ${peak.toFixed(2)} ms max`,
      color: isGpu ? theme.gpu : theme.cpu,
      fill: isGpu ? theme.gpuFill : theme.cpuFill,
      values: run.perImageMs,
      avg: run.msPerImg,
    });
  }

  $('perImageChartSub').textContent = run.isCompare
    ? `${run.folderName} · ${run.imageCount} images (${run.execType}, ${isLog ? 'Log' : 'Linear'} scale)`
    : `${run.folderName} · ${run.imageCount} images on ${run.engine} (${run.execType})`;

  $('perImageLegend').innerHTML = seriesList.length
    ? seriesList
        .map(
          (s) =>
            `<span class="chart-legend-item"><span class="chart-swatch" style="background:${s.color};"></span>${escapeHtml(s.label)}</span>`
        )
        .join('')
    : '<span class="chart-legend-item">Trace not saved on older run</span>';

  if (!seriesList.length) {
    ctx.fillStyle = theme.textMuted;
    ctx.font = '700 13.5px "Plus Jakarta Sans", sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('Per-image timing trace was not saved for this older run.', width / 2, height / 2 - 12);
    ctx.font = '500 12px "Plus Jakarta Sans", sans-serif';
    ctx.fillText(
      `Recorded average: ${run.isCompare ? `CPU ${run.cpuMsPerImg.toFixed(2)} ms · GPU ${run.gpuMsPerImg.toFixed(2)} ms` : `${run.msPerImg.toFixed(2)} ms / img`}`,
      width / 2,
      height / 2 + 12
    );
    chartHitMaps.perImage = null;
    return;
  }

  const pointCount = Math.max(...seriesList.map((s) => s.values.length));
  const allVals = seriesList.flatMap((s) => s.values);
  const rawMax = Math.max(...allVals, 0.05);
  const rawMinPositive = Math.min(...allVals.filter((v) => v > 0), 0.05);

  const pad = { top: 18, right: 22, bottom: 34, left: 60 };
  const plotW = Math.max(40, width - pad.left - pad.right);
  const plotH = Math.max(40, height - pad.top - pad.bottom);

  let yMinLog = 0;
  let yMaxLog = 1;
  let yMaxLin = 1;
  const ticks = [];

  if (isLog) {
    const minExp = Math.floor(Math.log10(Math.max(0.01, rawMinPositive)));
    const maxExp = Math.ceil(Math.log10(Math.max(0.1, rawMax * 1.1)));
    yMinLog = minExp;
    yMaxLog = Math.max(minExp + 1, maxExp);
    for (let e = yMinLog; e <= yMaxLog; e++) {
      ticks.push(Math.pow(10, e));
    }
  } else {
    yMaxLin = niceUpperBound(rawMax * 1.12);
    const step = yMaxLin / 4;
    for (let i = 0; i <= 4; i++) {
      ticks.push(i * step);
    }
  }

  const yToPx = (val) => {
    if (isLog) {
      const clamped = Math.max(Math.pow(10, yMinLog), val);
      const t = (Math.log10(clamped) - yMinLog) / (yMaxLog - yMinLog);
      return pad.top + plotH - Math.max(0, Math.min(1, t)) * plotH;
    }
    const t = val / Math.max(yMaxLin, 1e-6);
    return pad.top + plotH - Math.max(0, Math.min(1, t)) * plotH;
  };

  const xToPx = (idx, len) => {
    if (len <= 1) return pad.left + plotW / 2;
    return pad.left + (idx / (len - 1)) * plotW;
  };

  // Horizontal grid + Y labels
  ctx.lineWidth = 1;
  ctx.font = '500 11px "JetBrains Mono", monospace';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';

  ticks.forEach((tv, idx) => {
    const py = yToPx(tv);
    ctx.strokeStyle = idx === 0 ? theme.borderMedium : theme.borderSubtle;
    ctx.beginPath();
    ctx.moveTo(pad.left, py);
    ctx.lineTo(pad.left + plotW, py);
    ctx.stroke();

    ctx.fillStyle = theme.textMuted;
    ctx.fillText(`${formatAxisMs(tv)} ms`, pad.left - 8, py);
  });

  // X-axis frame ticks mapped accurately back to actual image indices (1..imageCount)
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  ctx.font = '600 11px "JetBrains Mono", monospace';
  const xTickSlots = Math.min(6, Math.max(2, pointCount));
  for (let i = 0; i < xTickSlots; i++) {
    const ratio = xTickSlots === 1 ? 0 : i / (xTickSlots - 1);
    const px = pad.left + ratio * plotW;
    const frameNum = Math.max(1, Math.round(1 + ratio * (run.imageCount - 1)));
    ctx.fillStyle = theme.textMuted;
    ctx.fillText(`#${frameNum}`, px, pad.top + plotH + 10);
  }

  // Average dashed reference lines + Series area/stroke
  seriesList.forEach((s) => {
    const avgY = yToPx(s.avg);
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = s.color;
    ctx.globalAlpha = 0.55;
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(pad.left, avgY);
    ctx.lineTo(pad.left + plotW, avgY);
    ctx.stroke();
    ctx.restore();

    const len = s.values.length;
    if (len >= 2) {
      ctx.beginPath();
      s.values.forEach((v, idx) => {
        const px = xToPx(idx, len);
        const py = yToPx(v);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.lineTo(xToPx(len - 1, len), pad.top + plotH);
      ctx.lineTo(xToPx(0, len), pad.top + plotH);
      ctx.closePath();
      ctx.fillStyle = s.fill;
      ctx.fill();
    }

    ctx.beginPath();
    s.values.forEach((v, idx) => {
      const px = xToPx(idx, len);
      const py = yToPx(v);
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2.2;
    ctx.lineJoin = 'round';
    ctx.stroke();

    if (len <= 36) {
      ctx.fillStyle = s.color;
      s.values.forEach((v, idx) => {
        ctx.beginPath();
        ctx.arc(xToPx(idx, len), yToPx(v), 3, 0, Math.PI * 2);
        ctx.fill();
      });
    }
  });

  // Active hover crosshair + highlighted points
  if (hoverSampleIdx !== null && pointCount > 0) {
    const clampedIdx = Math.max(0, Math.min(pointCount - 1, hoverSampleIdx));
    const hx = xToPx(clampedIdx, pointCount);
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = theme.borderMedium;
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(hx, pad.top);
    ctx.lineTo(hx, pad.top + plotH);
    ctx.stroke();
    ctx.restore();

    seriesList.forEach((s) => {
      const len = s.values.length;
      const idx = Math.min(len - 1, Math.round((clampedIdx / Math.max(1, pointCount - 1)) * (len - 1)));
      const px = xToPx(idx, len);
      const py = yToPx(s.values[idx]);
      ctx.fillStyle = theme.bgCard;
      ctx.beginPath();
      ctx.arc(px, py, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 2.5;
      ctx.stroke();
    });
  }

  chartHitMaps.perImage = {
    pad,
    plotW,
    plotH,
    pointCount,
    imageCount: run.imageCount,
    seriesList,
  };
}

function drawComparisonChart(run) {
  const canvas = $('comparisonChartCanvas');
  const { ctx, width, height } = setupHiDpiCanvas(canvas);
  const theme = getChartTheme();

  if (run.isCompare) {
    $('comparisonChartTitle').textContent = 'CPU vs GPU Breakdown';
    const speedSummary = run.speedup
      ? (run.speedup >= 1
        ? `${run.speedup.toFixed(2)}× faster on GPU`
        : `${(1 / run.speedup).toFixed(2)}× faster on CPU (I/O-bound)`)
      : 'Side-by-side comparison';
    $('comparisonChartSub').textContent = `${run.folderName} · ${run.execType} · ${speedSummary}`;
    $('comparisonLegend').innerHTML = `
      <span class="chart-legend-item"><span class="chart-swatch" style="background:${theme.cpu};"></span>CPU</span>
      <span class="chart-legend-item"><span class="chart-swatch" style="background:${theme.gpu};"></span>GPU</span>
    `;

    const outerPad = { top: 8, right: 8, bottom: 8, left: 8 };
    const panelGap = 14;
    const panelW = Math.max(80, (width - outerPad.left - outerPad.right - panelGap) / 2);
    const panelH = Math.max(120, height - outerPad.top - outerPad.bottom);

    const panels = [
      {
        title: 'Latency / Image',
        subtitle: 'Lower is faster',
        x0: outerPad.left,
        cpuVal: run.cpuMsPerImg,
        gpuVal: run.gpuMsPerImg,
        fmt: (v) => (v >= 100 ? `${v.toFixed(0)} ms` : `${v.toFixed(2)} ms`),
      },
      {
        title: 'Throughput',
        subtitle: 'Higher is faster',
        x0: outerPad.left + panelW + panelGap,
        cpuVal: run.cpuFps,
        gpuVal: run.gpuFps,
        fmt: (v) => `${v.toFixed(1)} FPS`,
      },
    ];

    const bars = [];

    panels.forEach((panel) => {
      // Subtle inset subpanel card
      ctx.fillStyle = theme.bgSubtle;
      ctx.strokeStyle = theme.borderColor;
      ctx.lineWidth = 1;
      ctx.beginPath();
      if (ctx.roundRect) {
        ctx.roundRect(panel.x0, outerPad.top, panelW, panelH, 10);
      } else {
        ctx.rect(panel.x0, outerPad.top, panelW, panelH);
      }
      ctx.fill();
      ctx.stroke();

      const plotTop = outerPad.top + 42;
      const plotBottom = outerPad.top + panelH - 42;
      const plotH = Math.max(40, plotBottom - plotTop);
      const innerPadX = 18;
      const innerW = panelW - innerPadX * 2;
      const panelMax = niceUpperBound(Math.max(panel.cpuVal, panel.gpuVal, 0.1) * 1.2);

      // Panel title
      ctx.fillStyle = theme.textPrimary;
      ctx.font = '700 12px "Plus Jakarta Sans", sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(panel.title, panel.x0 + panelW / 2, outerPad.top + 10);

      // Baseline & gridlines
      for (let g = 0; g <= 3; g++) {
        const y = plotBottom - (g / 3) * plotH;
        ctx.strokeStyle = g === 0 ? theme.borderMedium : theme.borderSubtle;
        ctx.beginPath();
        ctx.moveTo(panel.x0 + innerPadX, y);
        ctx.lineTo(panel.x0 + panelW - innerPadX, y);
        ctx.stroke();
      }

      const barW = Math.min(50, Math.max(22, innerW * 0.28));
      const spacing = Math.min(20, Math.max(10, innerW * 0.12));
      const startX = panel.x0 + (panelW - (barW * 2 + spacing)) / 2;

      const pair = [
        { label: 'CPU', val: panel.cpuVal, color: theme.cpu, x: startX, totalMs: run.cpuTotalMs, wallMs: run.cpuWallMs },
        { label: 'GPU', val: panel.gpuVal, color: theme.gpu, x: startX + barW + spacing, totalMs: run.gpuTotalMs, wallMs: run.gpuWallMs },
      ];

      pair.forEach((b) => {
        const h = Math.max(4, (b.val / panelMax) * plotH);
        const y = plotBottom - h;

        ctx.fillStyle = b.color;
        ctx.beginPath();
        if (ctx.roundRect) {
          ctx.roundRect(b.x, y, barW, h, [6, 6, 0, 0]);
        } else {
          ctx.rect(b.x, y, barW, h);
        }
        ctx.fill();

        ctx.fillStyle = theme.textPrimary;
        ctx.font = '700 11px "JetBrains Mono", monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'bottom';
        ctx.fillText(panel.fmt(b.val), b.x + barW / 2, y - 5);

        ctx.fillStyle = theme.textSecondary;
        ctx.font = '700 11.5px "Plus Jakarta Sans", sans-serif';
        ctx.textBaseline = 'top';
        ctx.fillText(b.label, b.x + barW / 2, plotBottom + 7);

        bars.push({
          x: b.x,
          y,
          w: barW,
          h,
          title: `${b.label} · ${panel.title}`,
          rows: [
            ['Latency/img', `${(b.label === 'CPU' ? run.cpuMsPerImg : run.gpuMsPerImg).toFixed(2)} ms`],
            ['Throughput', `${(b.label === 'CPU' ? run.cpuFps : run.gpuFps).toFixed(1)} FPS`],
            ['Compute', formatDuration(b.totalMs)],
            ['Wall Time', formatDuration(b.wallMs)],
          ],
        });
      });

      ctx.fillStyle = theme.textMuted;
      ctx.font = '500 10.5px "Plus Jakarta Sans", sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(panel.subtitle, panel.x0 + panelW / 2, plotBottom + 23);
    });

    chartHitMaps.comparison = { bars };
    return;
  }

  // Single-Run Mode -> Cross-Run Latency Comparison across up to 8 most recent History runs
  $('comparisonChartTitle').textContent = 'Cross-Run Latency Comparison';
  $('comparisonChartSub').textContent = 'Avg ms/img across recent saved runs (selected run highlighted)';
  $('comparisonLegend').innerHTML = `
    <span class="chart-legend-item"><span class="chart-swatch" style="background:${theme.gpu};"></span>GPU</span>
    <span class="chart-legend-item"><span class="chart-swatch" style="background:${theme.cpu};"></span>CPU</span>
  `;

  const recentRuns = state.history.slice(0, 8).map(normalizeRunRecord).reverse();
  const pad = { top: 22, right: 16, bottom: 44, left: 58 };
  const plotW = Math.max(40, width - pad.left - pad.right);
  const plotH = Math.max(40, height - pad.top - pad.bottom);

  const maxLatency = niceUpperBound(
    Math.max(
      0.1,
      ...recentRuns.map((r) => (r.isCompare ? Math.max(r.cpuMsPerImg, r.gpuMsPerImg) : r.msPerImg))
    ) * 1.15
  );

  // Grid lines
  ctx.lineWidth = 1;
  ctx.font = '500 11px "JetBrains Mono", monospace';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let i = 0; i <= 4; i++) {
    const val = (maxLatency * i) / 4;
    const py = pad.top + plotH - (i / 4) * plotH;
    ctx.strokeStyle = i === 0 ? theme.borderMedium : theme.borderSubtle;
    ctx.beginPath();
    ctx.moveTo(pad.left, py);
    ctx.lineTo(pad.left + plotW, py);
    ctx.stroke();

    ctx.fillStyle = theme.textMuted;
    ctx.fillText(`${formatAxisMs(val)} ms`, pad.left - 8, py);
  }

  const slotW = plotW / Math.max(1, recentRuns.length);
  const bars = [];

  recentRuns.forEach((r, idx) => {
    const isSelected = String(r.id) === String(run.id);
    const slotCenter = pad.left + idx * slotW + slotW / 2;

    if (r.isCompare) {
      const subBarW = Math.min(20, Math.max(9, slotW * 0.28));
      const gap = 4;
      const xCpu = slotCenter - subBarW - gap / 2;
      const xGpu = slotCenter + gap / 2;

      const items = [
        { val: r.cpuMsPerImg, bx: xCpu, color: theme.cpu },
        { val: r.gpuMsPerImg, bx: xGpu, color: theme.gpu },
      ];
      items.forEach((it) => {
        const bh = Math.max(3, (it.val / maxLatency) * plotH);
        const by = pad.top + plotH - bh;
        ctx.save();
        ctx.globalAlpha = isSelected ? 1 : 0.5;
        ctx.fillStyle = it.color;
        ctx.beginPath();
        if (ctx.roundRect) ctx.roundRect(it.bx, by, subBarW, bh, [4, 4, 0, 0]);
        else ctx.rect(it.bx, by, subBarW, bh);
        ctx.fill();
        ctx.restore();
      });

      const topY = pad.top + plotH - Math.max((r.cpuMsPerImg / maxLatency) * plotH, (r.gpuMsPerImg / maxLatency) * plotH);
      ctx.fillStyle = isSelected ? theme.textPrimary : theme.textMuted;
      ctx.font = `${isSelected ? '700' : '500'} 10px "JetBrains Mono", monospace`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillText(`${r.gpuMsPerImg.toFixed(1)}`, slotCenter, topY - 4);

      bars.push({
        x: xCpu,
        y: topY,
        w: subBarW * 2 + gap,
        h: pad.top + plotH - topY,
        title: `${r.folderName} (CPU vs GPU · ${r.execType})`,
        rows: [
          ['GPU Avg', `${r.gpuMsPerImg.toFixed(2)} ms/img`],
          ['CPU Avg', `${r.cpuMsPerImg.toFixed(2)} ms/img`],
          ['Speedup', r.speedup ? `${r.speedup.toFixed(2)}×` : '—'],
        ],
      });
    } else {
      const val = r.msPerImg;
      const barColor = r.mode === 'GPU' ? theme.gpu : theme.cpu;
      const barW = Math.min(40, Math.max(16, slotW * 0.52));
      const bx = slotCenter - barW / 2;
      const bh = Math.max(3, (val / maxLatency) * plotH);
      const by = pad.top + plotH - bh;

      ctx.save();
      ctx.globalAlpha = isSelected ? 1 : 0.45;
      ctx.fillStyle = barColor;
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(bx, by, barW, bh, [6, 6, 0, 0]);
      else ctx.rect(bx, by, barW, bh);
      ctx.fill();

      if (isSelected) {
        ctx.strokeStyle = theme.textPrimary;
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
      ctx.restore();

      ctx.fillStyle = isSelected ? theme.textPrimary : theme.textMuted;
      ctx.font = `${isSelected ? '700' : '500'} 10.5px "JetBrains Mono", monospace`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillText(`${val.toFixed(1)}`, slotCenter, by - 4);

      bars.push({
        x: bx,
        y: by,
        w: barW,
        h: bh,
        title: `${r.folderName} (${r.mode} · ${r.execType})`,
        rows: [
          ['Latency/img', `${r.msPerImg.toFixed(2)} ms`],
          ['Throughput', `${r.fps.toFixed(1)} FPS`],
          ['Compute', formatDuration(r.totalMs)],
          ['Wall Time', formatDuration(r.wallMs)],
        ],
      });
    }

    const modeTag = r.isCompare ? 'BOTH' : r.mode;
    const execShort = /seq/i.test(r.execType) ? 'Seq' : 'Par';
    ctx.fillStyle = isSelected ? theme.textPrimary : theme.textMuted;
    ctx.font = `${isSelected ? '700' : '600'} 10.5px "Plus Jakarta Sans", sans-serif`;
    ctx.textBaseline = 'top';
    ctx.fillText(`${modeTag}·${execShort}`, slotCenter, pad.top + plotH + 8);
    ctx.font = '500 9.5px "JetBrains Mono", monospace';
    ctx.fillText(`${r.imageCount}i`, slotCenter, pad.top + plotH + 22);
  });

  chartHitMaps.comparison = { bars };
}

function attachChartTooltips() {
  const tip = $('graphsTooltip');
  const perCanvas = $('perImageChartCanvas');
  const cmpCanvas = $('comparisonChartCanvas');

  const positionTooltip = (e) => {
    const pad = 14;
    const rect = tip.getBoundingClientRect();
    let left = e.clientX + pad;
    let top = e.clientY + pad;
    if (left + rect.width > window.innerWidth - 10) left = e.clientX - rect.width - pad;
    if (top + rect.height > window.innerHeight - 10) top = e.clientY - rect.height - pad;
    tip.style.left = `${Math.max(8, left)}px`;
    tip.style.top = `${Math.max(8, top)}px`;
  };

  perCanvas.addEventListener('mousemove', (e) => {
    const map = chartHitMaps.perImage;
    if (!map) {
      hideGraphTooltip();
      return;
    }
    const rect = perCanvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    if (
      x < map.pad.left ||
      x > map.pad.left + map.plotW ||
      y < map.pad.top ||
      y > map.pad.top + map.plotH
    ) {
      hideGraphTooltip();
      return;
    }

    const ratio = (x - map.pad.left) / Math.max(1, map.plotW);
    const sampleIdx = Math.max(0, Math.min(map.pointCount - 1, Math.round(ratio * (map.pointCount - 1))));
    const frameNum = Math.max(1, Math.round(1 + ratio * (map.imageCount - 1)));

    if (chartHitMaps.hoverIdx !== sampleIdx && chartHitMaps.activeRun) {
      chartHitMaps.hoverIdx = sampleIdx;
      drawPerImageChart(chartHitMaps.activeRun, sampleIdx);
    }

    const rowsHtml = map.seriesList
      .map((s) => {
        const idx = Math.min(s.values.length - 1, Math.round(ratio * (s.values.length - 1)));
        const val = s.values[idx];
        const name = s.key === 'cpu' ? 'CPU' : 'GPU';
        return `<div class="chart-tooltip-row"><span style="color:${s.color};font-weight:700;">${name}</span><span>${val.toFixed(2)} ms</span></div>`;
      })
      .join('');

    let extraHtml = '';
    if (map.seriesList.length === 2) {
      const cpuVal = map.seriesList[0].values[Math.min(map.seriesList[0].values.length - 1, sampleIdx)];
      const gpuVal = map.seriesList[1].values[Math.min(map.seriesList[1].values.length - 1, sampleIdx)];
      if (gpuVal > 0) {
        extraHtml = `<div class="chart-tooltip-row"><span>Speedup</span><span>${(cpuVal / gpuVal).toFixed(2)}×</span></div>`;
      }
    } else if (map.seriesList.length === 1) {
      const val = map.seriesList[0].values[sampleIdx];
      const delta = val - map.seriesList[0].avg;
      const sign = delta >= 0 ? '+' : '';
      extraHtml = `<div class="chart-tooltip-row"><span>vs Avg</span><span>${sign}${delta.toFixed(2)} ms</span></div>`;
    }

    tip.innerHTML = `<div class="chart-tooltip-title">Image #${frameNum}</div>${rowsHtml}${extraHtml}`;
    tip.style.display = 'block';
    positionTooltip(e);
  });

  perCanvas.addEventListener('mouseleave', hideGraphTooltip);

  cmpCanvas.addEventListener('mousemove', (e) => {
    const map = chartHitMaps.comparison;
    if (!map || !map.bars.length) {
      hideGraphTooltip();
      return;
    }
    const rect = cmpCanvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    const hit = map.bars.find((b) => x >= b.x - 4 && x <= b.x + b.w + 4 && y >= b.y - 12 && y <= b.y + b.h + 24);
    if (!hit) {
      hideGraphTooltip();
      return;
    }

    const rowsHtml = hit.rows
      .map(([k, v]) => `<div class="chart-tooltip-row"><span>${escapeHtml(k)}</span><span>${escapeHtml(v)}</span></div>`)
      .join('');
    tip.innerHTML = `<div class="chart-tooltip-title">${escapeHtml(hit.title)}</div>${rowsHtml}`;
    tip.style.display = 'block';
    positionTooltip(e);
  });

  cmpCanvas.addEventListener('mouseleave', hideGraphTooltip);
}

function renderHistoryPage(autoSelectLatest = false) {
  $('historyCountTag').textContent = String(state.history.length);
  const emptyEl = $('historyEmptyState');
  const layoutEl = $('historyLayout');
  const listEl = $('historyList');

  if (!state.history.length) {
    state.selectedHistoryId = null;
    emptyEl.style.display = 'block';
    layoutEl.style.display = 'none';
    $('historySidebarMeta').textContent = '0 runs';
    listEl.innerHTML = '';
    chartHitMaps.perImage = null;
    chartHitMaps.comparison = null;
    chartHitMaps.activeRun = null;
    chartHitMaps.hoverIdx = null;
    return;
  }

  emptyEl.style.display = 'none';
  layoutEl.style.display = 'grid';

  if (
    autoSelectLatest ||
    !state.history.some((h) => String(h.id) === String(state.selectedHistoryId))
  ) {
    state.selectedHistoryId = state.history[0].id;
  }

  const totalImages = state.history.reduce(
    (sum, raw) => sum + Number(raw.imageCount || raw.iterations || 1),
    0
  );
  $('historySidebarMeta').textContent = `${state.history.length} ${state.history.length === 1 ? 'run' : 'runs'} · ${totalImages} imgs`;

  listEl.innerHTML = state.history
    .map((raw, idx) => {
      const r = normalizeRunRecord(raw);
      const isSelected = String(r.id) === String(state.selectedHistoryId);
      const timeStr = new Date(raw.timestamp).toLocaleTimeString([], {
        hour: '2-digit',
        minute: '2-digit',
      });
      const badgeClass = r.isCompare ? 'green' : r.mode === 'GPU' ? 'orange' : 'blue';
      const badgeText = r.isCompare ? 'BOTH' : r.mode;
      const kpiText = r.isCompare
        ? `${r.speedup ? `${r.speedup.toFixed(2)}×` : '—'} · Wall ${formatDuration(r.gpuWallMs)}`
        : `Wall ${formatDuration(r.wallMs)} · ${r.msPerImg.toFixed(2)} ms/img`;
      const resText = raw.resolution || 'Original';

      return `
        <button type="button" class="history-run-item ${isSelected ? 'active' : ''}" data-run-id="${escapeHtml(r.id)}">
          <div class="hri-top">
            <span class="hri-folder">${idx === 0 ? '● ' : ''}${escapeHtml(r.folderName)}</span>
            <span class="hri-badge ${badgeClass}">${escapeHtml(badgeText)}</span>
          </div>
          <div class="hri-sub">
            <span>${r.imageCount} imgs · ${escapeHtml(resText)}</span>
            <span>${escapeHtml(timeStr)}</span>
          </div>
          <div class="hri-kpi">${escapeHtml(kpiText)}</div>
        </button>
      `;
    })
    .join('');

  renderSelectedHistoryDetails();
}

function renderSelectedHistoryDetails() {
  if (!state.history.length) return;
  const raw =
    state.history.find((h) => String(h.id) === String(state.selectedHistoryId)) ||
    state.history[0];
  const run = normalizeRunRecord(raw);
  chartHitMaps.activeRun = run;
  chartHitMaps.hoverIdx = null;
  const tip = $('graphsTooltip');
  if (tip) tip.style.display = 'none';

  const resolution = raw.resolution || (raw.width && raw.height ? `${raw.width}×${raw.height}` : 'Original');
  const timeStr = new Date(raw.timestamp).toLocaleString([], {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
  const opsArr = Array.isArray(raw.operations) && raw.operations.length ? raw.operations : [];

  $('detailFolderTitle').textContent = run.folderName;
  const modePill = $('detailModePill');
  modePill.textContent = run.isCompare
    ? `CPU vs GPU · ${run.execType} · ${run.engine}`
    : `${run.mode} · ${run.execType} · ${run.engine}`;
  modePill.className = `count-pill ${run.isCompare ? 'green' : run.mode === 'GPU' ? 'orange' : ''}`;

  $('detailOpsBadges').innerHTML = opsArr.length
    ? opsArr.map((op) => `<span class="history-op-pill">${escapeHtml(op)}</span>`).join('')
    : '<span class="history-op-pill">No Filters</span>';
  $('detailTimestamp').textContent = timeStr;

  const metricsEl = $('detailMetricsGrid');
  const devicesEl = $('detailDevicesRow');

  if (run.isCompare) {
    const speedupVal = run.speedup || (run.cpuTotalMs / Math.max(0.001, run.gpuTotalMs));
    const wallSpeedupVal = run.wallSpeedup || (run.cpuWallMs / Math.max(0.001, run.gpuWallMs));
    const gpuOverheadMs = Math.max(0, run.gpuWallMs - run.gpuTotalMs);
    const fasterPct = run.cpuTotalMs > 0 ? ((1 - run.gpuTotalMs / run.cpuTotalMs) * 100).toFixed(1) : '0.0';
    const gainText = speedupVal >= 1 ? `${fasterPct}% faster` : `CPU ${(1 / speedupVal).toFixed(2)}×`;
    const eff = computeEfficiencyDisplay(speedupVal, raw, `${run.engine} ${raw.gpuDeviceName || raw.deviceName || ''}`);
    metricsEl.innerHTML = `
      <div class="hm-item accent-primary">
        <div class="hm-k">Execution Time</div>
        <div class="hm-v">${formatDuration(run.gpuTotalMs)}</div>
        <div class="hm-sub">CPU ${formatDuration(run.cpuTotalMs)}</div>
      </div>
      <div class="hm-item accent">
        <div class="hm-k">Speedup</div>
        <div class="hm-v">${speedupVal.toFixed(2)}×</div>
        <div class="hm-sub">Wall ${wallSpeedupVal.toFixed(2)}× · ${gainText}</div>
      </div>
      <div class="hm-item accent-blue">
        <div class="hm-k">Efficiency</div>
        <div class="hm-v">${eff.value}</div>
        <div class="hm-sub">${eff.sub}</div>
      </div>
      <div class="hm-item">
        <div class="hm-k">Wall Time</div>
        <div class="hm-v">${formatDuration(run.gpuWallMs)}</div>
        <div class="hm-sub">CPU ${formatDuration(run.cpuWallMs)}</div>
      </div>
      <div class="hm-item">
        <div class="hm-k">Throughput</div>
        <div class="hm-v">${run.gpuFps.toFixed(1)} FPS</div>
        <div class="hm-sub">CPU ${run.cpuFps.toFixed(1)} FPS</div>
      </div>
      <div class="hm-item">
        <div class="hm-k">Latency &amp; I/O</div>
        <div class="hm-v">${run.gpuMsPerImg.toFixed(2)} ms/i</div>
        <div class="hm-sub">CPU ${run.cpuMsPerImg.toFixed(2)} ms · I/O ${formatDuration(gpuOverheadMs)}</div>
      </div>
      <div class="hm-item">
        <div class="hm-k">Workload</div>
        <div class="hm-v">${run.imageCount} images</div>
        <div class="hm-sub">${escapeHtml(resolution)}</div>
      </div>
    `;
    devicesEl.innerHTML = `
      <span><strong>CPU Device:</strong> ${escapeHtml(raw.cpuDeviceName || `${state.systemInfo.cpuModel}`)}</span>
      <span><strong>GPU Device:</strong> ${escapeHtml(raw.gpuDeviceName || raw.deviceName || run.engine)}</span>
    `;
  } else {
    const overheadMs = Math.max(0, run.wallMs - run.totalMs);
    const wallFps = (run.imageCount * 1000) / Math.max(0.001, run.wallMs);
    const latSub = raw.stats && Number.isFinite(raw.stats.p95Ms)
      ? `I/O ${formatDuration(overheadMs)} · p95 ${raw.stats.p95Ms.toFixed(1)} ms`
      : `I/O ${formatDuration(overheadMs)} · Wall ${(run.wallMs / run.imageCount).toFixed(1)} ms/i`;
    const singleSpeedSub = raw.stats && Number.isFinite(raw.stats.medianMs)
      ? `Median ${raw.stats.medianMs.toFixed(2)} ms`
      : 'Single mode run';
    metricsEl.innerHTML = `
      <div class="hm-item accent-primary">
        <div class="hm-k">Execution Time</div>
        <div class="hm-v">${formatDuration(run.totalMs)}</div>
        <div class="hm-sub">Pure compute time</div>
      </div>
      <div class="hm-item accent">
        <div class="hm-k">Speedup</div>
        <div class="hm-v">—</div>
        <div class="hm-sub">${singleSpeedSub}</div>
      </div>
      <div class="hm-item accent-blue">
        <div class="hm-k">Efficiency</div>
        <div class="hm-v">—</div>
        <div class="hm-sub">Use Process Both</div>
      </div>
      <div class="hm-item">
        <div class="hm-k">Wall Time</div>
        <div class="hm-v">${formatDuration(run.wallMs)}</div>
        <div class="hm-sub">${escapeHtml(run.mode)} ${escapeHtml(run.execType)}</div>
      </div>
      <div class="hm-item">
        <div class="hm-k">Throughput</div>
        <div class="hm-v">${run.fps.toFixed(1)} FPS</div>
        <div class="hm-sub">Wall ${wallFps.toFixed(1)} FPS</div>
      </div>
      <div class="hm-item">
        <div class="hm-k">Latency &amp; I/O</div>
        <div class="hm-v">${run.msPerImg.toFixed(2)} ms/i</div>
        <div class="hm-sub">${latSub}</div>
      </div>
      <div class="hm-item">
        <div class="hm-k">Workload</div>
        <div class="hm-v">${run.imageCount} images</div>
        <div class="hm-sub">${escapeHtml(resolution)}</div>
      </div>
    `;
    devicesEl.innerHTML = `
      <span><strong>${escapeHtml(run.mode)} Device:</strong> ${escapeHtml(raw.deviceName || run.engine)}</span>
    `;
  }

  document.querySelectorAll('#graphScaleToggle .seg-toggle-btn').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.scale === state.graphScale);
  });

  if (state.activePage === 'history') {
    drawPerImageChart(run, null);
    drawComparisonChart(run);
  }
}

function getFolderSignature(images, folderName) {
  const n = images.length;
  const totalBytes = images.reduce((s, f) => s + (f.size || 0), 0);
  const picks = [images[0], images[Math.floor(n / 2)], images[n - 1]]
    .filter(Boolean)
    .map((f) => `${f.name}:${f.size}:${f.lastModified}`)
    .join('|');
  return `${folderName}#${n}#${totalBytes}#${picks}`.slice(0, 190);
}

function clearLoadedFolder() {
  if (state.isProcessing) return;
  const oldSess = state.pythonSessionId;
  if (oldSess) {
    fetch(`/api/python/session?sessionId=${encodeURIComponent(oldSess)}`, { method: 'DELETE' }).catch(() => {});
  }
  if (state.inputObjectUrl) {
    URL.revokeObjectURL(state.inputObjectUrl);
    state.inputObjectUrl = null;
  }
  state.files = [];
  state.folderName = '';
  state.folderKey = '';
  state.isServerDataset = false;
  state.inputIndex = 0;
  state.pythonSessionId = null;

  resetResultsUI();
  showInputPreview(0);
}

function loadImageFiles(fileList) {
  const validExt = /\.(jpe?g|png|webp|bmp|gif)$/i;
  const images = Array.from(fileList)
    .filter((f) => f.type.startsWith('image/') || validExt.test(f.name))
    .sort((a, b) => (a.webkitRelativePath || a.name).localeCompare(b.webkitRelativePath || b.name));

  if (images.length === 0) {
    alert('No image files found in that folder.');
    return;
  }

  const rel = images[0].webkitRelativePath || '';
  const folderName = rel.includes('/') ? rel.split('/')[0] : 'Selected Files';
  const nextKey = getFolderSignature(images, folderName);

  if (nextKey !== state.folderKey) {
    if (state.pythonSessionId) {
      fetch(`/api/python/session?sessionId=${encodeURIComponent(state.pythonSessionId)}`, { method: 'DELETE' }).catch(() => {});
    }
    state.pythonSessionId = null;
  }

  state.folderName = folderName;
  state.folderKey = nextKey;
  state.isServerDataset = false;
  state.files = images;
  state.inputIndex = 0;

  resetResultsUI();
  showInputPreview(0);
}

async function loadServerDataset(datasetName) {
  if (state.isProcessing) return;
  try {
    const res = await fetch('/api/python/use-server-dataset', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ datasetName }),
    });
    if (!res.ok) throw new Error('Failed to load server dataset');
    const data = await res.json();
    if (state.inputObjectUrl) {
      URL.revokeObjectURL(state.inputObjectUrl);
      state.inputObjectUrl = null;
    }
    state.pythonSessionId = data.sessionId;
    state.folderName = data.folderName || datasetName;
    state.folderKey = `server_ds:${state.folderName}#${data.count}`;
    state.isServerDataset = true;
    state.files = (data.names || []).map((name, idx) => ({ name, index: idx, isServerOnly: true }));
    state.inputIndex = 0;

    resetResultsUI();
    showInputPreview(0);
  } catch (err) {
    alert(err.message || 'Could not load server dataset');
  }
}

function renderServerDatasetOptions(datasets) {
  const box = $('serverDatasetBox');
  if (!box) return;
  if (!Array.isArray(datasets) || datasets.length === 0) {
    box.style.display = 'none';
    box.innerHTML = '';
    return;
  }
  box.style.display = 'flex';
  box.innerHTML = datasets
    .map(
      (ds) =>
        `<button type="button" class="btn-secondary btn-compact server-ds-btn" data-dataset="${escapeHtml(ds.name)}" title="Load dataset already on server/Colab without uploading">${escapeHtml(ds.name)} (${ds.count} imgs)</button>`
    )
    .join('');
  box.querySelectorAll('.server-ds-btn').forEach((btn) => {
    btn.addEventListener('click', () => loadServerDataset(btn.dataset.dataset));
  });
}

async function readDroppedEntries(dataTransfer) {
  const files = [];
  const items = Array.from(dataTransfer.items || []);

  async function traverse(entry) {
    if (entry.isFile) {
      await new Promise((resolve) => {
        entry.file((f) => {
          files.push(f);
          resolve();
        }, resolve);
      });
    } else if (entry.isDirectory) {
      const reader = entry.createReader();
      await new Promise((resolve) => {
        const readBatch = () => {
          reader.readEntries(async (entries) => {
            if (!entries.length) {
              resolve();
              return;
            }
            for (const child of entries) await traverse(child);
            readBatch();
          }, resolve);
        };
        readBatch();
      });
    }
  }

  const entries = items.map((it) => it.webkitGetAsEntry && it.webkitGetAsEntry()).filter(Boolean);
  if (entries.length) {
    for (const ent of entries) await traverse(ent);
    return files;
  }
  return Array.from(dataTransfer.files || []);
}

async function init() {
  loadSavedPrefs();
  applyThemeUI();
  $('resizeSelect').value = state.targetPreset;
  updateHeaderTogglesUI();
  updateOperationUI();

  // Auto-detect NVIDIA CUDA vs. Integrated GPU + optional preloaded server datasets
  try {
    const [sysRes, benchRes, dsRes] = await Promise.all([
      fetch('/api/system-info'),
      fetch('/api/benchmarks'),
      fetch('/api/python/datasets').catch(() => null),
    ]);
    if (sysRes.ok) {
      const sys = await sysRes.json();
      state.systemInfo = sys;
      state.engine = sys.cudaAvailable ? 'nvidia' : (sys.integratedGpuAvailable ? 'integrated' : 'nvidia');
      updateHeaderTogglesUI();
    }
    if (benchRes.ok) {
      const data = await benchRes.json();
      state.history = data.history || [];
      renderHistoryPage();
    }
    if (dsRes && dsRes.ok) {
      const dsData = await dsRes.json();
      renderServerDatasetOptions(dsData.datasets || []);
    }
  } catch {
    state.engine = 'integrated';
    updateHeaderTogglesUI();
  }

  // Header Toggle 1: CPU / GPU
  document.querySelectorAll('#deviceToggle .seg-toggle-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      if (state.isProcessing) return;
      state.device = btn.dataset.device;
      updateHeaderTogglesUI();
      savePrefs();
    });
  });

  // Header Toggle 2: Integrated (Local Browser) / CUDA (Server Python)
  document.querySelectorAll('#engineToggle .seg-toggle-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      if (state.isProcessing || btn.disabled) return;
      state.engine = btn.dataset.engine;
      updateHeaderTogglesUI();
    });
  });

  // Header Toggle 3: Sequential / Parallel
  document.querySelectorAll('#parallelToggle .seg-toggle-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      if (state.isProcessing) return;
      state.parallelMode = btn.dataset.parallel;
      updateHeaderTogglesUI();
      savePrefs();
    });
  });

  // Theme Toggle
  $('themeBtn').addEventListener('click', () => {
    state.isDark = !state.isDark;
    applyThemeUI();
    savePrefs();
  });

  // Team Dropdown
  $('teamPill').addEventListener('click', (e) => {
    e.stopPropagation();
    $('teamDropdown').classList.toggle('open');
  });
  document.addEventListener('click', () => $('teamDropdown').classList.remove('open'));

  // Unified History & Back Navigation (Header Button toggles History <-> Back)
  $('historyBtn').addEventListener('click', () => {
    if (state.activePage === 'history') {
      closeHistoryPage();
    } else {
      openHistoryPage();
    }
  });

  $('historyList').addEventListener('click', (e) => {
    const item = e.target.closest('.history-run-item');
    if (!item) return;
    state.selectedHistoryId = item.dataset.runId;
    renderHistoryPage(false);
  });

  document.querySelectorAll('#graphScaleToggle .seg-toggle-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.graphScale = btn.dataset.scale;
      renderSelectedHistoryDetails();
    });
  });

  $('clearHistoryBtn').addEventListener('click', async () => {
    await fetch('/api/benchmarks', { method: 'DELETE' });
    state.history = [];
    state.selectedHistoryId = null;
    renderHistoryPage();
  });

  attachChartTooltips();
  window.addEventListener('resize', () => {
    if (state.activePage === 'history') renderSelectedHistoryDetails();
  });

  // Folder Upload & Drag/Drop
  $('clearFolderBtn').addEventListener('click', clearLoadedFolder);
  $('uploadFolderBtn').addEventListener('click', () => $('folderInput').click());
  $('folderInput').addEventListener('change', (e) => {
    if (e.target.files?.length) loadImageFiles(e.target.files);
    e.target.value = '';
  });

  const inputStage = $('inputStage');
  inputStage.addEventListener('dragover', (e) => {
    e.preventDefault();
    inputStage.classList.add('drag-over');
  });
  inputStage.addEventListener('dragleave', () => inputStage.classList.remove('drag-over'));
  inputStage.addEventListener('drop', async (e) => {
    e.preventDefault();
    inputStage.classList.remove('drag-over');
    const files = await readDroppedEntries(e.dataTransfer);
    if (files.length) loadImageFiles(files);
  });

  // Navigation
  $('prevInputBtn').addEventListener('click', () => showInputPreview(state.inputIndex - 1));
  $('nextInputBtn').addEventListener('click', () => showInputPreview(state.inputIndex + 1));
  $('prevOutputBtn').addEventListener('click', () => showResultPreview(state.resultIndex - 1));
  $('nextOutputBtn').addEventListener('click', () => showResultPreview(state.resultIndex + 1));

  // Operation Toggles (saved locally)
  [
    ['opResize', 'resize'],
    ['opGrayscale', 'grayscale'],
    ['opGaussian', 'gaussian'],
    ['opSobel', 'sobel'],
  ].forEach(([btnId, key]) => {
    $(btnId).addEventListener('click', () => {
      state.operations[key] = !state.operations[key];
      updateOperationUI();
      savePrefs();
    });
  });

  $('resizeSelect').addEventListener('change', (e) => {
    state.targetPreset = e.target.value;
    savePrefs();
  });

  $('processBtn').addEventListener('click', () => processFolder(false));
  $('processBothBtn').addEventListener('click', () => processFolder(true));
  $('saveFolderBtn').addEventListener('click', saveWholeFolder);
}

document.addEventListener('DOMContentLoaded', init);
