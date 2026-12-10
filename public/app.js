// Parasight — Dual-Engine (Integrated WebGL2 GPU & NVIDIA CUDA / OpenCV Python) Image Processing SPA

const VERTEX_SHADER_SRC = `#version 300 es
in vec2 a_pos;
out vec2 v_uv;
void main() {
  v_uv = a_pos * 0.5 + 0.5;
  gl_Position = vec4(a_pos, 0.0, 1.0);
}`;

const RESIZE_FRAG_SRC = `#version 300 es
precision highp float;
uniform sampler2D u_tex;
in vec2 v_uv;
out vec4 outColor;
void main() {
  outColor = vec4(texture(u_tex, v_uv).rgb, 1.0);
}`;

const GRAYSCALE_FRAG_SRC = `#version 300 es
precision highp float;
uniform sampler2D u_tex;
out vec4 outColor;
void main() {
  vec3 c = texelFetch(u_tex, ivec2(gl_FragCoord.xy), 0).rgb;
  float lum = dot(c, vec3(0.299, 0.587, 0.114));
  outColor = vec4(lum, lum, lum, 1.0);
}`;

const GAUSSIAN_FRAG_SRC = `#version 300 es
precision highp float;
uniform sampler2D u_tex;
uniform ivec2 u_size;
out vec4 outColor;

const float K[25] = float[25](
  1.0,  4.0,  6.0,  4.0, 1.0,
  4.0, 16.0, 24.0, 16.0, 4.0,
  6.0, 24.0, 36.0, 24.0, 6.0,
  4.0, 16.0, 24.0, 16.0, 4.0,
  1.0,  4.0,  6.0,  4.0, 1.0
);

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  ivec2 maxIdx = u_size - 1;
  vec3 sum = vec3(0.0);
  int idx = 0;
  for (int ky = -2; ky <= 2; ky++) {
    for (int kx = -2; kx <= 2; kx++) {
      ivec2 coord = clamp(p + ivec2(kx, ky), ivec2(0), maxIdx);
      sum += texelFetch(u_tex, coord, 0).rgb * (K[idx++] / 256.0);
    }
  }
  outColor = vec4(sum, 1.0);
}`;

const SOBEL_FRAG_SRC = `#version 300 es
precision highp float;
uniform sampler2D u_tex;
uniform ivec2 u_size;
out vec4 outColor;

float lumAt(ivec2 coord) {
  vec3 c = texelFetch(u_tex, coord, 0).rgb;
  return dot(c, vec3(0.299, 0.587, 0.114));
}

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  ivec2 maxIdx = u_size - 1;

  float tl = lumAt(clamp(p + ivec2(-1, -1), ivec2(0), maxIdx));
  float tc = lumAt(clamp(p + ivec2( 0, -1), ivec2(0), maxIdx));
  float tr = lumAt(clamp(p + ivec2( 1, -1), ivec2(0), maxIdx));
  float ml = lumAt(clamp(p + ivec2(-1,  0), ivec2(0), maxIdx));
  float mr = lumAt(clamp(p + ivec2( 1,  0), ivec2(0), maxIdx));
  float bl = lumAt(clamp(p + ivec2(-1,  1), ivec2(0), maxIdx));
  float bc = lumAt(clamp(p + ivec2( 0,  1), ivec2(0), maxIdx));
  float br = lumAt(clamp(p + ivec2( 1,  1), ivec2(0), maxIdx));

  float gx = -tl + tr - 2.0 * ml + 2.0 * mr - bl + br;
  float gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
  float mag = min(1.0, sqrt(gx * gx + gy * gy));

  outColor = vec4(mag, mag, mag, 1.0);
}`;

class WebGLImageProcessor {
  constructor() {
    this.canvas = document.createElement('canvas');
    this.gl = this.canvas.getContext('webgl2', {
      antialias: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: true,
    });

    if (!this.gl) {
      this.supported = false;
      this.renderer = 'WebGL2 Unavailable';
      return;
    }

    this.supported = true;
    const gl = this.gl;
    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    this.renderer = dbg
      ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL)
      : gl.getParameter(gl.RENDERER);

    this.programs = {
      resize: this.createProgram(RESIZE_FRAG_SRC),
      grayscale: this.createProgram(GRAYSCALE_FRAG_SRC),
      gaussian: this.createProgram(GAUSSIAN_FRAG_SRC),
      sobel: this.createProgram(SOBEL_FRAG_SRC),
    };

    const quadVerts = new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]);
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, quadVerts, gl.STATIC_DRAW);

    Object.values(this.programs).forEach((prog) => {
      const loc = gl.getAttribLocation(prog, 'a_pos');
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    });

    this.srcTex = gl.createTexture();
    this.ping = null;
    this.pong = null;
    this.fboSize = { w: 0, h: 0 };
    this.warmup();
  }

  compileShader(type, source) {
    const gl = this.gl;
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(shader) || 'Shader compile error');
    }
    return shader;
  }

  createProgram(fragSrc) {
    const gl = this.gl;
    const vs = this.compileShader(gl.VERTEX_SHADER, VERTEX_SHADER_SRC);
    const fs = this.compileShader(gl.FRAGMENT_SHADER, fragSrc);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(prog) || 'Program link error');
    }
    return prog;
  }

  createTarget(w, h) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    return { tex, fbo };
  }

  ensureTargets(w, h) {
    if (this.fboSize.w === w && this.fboSize.h === h && this.ping && this.pong) return;
    const gl = this.gl;
    if (this.ping) {
      gl.deleteTexture(this.ping.tex);
      gl.deleteFramebuffer(this.ping.fbo);
    }
    if (this.pong) {
      gl.deleteTexture(this.pong.tex);
      gl.deleteFramebuffer(this.pong.fbo);
    }
    this.ping = this.createTarget(w, h);
    this.pong = this.createTarget(w, h);
    this.fboSize = { w, h };
  }

  warmup() {
    const tiny = new Uint8Array([128, 128, 128, 255, 64, 64, 64, 255, 192, 192, 192, 255, 255, 255, 255, 255]);
    this.ensureTargets(2, 2);
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.srcTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 2, 2, 0, gl.RGBA, gl.UNSIGNED_BYTE, tiny);
    this.drawPass('resize', this.srcTex, this.ping.fbo, 2, 2);
    this.drawPass('grayscale', this.ping.tex, this.pong.fbo, 2, 2);
    this.drawPass('gaussian', this.pong.tex, this.ping.fbo, 2, 2);
    this.drawPass('sobel', this.ping.tex, this.pong.fbo, 2, 2);
    gl.finish();
  }

  drawPass(programName, inputTex, targetFbo, w, h) {
    const gl = this.gl;
    const prog = this.programs[programName];
    gl.useProgram(prog);
    gl.bindFramebuffer(gl.FRAMEBUFFER, targetFbo);
    gl.viewport(0, 0, w, h);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, inputTex);
    gl.uniform1i(gl.getUniformLocation(prog, 'u_tex'), 0);

    const sizeLoc = gl.getUniformLocation(prog, 'u_size');
    if (sizeLoc) gl.uniform2i(sizeLoc, w, h);

    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  processBitmap(bitmap, dstW, dstH, ops, readOutput = false) {
    const gl = this.gl;
    this.ensureTargets(dstW, dstH);

    const t0 = performance.now();
    gl.bindTexture(gl.TEXTURE_2D, this.srcTex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, bitmap);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    this.drawPass('resize', this.srcTex, this.ping.fbo, dstW, dstH);
    let activeRead = this.ping;
    let nextWrite = this.pong;

    if (ops.grayscale) {
      this.drawPass('grayscale', activeRead.tex, nextWrite.fbo, dstW, dstH);
      [activeRead, nextWrite] = [nextWrite, activeRead];
    }
    if (ops.gaussian) {
      this.drawPass('gaussian', activeRead.tex, nextWrite.fbo, dstW, dstH);
      [activeRead, nextWrite] = [nextWrite, activeRead];
    }
    if (ops.sobel) {
      this.drawPass('sobel', activeRead.tex, nextWrite.fbo, dstW, dstH);
      [activeRead, nextWrite] = [nextWrite, activeRead];
    }

    gl.finish();
    const elapsedMs = performance.now() - t0;

    let rgba = null;
    if (readOutput) {
      rgba = new Uint8Array(dstW * dstH * 4);
      gl.bindFramebuffer(gl.FRAMEBUFFER, activeRead.fbo);
      gl.readPixels(0, 0, dstW, dstH, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
    }

    return { elapsedMs, rgba, width: dstW, height: dstH };
  }
}

// Pure JS Store-ZIP Builder for Save Folder fallback
const ZIP_CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let j = 0; j < 8; j++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[i] = c >>> 0;
  }
  return t;
})();

function zipCrc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    c = ZIP_CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function buildZipBlob(entries) {
  const enc = new TextEncoder();
  const locals = [];
  const centrals = [];
  let offset = 0;

  for (const { name, bytes } of entries) {
    const nameBytes = enc.encode(name);
    const crc = zipCrc32(bytes);

    const lh = new Uint8Array(30);
    const lv = new DataView(lh.buffer);
    lv.setUint32(0, 0x04034b50, true);
    lv.setUint16(4, 20, true);
    lv.setUint32(14, crc, true);
    lv.setUint32(18, bytes.length, true);
    lv.setUint32(22, bytes.length, true);
    lv.setUint16(26, nameBytes.length, true);
    locals.push(lh, nameBytes, bytes);

    const ch = new Uint8Array(46);
    const cv = new DataView(ch.buffer);
    cv.setUint32(0, 0x02014b50, true);
    cv.setUint16(4, 20, true);
    cv.setUint16(6, 20, true);
    cv.setUint32(16, crc, true);
    cv.setUint32(20, bytes.length, true);
    cv.setUint32(24, bytes.length, true);
    cv.setUint16(28, nameBytes.length, true);
    cv.setUint32(42, offset, true);
    centrals.push(ch, nameBytes);

    offset += lh.length + nameBytes.length + bytes.length;
  }

  const centralSize = centrals.reduce((s, a) => s + a.length, 0);
  const eocd = new Uint8Array(22);
  const ev = new DataView(eocd.buffer);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(8, entries.length, true);
  ev.setUint16(10, entries.length, true);
  ev.setUint32(12, centralSize, true);
  ev.setUint32(16, offset, true);

  return new Blob([...locals, ...centrals, eocd], { type: 'application/zip' });
}

// -------------------------------------------------------------
// APPLICATION STATE
// -------------------------------------------------------------
const MAX_CACHED_PREVIEWS = 40;

const state = {
  isDark: false,
  engine: 'integrated', // 'integrated' | 'nvidia'
  systemInfo: {
    cpuModel: 'Host CPU',
    cpuCores: navigator.hardwareConcurrency || 8,
    cudaAvailable: false,
    cudaDeviceName: null,
    pythonReady: false,
  },

  files: [],
  folderName: '',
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

  isProcessing: false,
  cancelRequested: false,
  activeEventSource: null,

  hasResults: false,
  resultIndex: 0,
  resultCache: new Map(), // integrated mode: index -> { rgba, width, height }
  resultRunMeta: null,    // { engine, mode, ops, targetPreset, count, totalMs, sessionId, deviceName }
  history: [],
};

const gpuProcessor = new WebGLImageProcessor();
const decodeCanvas = document.createElement('canvas');
const decodeCtx = decodeCanvas.getContext('2d', { willReadFrequently: true });
const exportCanvas = document.createElement('canvas');
const exportCtx = exportCanvas.getContext('2d');
let persistentCpuWorker = null;

function $(id) {
  return document.getElementById(id);
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

function getTargetDimensions(srcW, srcH) {
  if (!state.operations.resize || state.targetPreset === 'original') {
    return { w: srcW, h: srcH };
  }
  const [w, h] = state.targetPreset.split('x').map(Number);
  return { w, h };
}

function getOpsLabels(opsObj) {
  const labels = [];
  if (opsObj.resize) labels.push('Resize');
  if (opsObj.grayscale) labels.push('Grayscale');
  if (opsObj.gaussian) labels.push('Gaussian 5×5');
  if (opsObj.sobel) labels.push('Sobel Edge');
  return labels;
}

function runCpuWorkerImage(rgbaBuffer, srcW, srcH, dstW, dstH, operations) {
  return new Promise((resolve, reject) => {
    if (!persistentCpuWorker) {
      persistentCpuWorker = new Worker('/cpu-worker.js');
    }
    persistentCpuWorker.onmessage = (e) => {
      if (e.data.type === 'done') {
        resolve({
          rgba: new Uint8ClampedArray(e.data.rgba),
          width: e.data.width,
          height: e.data.height,
          elapsedMs: e.data.totalMs,
        });
      }
    };
    persistentCpuWorker.onerror = (err) => reject(err);
    persistentCpuWorker.postMessage(
      { rgba: rgbaBuffer, srcW, srcH, dstW, dstH, operations, iterations: 1 },
      [rgbaBuffer]
    );
  });
}

function drawToOutputCanvas(rgba, w, h) {
  const canvas = $('outputCanvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), w, h), 0, 0);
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
    $('processBtn').disabled = true;
    $('processBothBtn').disabled = true;
    return;
  }

  state.inputIndex = Math.max(0, Math.min(index, total - 1));
  const file = state.files[state.inputIndex];

  if (state.inputObjectUrl) URL.revokeObjectURL(state.inputObjectUrl);
  state.inputObjectUrl = URL.createObjectURL(file);

  stage.classList.add('has-image');
  emptyEl.style.display = 'none';
  imgEl.style.display = 'block';
  navBar.style.display = 'flex';

  imgEl.onload = () => {
    $('inputFileLabel').textContent = `${state.inputIndex + 1} / ${total} · ${file.name} (${imgEl.naturalWidth}×${imgEl.naturalHeight})`;
  };
  imgEl.src = state.inputObjectUrl;

  $('folderCountPill').textContent = state.folderName
    ? `${total} images · ${state.folderName}`
    : `${total} images`;
  $('folderCountPill').classList.add('orange');

  $('prevInputBtn').disabled = state.inputIndex === 0;
  $('nextInputBtn').disabled = state.inputIndex >= total - 1;
  $('processBtn').disabled = state.isProcessing;
  $('processBothBtn').disabled = state.isProcessing;
}

function cacheResultPreview(idx, data) {
  if (state.resultCache.size >= MAX_CACHED_PREVIEWS) {
    const oldestKey = state.resultCache.keys().next().value;
    state.resultCache.delete(oldestKey);
  }
  state.resultCache.set(idx, data);
}

async function computeSingleIntegratedFrame(index, meta) {
  const file = state.files[index];
  const bitmap = await createImageBitmap(file);
  const { w: dstW, h: dstH } = meta.ops.resize && meta.targetPreset !== 'original'
    ? { w: Number(meta.targetPreset.split('x')[0]), h: Number(meta.targetPreset.split('x')[1]) }
    : { w: bitmap.width, h: bitmap.height };

  let frame;
  if (meta.mode === 'gpu' && gpuProcessor.supported) {
    const res = gpuProcessor.processBitmap(bitmap, dstW, dstH, meta.ops, true);
    frame = { rgba: res.rgba, width: res.width, height: res.height };
  } else {
    decodeCanvas.width = bitmap.width;
    decodeCanvas.height = bitmap.height;
    decodeCtx.drawImage(bitmap, 0, 0);
    const imgData = decodeCtx.getImageData(0, 0, bitmap.width, bitmap.height);
    const res = await runCpuWorkerImage(imgData.data.buffer, bitmap.width, bitmap.height, dstW, dstH, meta.ops);
    frame = { rgba: res.rgba, width: res.width, height: res.height };
  }
  bitmap.close();
  return frame;
}

async function showResultPreview(index) {
  if (!state.hasResults || !state.resultRunMeta) return;
  const total = state.resultRunMeta.count;
  state.resultIndex = Math.max(0, Math.min(index, total - 1));
  const file = state.files[state.resultIndex];

  $('outputStage').classList.add('has-image');
  $('outputEmpty').style.display = 'none';
  $('outputNavBar').style.display = 'flex';
  $('prevOutputBtn').disabled = state.resultIndex === 0;
  $('nextOutputBtn').disabled = state.resultIndex >= total - 1;
  $('saveFolderBtn').disabled = false;

  if (state.resultRunMeta.engine === 'nvidia') {
    $('outputCanvas').style.display = 'none';
    const imgEl = $('outputImg');
    imgEl.style.display = 'block';
    imgEl.onload = () => {
      $('outputFileLabel').textContent = `${state.resultIndex + 1} / ${total} · ${file.name} (${imgEl.naturalWidth}×${imgEl.naturalHeight})`;
    };
    imgEl.src = `/api/python/preview?sessionId=${encodeURIComponent(state.resultRunMeta.sessionId)}&index=${state.resultIndex}&t=${Date.now()}`;
    return;
  }

  $('outputImg').style.display = 'none';
  $('outputCanvas').style.display = 'block';

  let cached = state.resultCache.get(state.resultIndex);
  if (!cached && file) {
    cached = await computeSingleIntegratedFrame(state.resultIndex, state.resultRunMeta);
    cacheResultPreview(state.resultIndex, cached);
  }
  if (cached) {
    drawToOutputCanvas(cached.rgba, cached.width, cached.height);
    $('outputFileLabel').textContent = `${state.resultIndex + 1} / ${total} · ${file.name} (${cached.width}×${cached.height})`;
  }
}

function resetResultsUI() {
  state.hasResults = false;
  state.resultCache.clear();
  state.resultRunMeta = null;

  $('outputStage').classList.remove('has-image');
  $('outputEmpty').style.display = 'flex';
  $('outputCanvas').style.display = 'none';
  $('outputImg').style.display = 'none';
  $('outputNavBar').style.display = 'none';
  $('saveFolderBtn').disabled = true;

  $('resultsModePill').textContent = 'Waiting';
  $('resultsModePill').className = 'count-pill';

  $('metricCount').textContent = '--';
  $('metricRes').textContent = 'No batch yet';
  $('metricTime').textContent = '--';
  $('metricPerImg').textContent = '-- ms / img';
  $('metricFps').textContent = '--';
  $('metricMode').textContent = 'Select CPU / GPU';
  $('metricSpeedup').textContent = '--';
  $('metricCompareSub').textContent = 'Use Process Both';
}

function updateEngineToggleUI() {
  document.querySelectorAll('.engine-btn').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.engine === state.engine);
  });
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
  if (state.pythonSessionId) return state.pythonSessionId;

  const sessRes = await fetch('/api/python/session', { method: 'POST' });
  if (!sessRes.ok) throw new Error('Failed to create Python session');
  const { sessionId } = await sessRes.json();

  const total = state.files.length;
  const CHUNK_SIZE = 10;

  for (let start = 0; start < total; start += CHUNK_SIZE) {
    if (state.cancelRequested) throw new Error('Cancelled');
    const slice = state.files.slice(start, start + CHUNK_SIZE);
    const payloadFiles = await Promise.all(
      slice.map(async (f, offset) => ({
        index: start + offset,
        name: f.name,
        dataUrl: await fileToDataUrl(f),
      }))
    );

    const upRes = await fetch('/api/python/upload-batch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sessionId, files: payloadFiles }),
    });
    if (!upRes.ok) throw new Error('Failed uploading images to Python backend');

    const uploadedCount = Math.min(total, start + slice.length);
    const pct = Math.round((uploadedCount / total) * 100);
    $('progressFill').style.width = `${pct}%`;
    $('progressText').textContent = `Sending to Python backend: ${uploadedCount} / ${total}`;
  }

  state.pythonSessionId = sessionId;
  return sessionId;
}

async function runPythonPipeline(activeMode, opsSnapshot, targetPresetSnapshot) {
  const total = state.files.length;
  const sessionId = await ensurePythonSessionUploaded();
  if (state.cancelRequested) return null;

  $('progressFill').style.width = '0%';
  $('progressText').textContent = `Running Python (${activeMode.toUpperCase()}): 0 / ${total}`;

  const opsList = Object.entries(opsSnapshot).filter(([, v]) => v).map(([k]) => k).join(',');
  const sizeArg = opsSnapshot.resize ? targetPresetSnapshot : 'original';

  return new Promise((resolve, reject) => {
    const sseUrl = `/api/python/process?sessionId=${encodeURIComponent(sessionId)}&mode=${activeMode}&ops=${encodeURIComponent(opsList)}&size=${encodeURIComponent(sizeArg)}`;
    const es = new EventSource(sseUrl);
    state.activeEventSource = es;

    es.onmessage = (e) => {
      const msg = JSON.parse(e.data);
      if (msg.type === 'progress') {
        const pct = Math.round((msg.done / msg.total) * 100);
        $('progressFill').style.width = `${pct}%`;
        $('progressText').textContent = `Processing via Python (${activeMode.toUpperCase()}): ${msg.done} / ${msg.total}`;
      } else if (msg.type === 'done') {
        es.close();
        state.activeEventSource = null;
        resolve({
          count: msg.count,
          totalMs: msg.totalMs,
          deviceName: msg.deviceName,
          sessionId,
        });
      } else if (msg.type === 'error') {
        es.close();
        state.activeEventSource = null;
        reject(new Error(msg.error || 'Python processing failed'));
      }
    };

    es.onerror = () => {
      es.close();
      state.activeEventSource = null;
      if (state.cancelRequested) {
        resolve(null);
      } else {
        reject(new Error('Lost connection to Python processor'));
      }
    };
  });
}

async function runIntegratedPipeline(activeMode, opsSnapshot) {
  const total = state.files.length;
  let accumulatedMs = 0;
  let processedCount = 0;
  let lastDims = { w: 0, h: 0 };

  for (let i = 0; i < total; i++) {
    if (state.cancelRequested) break;

    const file = state.files[i];
    const bitmap = await createImageBitmap(file);
    const { w: dstW, h: dstH } = getTargetDimensions(bitmap.width, bitmap.height);
    lastDims = { w: dstW, h: dstH };

    const shouldKeepPreview = i < MAX_CACHED_PREVIEWS || i === state.inputIndex;

    if (activeMode === 'gpu') {
      const res = gpuProcessor.processBitmap(bitmap, dstW, dstH, opsSnapshot, shouldKeepPreview);
      accumulatedMs += res.elapsedMs;
      if (shouldKeepPreview && res.rgba) {
        cacheResultPreview(i, { rgba: res.rgba, width: res.width, height: res.height });
      }
    } else {
      decodeCanvas.width = bitmap.width;
      decodeCanvas.height = bitmap.height;
      decodeCtx.drawImage(bitmap, 0, 0);
      const imgData = decodeCtx.getImageData(0, 0, bitmap.width, bitmap.height);
      const res = await runCpuWorkerImage(
        imgData.data.buffer,
        bitmap.width,
        bitmap.height,
        dstW,
        dstH,
        opsSnapshot
      );
      accumulatedMs += res.elapsedMs;
      if (shouldKeepPreview) {
        cacheResultPreview(i, { rgba: res.rgba, width: res.width, height: res.height });
      }
    }

    bitmap.close();
    processedCount = i + 1;

    const pct = Math.round((processedCount / total) * 100);
    $('progressFill').style.width = `${pct}%`;
    $('progressText').textContent = `Processing on ${activeMode.toUpperCase()}: ${processedCount} / ${total}`;

    if (activeMode === 'gpu' && i % 4 === 0) {
      await new Promise((r) => setTimeout(r, 0));
    }
  }

  return {
    count: processedCount,
    totalMs: accumulatedMs,
    lastDims,
    deviceName: activeMode === 'gpu' ? gpuProcessor.renderer : `${state.systemInfo.cpuModel} (${state.systemInfo.cpuCores} cores)`,
  };
}

async function runEngineOnce(activeEngine, mode, opsSnapshot, targetPresetSnapshot) {
  if (activeEngine === 'nvidia') {
    const summary = await runPythonPipeline(mode, opsSnapshot, targetPresetSnapshot);
    if (!summary) return null;
    summary.resLabel = opsSnapshot.resize && targetPresetSnapshot !== 'original'
      ? targetPresetSnapshot.replace('x', '×')
      : 'Original';
    return summary;
  }

  const summary = await runIntegratedPipeline(mode, opsSnapshot);
  summary.resLabel = `${summary.lastDims.w}×${summary.lastDims.h}`;
  return summary;
}

async function processFolder(runBoth = false) {
  if (state.isProcessing) {
    state.cancelRequested = true;
    if (state.activeEventSource) {
      state.activeEventSource.close();
      state.activeEventSource = null;
    }
    return;
  }
  if (state.files.length === 0) return;

  const anyOp = Object.values(state.operations).some(Boolean);
  if (!anyOp) {
    alert('Enable at least one operation (Resize, Grayscale, Gaussian 5×5, or Sobel Edge).');
    return;
  }

  const needsGpu = runBoth || state.device === 'gpu';
  if (state.engine === 'nvidia') {
    if (!state.systemInfo.pythonReady) {
      alert('Python OpenCV/PyTorch environment was not detected on this server. Switch header toggle to Integrated GPU.');
      return;
    }
    if (needsGpu && !state.systemInfo.cudaAvailable) {
      alert('No NVIDIA CUDA GPU detected on this laptop. Switch the header toggle to "Integrated GPU" to run real GPU shaders on your Intel UHD Graphics, or use CPU mode with Process.');
      return;
    }
  } else if (needsGpu && !gpuProcessor.supported) {
    alert('WebGL2 Integrated GPU is not available in this browser. Switch to CPU.');
    return;
  }

  const activeEngine = state.engine;
  const activeMode = state.device;
  const opsSnapshot = { ...state.operations };
  const targetPresetSnapshot = state.targetPreset;

  state.isProcessing = true;
  state.cancelRequested = false;
  state.resultCache.clear();

  const activeBtn = runBoth ? $('processBothBtn') : $('processBtn');
  const activeBtnText = runBoth ? $('processBothBtnText') : $('processBtnText');
  const otherBtn = runBoth ? $('processBtn') : $('processBothBtn');

  activeBtn.classList.add('cancel-mode');
  activeBtnText.textContent = 'Cancel';
  otherBtn.disabled = true;
  $('uploadFolderBtn').disabled = true;
  $('progressOverlay').style.display = 'flex';
  $('outputEmpty').style.display = 'none';
  $('progressFill').style.width = '0%';
  $('resultsModePill').textContent = runBoth ? 'Running CPU & GPU...' : `Running ${activeMode.toUpperCase()}...`;
  $('resultsModePill').className = 'count-pill orange';

  try {
    if (runBoth) {
      // 1. Run CPU Sequential
      $('resultsModePill').textContent = 'Step 1/2 · Running CPU...';
      const cpuSummary = await runEngineOnce(activeEngine, 'cpu', opsSnapshot, targetPresetSnapshot);
      if (!cpuSummary || state.cancelRequested || cpuSummary.count === 0) return;

      // 2. Run GPU Parallel (clears CPU cache so final preview shows GPU output)
      state.resultCache.clear();
      $('resultsModePill').textContent = 'Step 2/2 · Running GPU...';
      const gpuSummary = await runEngineOnce(activeEngine, 'gpu', opsSnapshot, targetPresetSnapshot);
      if (!gpuSummary || state.cancelRequested || gpuSummary.count === 0) return;

      const count = gpuSummary.count;
      const cpuFps = (count * 1000) / Math.max(cpuSummary.totalMs, 0.001);
      const gpuFps = (count * 1000) / Math.max(gpuSummary.totalMs, 0.001);
      const speedup = cpuSummary.totalMs / Math.max(gpuSummary.totalMs, 0.001);
      const fasterPct = ((1 - gpuSummary.totalMs / Math.max(cpuSummary.totalMs, 0.001)) * 100).toFixed(1);
      const engineLabel = activeEngine === 'nvidia' ? 'OpenCV CPU vs NVIDIA CUDA' : 'CPU vs Integrated GPU';

      state.hasResults = true;
      state.resultRunMeta = {
        engine: activeEngine,
        mode: 'gpu',
        ops: opsSnapshot,
        targetPreset: targetPresetSnapshot,
        count,
        totalMs: gpuSummary.totalMs,
        sessionId: gpuSummary.sessionId || null,
        deviceName: gpuSummary.deviceName,
        resLabel: gpuSummary.resLabel,
      };

      $('resultsModePill').textContent = 'CPU vs GPU';
      $('resultsModePill').className = 'count-pill green';

      $('metricCount').textContent = `${count}`;
      $('metricRes').textContent = gpuSummary.resLabel;
      $('metricTime').textContent = formatDuration(gpuSummary.totalMs);
      $('metricPerImg').textContent = `CPU ${formatDuration(cpuSummary.totalMs)}`;
      $('metricFps').textContent = `${gpuFps.toFixed(1)} FPS`;
      $('metricMode').textContent = `CPU ${cpuFps.toFixed(1)} FPS`;
      $('metricSpeedup').textContent = `${speedup.toFixed(2)}×`;
      $('metricCompareSub').textContent = `${fasterPct}% faster on GPU`;

      const initialIdx = state.inputIndex < count ? state.inputIndex : 0;
      await showResultPreview(initialIdx);

      const resp = await fetch('/api/benchmarks', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          folderName: state.folderName || 'Selected Files',
          imageCount: count,
          mode: 'COMPARE',
          engine: engineLabel,
          deviceName: `CPU: ${cpuSummary.deviceName} · GPU: ${gpuSummary.deviceName}`,
          cpuDeviceName: cpuSummary.deviceName,
          gpuDeviceName: gpuSummary.deviceName,
          resolution: gpuSummary.resLabel,
          operations: getOpsLabels(opsSnapshot),
          totalMs: gpuSummary.totalMs,
          cpuTotalMs: cpuSummary.totalMs,
          gpuTotalMs: gpuSummary.totalMs,
          speedup,
        }),
      });
      if (resp.ok) {
        const data = await resp.json();
        state.history = data.history || [];
        renderHistoryModal();
      }
      return;
    }

    // Single-Mode Run (CPU OR GPU — no speedup calculation)
    const summary = await runEngineOnce(activeEngine, activeMode, opsSnapshot, targetPresetSnapshot);
    if (!summary || summary.count === 0) return;

    state.hasResults = true;
    state.resultRunMeta = {
      engine: activeEngine,
      mode: activeMode,
      ops: opsSnapshot,
      targetPreset: targetPresetSnapshot,
      count: summary.count,
      totalMs: summary.totalMs,
      sessionId: summary.sessionId || null,
      deviceName: summary.deviceName,
      resLabel: summary.resLabel,
    };

    const avgMs = summary.totalMs / summary.count;
    const fps = (summary.count * 1000) / Math.max(summary.totalMs, 0.001);
    const engineLabel = activeEngine === 'nvidia'
      ? (activeMode === 'gpu' ? 'NVIDIA CUDA' : 'OpenCV C++ (CPU)')
      : (activeMode === 'gpu' ? 'Integrated GPU' : 'CPU Sequential');

    $('resultsModePill').textContent = engineLabel;
    $('resultsModePill').className = 'count-pill green';

    $('metricCount').textContent = `${summary.count}`;
    $('metricRes').textContent = summary.resLabel;
    $('metricTime').textContent = formatDuration(summary.totalMs);
    $('metricPerImg').textContent = `${avgMs.toFixed(2)} ms / img`;
    $('metricFps').textContent = `${fps.toFixed(1)} FPS`;
    $('metricMode').textContent = engineLabel;
    $('metricSpeedup').textContent = '—';
    $('metricCompareSub').textContent = 'Single mode run';

    const initialIdx = state.inputIndex < summary.count ? state.inputIndex : 0;
    await showResultPreview(initialIdx);

    const resp = await fetch('/api/benchmarks', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        folderName: state.folderName || 'Selected Files',
        imageCount: summary.count,
        mode: activeMode.toUpperCase(),
        engine: engineLabel,
        deviceName: summary.deviceName,
        resolution: summary.resLabel,
        operations: getOpsLabels(opsSnapshot),
        totalMs: summary.totalMs,
        speedup: null,
      }),
    });
    if (resp.ok) {
      const data = await resp.json();
      state.history = data.history || [];
      renderHistoryModal();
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
  }
}

async function rgbaToPngUint8(rgba, w, h) {
  exportCanvas.width = w;
  exportCanvas.height = h;
  exportCtx.putImageData(new ImageData(new Uint8ClampedArray(rgba), w, h), 0, 0);
  const blob = await new Promise((resolve) => exportCanvas.toBlob(resolve, 'image/png'));
  return new Uint8Array(await blob.arrayBuffer());
}

async function saveWholeFolder() {
  if (!state.hasResults || !state.resultRunMeta) return;
  const meta = state.resultRunMeta;
  const total = meta.count;
  const folderClean = (state.folderName || 'processed').replace(/[^a-zA-Z0-9_-]/g, '_');

  const btn = $('saveFolderBtn');
  const btnText = $('saveFolderBtnText');
  btn.disabled = true;

  try {
    // Prefer native Directory Picker (writes actual folder of PNGs on localhost Chromium/Edge)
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

        let pngBytes;
        if (meta.engine === 'nvidia') {
          const res = await fetch(`/api/python/preview?sessionId=${encodeURIComponent(meta.sessionId)}&index=${i}`);
          pngBytes = new Uint8Array(await res.arrayBuffer());
        } else {
          let frame = state.resultCache.get(i);
          if (!frame) frame = await computeSingleIntegratedFrame(i, meta);
          pngBytes = await rgbaToPngUint8(frame.rgba, frame.width, frame.height);
        }

        const fileHandle = await subDir.getFileHandle(outName, { create: true });
        const writable = await fileHandle.createWritable();
        await writable.write(pngBytes);
        await writable.close();
      }

      btnText.textContent = 'Saved!';
      setTimeout(() => { btnText.textContent = 'Save Folder'; }, 1800);
      return;
    }

    // Fallback for browsers without showDirectoryPicker: download ZIP containing entire folder
    if (meta.engine === 'nvidia') {
      window.location.href = `/api/python/download-zip?sessionId=${encodeURIComponent(meta.sessionId)}&folderName=${encodeURIComponent(folderClean)}`;
      return;
    }

    const zipEntries = [];
    for (let i = 0; i < total; i++) {
      btnText.textContent = `Zipping ${i + 1}/${total}...`;
      const baseName = (state.files[i]?.name || `img_${i}`).replace(/\.[^.]+$/, '');
      let frame = state.resultCache.get(i);
      if (!frame) frame = await computeSingleIntegratedFrame(i, meta);
      const pngBytes = await rgbaToPngUint8(frame.rgba, frame.width, frame.height);
      zipEntries.push({
        name: `${folderClean}_${meta.mode}/${String(i + 1).padStart(4, '0')}_${baseName}.png`,
        bytes: pngBytes,
      });
    }

    const zipBlob = buildZipBlob(zipEntries);
    const link = document.createElement('a');
    link.href = URL.createObjectURL(zipBlob);
    link.download = `Parasight_${folderClean}_${meta.mode}.zip`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 5000);
  } finally {
    btn.disabled = false;
    if (btnText.textContent !== 'Saved!') btnText.textContent = 'Save Folder';
  }
}

function renderHistoryModal() {
  $('historyCountTag').textContent = String(state.history.length);
  const list = $('historyList');

  if (!state.history.length) {
    list.innerHTML = '<div class="history-empty">No folders have been processed yet. Upload a folder and click <strong>Process</strong> to record execution history.</div>';
    return;
  }

  list.innerHTML = state.history
    .map((raw) => {
      const folderName = raw.folderName || raw.fileName || 'Folder';
      const imageCount = Number(raw.imageCount || raw.iterations || 1);
      const mode = raw.mode || (raw.gpuMs > 0 && raw.cpuMs > 0 ? 'COMPARE' : raw.gpuMs > 0 ? 'GPU' : 'CPU');
      const isCompare = mode === 'COMPARE';
      const engine = raw.engine || (mode === 'GPU' ? 'Integrated GPU' : 'CPU Sequential');
      const deviceName = raw.deviceName || raw.gpuRenderer || engine;
      const resolution = raw.resolution || (raw.width && raw.height ? `${raw.width}×${raw.height}` : 'Original');

      const timeStr = new Date(raw.timestamp).toLocaleString([], {
        month: 'short',
        day: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
      });
      const opsStr = Array.isArray(raw.operations) && raw.operations.length
        ? raw.operations.join(', ')
        : 'None';

      if (isCompare) {
        const cpuTotal = Number(raw.cpuTotalMs ?? raw.cpuMs ?? 0);
        const gpuTotal = Number(raw.gpuTotalMs ?? raw.gpuMs ?? raw.totalMs ?? 0);
        const cpuPerImg = Number(raw.cpuMsPerImg ?? (cpuTotal / Math.max(1, imageCount)));
        const gpuPerImg = Number(raw.gpuMsPerImg ?? (gpuTotal / Math.max(1, imageCount)));
        const gpuFps = Number(raw.gpuFps ?? ((imageCount * 1000) / Math.max(0.001, gpuTotal)));
        const speedupText = raw.speedup ? `${raw.speedup}×` : `${(cpuTotal / Math.max(0.001, gpuTotal)).toFixed(2)}×`;

        return `
          <div class="history-entry">
            <div class="history-entry-top">
              <div class="history-folder">
                <span>${escapeHtml(folderName)}</span>
                <span class="count-pill green">CPU vs GPU · ${escapeHtml(engine)}</span>
              </div>
              <span class="history-time">${escapeHtml(timeStr)}</span>
            </div>
            <div class="history-metrics-row">
              <div class="hm-item">
                <div class="hm-k">Images</div>
                <div class="hm-v">${imageCount}</div>
              </div>
              <div class="hm-item">
                <div class="hm-k">CPU Time</div>
                <div class="hm-v">${formatDuration(cpuTotal)} <span style="font-size:12px;font-weight:600;color:var(--text-secondary);">(${cpuPerImg.toFixed(1)} ms/img)</span></div>
              </div>
              <div class="hm-item">
                <div class="hm-k">GPU Time</div>
                <div class="hm-v">${formatDuration(gpuTotal)} <span style="font-size:12px;font-weight:600;color:var(--text-secondary);">(${gpuPerImg.toFixed(1)} ms/img)</span></div>
              </div>
              <div class="hm-item">
                <div class="hm-k">GPU Rate</div>
                <div class="hm-v">${gpuFps.toFixed(1)} FPS</div>
              </div>
              <div class="hm-item">
                <div class="hm-k">Speedup</div>
                <div class="hm-v" style="color:var(--accent-orange);">${speedupText}</div>
              </div>
            </div>
            <div class="history-meta-line">
              <span><strong>Operations:</strong> ${escapeHtml(opsStr)} (${escapeHtml(resolution)})</span>
              <div class="history-devices-row">
                <span><strong>CPU Device:</strong> ${escapeHtml(raw.cpuDeviceName || `${state.systemInfo.cpuModel} (${state.systemInfo.cpuCores} cores)`)}</span>
                <span><strong>GPU Device:</strong> ${escapeHtml(raw.gpuDeviceName || deviceName)}</span>
              </div>
            </div>
          </div>
        `;
      }

      const totalMs = Number(
        raw.totalMs ?? (mode === 'GPU' ? raw.gpuMs : raw.cpuMs) ?? 0
      );
      const msPerImg = Number(raw.msPerImg ?? (totalMs / Math.max(1, imageCount)));
      const fps = Number(raw.fps ?? ((imageCount * 1000) / Math.max(0.001, totalMs)));
      const pillClass = mode === 'GPU' ? 'orange' : '';

      return `
        <div class="history-entry">
          <div class="history-entry-top">
            <div class="history-folder">
              <span>${escapeHtml(folderName)}</span>
              <span class="count-pill ${pillClass}">${escapeHtml(mode)} · ${escapeHtml(engine)}</span>
            </div>
            <span class="history-time">${escapeHtml(timeStr)}</span>
          </div>
          <div class="history-metrics-row">
            <div class="hm-item">
              <div class="hm-k">Images</div>
              <div class="hm-v">${imageCount}</div>
            </div>
            <div class="hm-item">
              <div class="hm-k">Total Time</div>
              <div class="hm-v">${formatDuration(totalMs)}</div>
            </div>
            <div class="hm-item">
              <div class="hm-k">Per Image</div>
              <div class="hm-v">${msPerImg.toFixed(2)} ms</div>
            </div>
            <div class="hm-item">
              <div class="hm-k">Throughput</div>
              <div class="hm-v">${fps.toFixed(1)} FPS</div>
            </div>
            <div class="hm-item">
              <div class="hm-k">Speedup</div>
              <div class="hm-v">—</div>
            </div>
          </div>
          <div class="history-meta-line">
            <span><strong>Operations:</strong> ${escapeHtml(opsStr)} (${escapeHtml(resolution)})</span>
            <span><strong>Device:</strong> ${escapeHtml(deviceName)}</span>
          </div>
        </div>
      `;
    })
    .join('');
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
  state.folderName = rel.includes('/') ? rel.split('/')[0] : 'Selected Files';
  state.files = images;
  state.inputIndex = 0;
  state.pythonSessionId = null; // new folder needs new upload session if NVIDIA CUDA engine used

  resetResultsUI();
  showInputPreview(0);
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
  // Auto-detect NVIDIA CUDA vs. Integrated GPU
  try {
    const [sysRes, benchRes] = await Promise.all([
      fetch('/api/system-info'),
      fetch('/api/benchmarks'),
    ]);
    if (sysRes.ok) {
      const sys = await sysRes.json();
      state.systemInfo = sys;
      state.engine = sys.cudaAvailable ? 'nvidia' : 'integrated';
      updateEngineToggleUI();
    }
    if (benchRes.ok) {
      const data = await benchRes.json();
      state.history = data.history || [];
      renderHistoryModal();
    }
  } catch {
    state.engine = 'integrated';
    updateEngineToggleUI();
  }

  // Header Engine Toggle
  document.querySelectorAll('.engine-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      if (state.isProcessing) return;
      state.engine = btn.dataset.engine;
      updateEngineToggleUI();
    });
  });

  // Theme Toggle
  $('themeBtn').addEventListener('click', () => {
    state.isDark = !state.isDark;
    $('spaShell').classList.toggle('dark-theme', state.isDark);
    $('iconMoon').style.display = state.isDark ? 'none' : 'block';
    $('iconSun').style.display = state.isDark ? 'block' : 'none';
  });

  // Team Dropdown
  $('teamPill').addEventListener('click', (e) => {
    e.stopPropagation();
    $('teamDropdown').classList.toggle('open');
  });
  document.addEventListener('click', () => $('teamDropdown').classList.remove('open'));

  // History Modal
  $('historyBtn').addEventListener('click', () => {
    renderHistoryModal();
    $('historyModalBackdrop').classList.add('open');
  });
  $('closeHistoryBtn').addEventListener('click', () => {
    $('historyModalBackdrop').classList.remove('open');
  });
  $('historyModalBackdrop').addEventListener('click', (e) => {
    if (e.target === $('historyModalBackdrop')) {
      $('historyModalBackdrop').classList.remove('open');
    }
  });
  $('clearHistoryBtn').addEventListener('click', async () => {
    await fetch('/api/benchmarks', { method: 'DELETE' });
    state.history = [];
    renderHistoryModal();
  });

  // Folder Upload & Drag/Drop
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

  // Operation Toggles
  [
    ['opResize', 'resize'],
    ['opGrayscale', 'grayscale'],
    ['opGaussian', 'gaussian'],
    ['opSobel', 'sobel'],
  ].forEach(([btnId, key]) => {
    $(btnId).addEventListener('click', () => {
      state.operations[key] = !state.operations[key];
      updateOperationUI();
    });
  });

  $('resizeSelect').addEventListener('change', (e) => {
    state.targetPreset = e.target.value;
  });

  // CPU / GPU Toggle
  document.querySelectorAll('.device-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.device-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.device = btn.dataset.device;
    });
  });

  $('processBtn').addEventListener('click', () => processFolder(false));
  $('processBothBtn').addEventListener('click', () => processFolder(true));
  $('saveFolderBtn').addEventListener('click', saveWholeFolder);

  updateOperationUI();
}

document.addEventListener('DOMContentLoaded', init);
