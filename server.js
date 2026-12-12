const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const { spawn, execFile } = require('node:child_process');

const PORT = Number(process.env.PORT) || 3000;
const PUBLIC_DIR = path.join(__dirname, 'public');
const RESULTS_DIR = path.join(__dirname, 'results');
const HISTORY_FILE = path.join(RESULTS_DIR, 'web_benchmarks.json');
const SESSIONS_ROOT = path.join(os.tmpdir(), 'parasight-sessions');
const DATASETS_DIR = process.env.PARASIGHT_DATASETS_DIR || path.join(__dirname, 'datasets');
const VALID_IMG_EXT = /\.(jpe?g|png|webp|bmp)$/i;

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.bmp': 'image/bmp',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
};

function probeOneBinary(bin) {
  return new Promise((resolve) => {
    if (bin.includes(path.sep) && !fs.existsSync(bin)) {
      resolve(null);
      return;
    }
    execFile(bin, [path.join(__dirname, 'processor.py'), '--probe'], { encoding: 'utf8', timeout: 45000 }, (err, stdout) => {
      if (err) {
        resolve(null);
        return;
      }
      try {
        resolve({ bin, probe: JSON.parse(stdout.trim()) });
      } catch {
        resolve(null);
      }
    });
  });
}

async function detectPythonBinary() {
  const candidates = [
    process.env.PYTHON_BIN,
    path.join(__dirname, '.venv', 'Scripts', 'python.exe'),
    path.join(__dirname, '.venv', 'bin', 'python'),
    path.join(os.homedir(), 'anaconda3', 'envs', 'utility', 'bin', 'python'),
    path.join(os.homedir(), 'miniconda3', 'envs', 'utility', 'bin', 'python'),
    'python3',
    'python',
  ].filter(Boolean);

  let bestFallback = null;
  for (const bin of candidates) {
    const found = await probeOneBinary(bin);
    if (!found) continue;
    if (found.probe && found.probe.cudaAvailable) return found;
    if (found.probe && found.probe.integratedGpuAvailable && (!bestFallback || !bestFallback.probe?.integratedGpuAvailable)) {
      bestFallback = found;
    } else if (!bestFallback && found.probe && (found.probe.cv2 || found.probe.torch)) {
      bestFallback = found;
    } else if (!bestFallback) {
      bestFallback = found;
    }
  }
  if (bestFallback) return bestFallback;

  return {
    bin: null,
    probe: {
      python: null,
      cv2: false,
      torch: false,
      moderngl: false,
      cudaAvailable: false,
      cudaDeviceName: null,
      cudaSms: 0,
      integratedGpuAvailable: false,
      integratedDeviceName: null,
    },
  };
}

let pythonInfoPromise = detectPythonBinary();
const pythonProgressMap = new Map();
const pythonChildMap = new Map();

function getPythonInfo(refresh = false) {
  if (refresh) pythonInfoPromise = detectPythonBinary();
  return pythonInfoPromise;
}

function readHistory() {
  try {
    if (fs.existsSync(HISTORY_FILE)) {
      const parsed = JSON.parse(fs.readFileSync(HISTORY_FILE, 'utf8'));
      return Array.isArray(parsed) ? parsed : [];
    }
  } catch {
    // Ignore malformed file
  }
  return [];
}

function writeHistory(entries) {
  fs.mkdirSync(RESULTS_DIR, { recursive: true });
  fs.writeFileSync(HISTORY_FILE, JSON.stringify(entries.slice(0, 100), null, 2));
}

function sendJson(res, statusCode, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(statusCode, {
    'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': Buffer.byteLength(body),
    'Cache-Control': 'no-store',
  });
  res.end(body);
}

function readRequestBody(req, maxBytes = 40 * 1024 * 1024) {
  return new Promise((resolve, reject) => {
    let size = 0;
    const chunks = [];
    req.on('data', (chunk) => {
      size += chunk.length;
      if (size > maxBytes) {
        reject(new Error('Payload too large'));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
    req.on('error', reject);
  });
}

function sanitizeSessionId(raw) {
  return String(raw || '').replace(/[^a-zA-Z0-9_-]/g, '').slice(0, 48);
}

function getSessionPaths(sessionId) {
  const clean = sanitizeSessionId(sessionId);
  if (!clean) return null;
  const base = path.join(SESSIONS_ROOT, clean);
  return {
    id: clean,
    base,
    input: path.join(base, 'input'),
    output: path.join(base, 'output'),
  };
}

// Pure Node.js CRC32 + uncompressed ZIP builder for Save Folder fallback
const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let j = 0; j < 8; j++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[i] = c >>> 0;
  }
  return table;
})();

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function buildZipBuffer(files) {
  const localParts = [];
  const centralParts = [];
  let offset = 0;

  for (const { name, data } of files) {
    const nameBuf = Buffer.from(name, 'utf8');
    const crc = crc32(data);

    const localHeader = Buffer.alloc(30);
    localHeader.writeUInt32LE(0x04034b50, 0);
    localHeader.writeUInt16LE(20, 4);
    localHeader.writeUInt16LE(0, 6);
    localHeader.writeUInt16LE(0, 8);
    localHeader.writeUInt16LE(0, 10);
    localHeader.writeUInt16LE(0, 12);
    localHeader.writeUInt32LE(crc, 14);
    localHeader.writeUInt32LE(data.length, 18);
    localHeader.writeUInt32LE(data.length, 22);
    localHeader.writeUInt16LE(nameBuf.length, 26);
    localHeader.writeUInt16LE(0, 28);

    localParts.push(localHeader, nameBuf, data);

    const centralHeader = Buffer.alloc(46);
    centralHeader.writeUInt32LE(0x02014b50, 0);
    centralHeader.writeUInt16LE(20, 4);
    centralHeader.writeUInt16LE(20, 6);
    centralHeader.writeUInt16LE(0, 8);
    centralHeader.writeUInt16LE(0, 10);
    centralHeader.writeUInt16LE(0, 12);
    centralHeader.writeUInt16LE(0, 14);
    centralHeader.writeUInt32LE(crc, 16);
    centralHeader.writeUInt32LE(data.length, 20);
    centralHeader.writeUInt32LE(data.length, 24);
    centralHeader.writeUInt16LE(nameBuf.length, 28);
    centralHeader.writeUInt16LE(0, 30);
    centralHeader.writeUInt16LE(0, 32);
    centralHeader.writeUInt16LE(0, 34);
    centralHeader.writeUInt16LE(0, 36);
    centralHeader.writeUInt32LE(0, 38);
    centralHeader.writeUInt32LE(offset, 42);

    centralParts.push(centralHeader, nameBuf);
    offset += localHeader.length + nameBuf.length + data.length;
  }

  const centralSize = centralParts.reduce((s, b) => s + b.length, 0);
  const eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(0x06054b50, 0);
  eocd.writeUInt16LE(0, 4);
  eocd.writeUInt16LE(0, 6);
  eocd.writeUInt16LE(files.length, 8);
  eocd.writeUInt16LE(files.length, 10);
  eocd.writeUInt32LE(centralSize, 12);
  eocd.writeUInt32LE(offset, 16);
  eocd.writeUInt16LE(0, 20);

  return Buffer.concat([...localParts, ...centralParts, eocd]);
}

function serveStatic(reqPath, res) {
  if (reqPath === '/logo.jpeg') {
    const logoPath = path.join(__dirname, 'logo.jpeg');
    fs.readFile(logoPath, (err, data) => {
      if (err) {
        res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
        res.end('Logo Not Found');
        return;
      }
      res.writeHead(200, { 'Content-Type': 'image/jpeg', 'Content-Length': data.length });
      res.end(data);
    });
    return;
  }

  const cleanPath = reqPath === '/' ? 'index.html' : reqPath.replace(/^\/+/, '');
  const resolved = path.resolve(PUBLIC_DIR, cleanPath);

  if (!resolved.startsWith(PUBLIC_DIR + path.sep) && resolved !== PUBLIC_DIR) {
    res.writeHead(403, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Forbidden');
    return;
  }

  fs.readFile(resolved, (err, data) => {
    if (err) {
      res.writeHead(err.code === 'ENOENT' ? 404 : 500, { 'Content-Type': 'text/plain; charset=utf-8' });
      res.end(err.code === 'ENOENT' ? 'Not Found' : 'Internal Server Error');
      return;
    }
    const ext = path.extname(resolved).toLowerCase();
    res.writeHead(200, {
      'Content-Type': MIME_TYPES[ext] || 'application/octet-stream',
      'Content-Length': data.length,
    });
    res.end(data);
  });
}

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url || '/', `http://${req.headers.host || 'localhost'}`);

  // System & Hardware Auto-Detection
  if (req.method === 'GET' && url.pathname === '/api/system-info') {
    const pyInfo = await getPythonInfo(url.searchParams.get('refresh') === '1');
    const cpus = os.cpus();
    return sendJson(res, 200, {
      hostname: os.hostname(),
      platform: `${os.type()} ${os.release()} (${os.arch()})`,
      cpuModel: cpus[0]?.model?.trim() || 'CPU',
      cpuCores: cpus.length,
      totalMemoryGB: +(os.totalmem() / 1024 ** 3).toFixed(1),
      nodeVersion: process.version,
      pythonReady: Boolean(pyInfo.bin),
      ...pyInfo.probe,
    });
  }

  // Benchmarks History CRUD
  if (req.method === 'GET' && url.pathname === '/api/benchmarks') {
    return sendJson(res, 200, { history: readHistory() });
  }

  if (req.method === 'POST' && url.pathname === '/api/benchmarks') {
    try {
      const raw = await readRequestBody(req, 256 * 1024);
      const entry = JSON.parse(raw);
      const count = Math.max(1, Number(entry.imageCount) || 1);
      const mode = String(entry.mode || 'GPU').toUpperCase();
      const totalMs = Math.max(0.001, Number(entry.totalMs) || 0);
      const isCompare = mode === 'COMPARE';
      const cpuTotalMs = isCompare ? Math.max(0.001, Number(entry.cpuTotalMs) || 0) : null;
      const gpuTotalMs = isCompare ? Math.max(0.001, Number(entry.gpuTotalMs) || 0) : null;

      const sanitizeSeries = (arr, maxPoints = 240) => {
        if (!Array.isArray(arr) || !arr.length) return null;
        const clean = arr.map((v) => Number(v)).filter((v) => Number.isFinite(v) && v >= 0);
        if (!clean.length) return null;
        if (clean.length <= maxPoints) return clean.map((v) => +v.toFixed(3));
        const sampled = [];
        for (let i = 0; i < maxPoints; i++) {
          const idx = Math.min(clean.length - 1, Math.round((i * (clean.length - 1)) / (maxPoints - 1)));
          sampled.push(+clean[idx].toFixed(3));
        }
        return sampled;
      };

      const sanitizeStats = (s) => {
        if (!s || typeof s !== 'object') return null;
        const keys = ['minMs', 'maxMs', 'avgMs', 'medianMs', 'p95Ms', 'stdDevMs'];
        const out = {};
        let hasAny = false;
        for (const k of keys) {
          const val = Number(s[k]);
          if (Number.isFinite(val) && val >= 0) {
            out[k] = +val.toFixed(3);
            hasAny = true;
          }
        }
        return hasAny ? out : null;
      };

      const sanitizeMeta = (m) => {
        if (!m || typeof m !== 'object') return null;
        const out = {};
        if (Number.isFinite(Number(m.workers))) out.workers = Number(m.workers);
        if (Number.isFinite(Number(m.batchSize))) out.batchSize = Number(m.batchSize);
        if (Number.isFinite(Number(m.cudaSms))) out.cudaSms = Number(m.cudaSms);
        return Object.keys(out).length ? out : null;
      };

      const wallMsNum = Number(entry.wallMs);
      const wallMs = Number.isFinite(wallMsNum) && wallMsNum > 0 ? +wallMsNum.toFixed(2) : null;
      const cpuWallNum = Number(entry.cpuWallMs);
      const cpuWallMs = isCompare && Number.isFinite(cpuWallNum) && cpuWallNum > 0 ? +cpuWallNum.toFixed(2) : null;
      const gpuWallNum = Number(entry.gpuWallMs);
      const gpuWallMs = isCompare && Number.isFinite(gpuWallNum) && gpuWallNum > 0 ? +gpuWallNum.toFixed(2) : null;

      const speedupVal = isCompare && cpuTotalMs && gpuTotalMs ? +(cpuTotalMs / gpuTotalMs).toFixed(2) : null;
      const wallSpeedupVal = isCompare && cpuWallMs && gpuWallMs ? +(cpuWallMs / gpuWallMs).toFixed(2) : null;
      const cpuExecMeta = isCompare ? sanitizeMeta(entry.cpuExecMeta) : null;
      const gpuExecMeta = isCompare ? sanitizeMeta(entry.gpuExecMeta) : null;
      const singleExecMeta = !isCompare ? sanitizeMeta(entry.execMeta) : null;

      const hwRaw = entry.hardware && typeof entry.hardware === 'object' ? entry.hardware : {};
      const hardware = {
        cpuModel: hwRaw.cpuModel ? String(hwRaw.cpuModel).slice(0, 120) : null,
        cpuCores: Number.isFinite(Number(hwRaw.cpuCores)) ? Number(hwRaw.cpuCores) : null,
        totalMemoryGB: Number.isFinite(Number(hwRaw.totalMemoryGB)) ? Number(hwRaw.totalMemoryGB) : null,
        cudaDeviceName: hwRaw.cudaDeviceName ? String(hwRaw.cudaDeviceName).slice(0, 120) : null,
        cudaSms: Number.isFinite(Number(hwRaw.cudaSms)) ? Number(hwRaw.cudaSms) : null,
        webglRenderer: hwRaw.webglRenderer ? String(hwRaw.webglRenderer).slice(0, 140) : null,
      };

      const smCount = (gpuExecMeta && gpuExecMeta.cudaSms) || hardware.cudaSms || null;
      const cudaSmEfficiency = speedupVal && smCount ? +(speedupVal / smCount).toFixed(4) : null;

      const record = {
        id: Date.now(),
        timestamp: new Date().toISOString(),
        folderName: String(entry.folderName || 'Selected Files').slice(0, 80),
        imageCount: count,
        mode,
        executionType: entry.executionType ? String(entry.executionType).slice(0, 48) : 'Parallel',
        engine: String(entry.engine || 'Integrated GPU').slice(0, 60),
        deviceName: String(entry.deviceName || '').slice(0, 280),
        cpuDeviceName: entry.cpuDeviceName ? String(entry.cpuDeviceName).slice(0, 140) : null,
        gpuDeviceName: entry.gpuDeviceName ? String(entry.gpuDeviceName).slice(0, 140) : null,
        resolution: String(entry.resolution || 'Original').slice(0, 40),
        operations: Array.isArray(entry.operations) ? entry.operations.slice(0, 8) : [],
        totalMs: +totalMs.toFixed(2),
        wallMs,
        overheadMs: wallMs !== null ? +Math.max(0, wallMs - totalMs).toFixed(2) : null,
        msPerImg: +(totalMs / count).toFixed(2),
        fps: +((count * 1000) / totalMs).toFixed(1),
        cpuTotalMs: cpuTotalMs !== null ? +cpuTotalMs.toFixed(2) : null,
        gpuTotalMs: gpuTotalMs !== null ? +gpuTotalMs.toFixed(2) : null,
        cpuWallMs,
        gpuWallMs,
        cpuOverheadMs: cpuWallMs !== null && cpuTotalMs !== null ? +Math.max(0, cpuWallMs - cpuTotalMs).toFixed(2) : null,
        gpuOverheadMs: gpuWallMs !== null && gpuTotalMs !== null ? +Math.max(0, gpuWallMs - gpuTotalMs).toFixed(2) : null,
        cpuMsPerImg: cpuTotalMs !== null ? +(cpuTotalMs / count).toFixed(2) : null,
        gpuMsPerImg: gpuTotalMs !== null ? +(gpuTotalMs / count).toFixed(2) : null,
        cpuFps: cpuTotalMs !== null ? +((count * 1000) / cpuTotalMs).toFixed(1) : null,
        gpuFps: gpuTotalMs !== null ? +((count * 1000) / gpuTotalMs).toFixed(1) : null,
        speedup: speedupVal,
        wallSpeedup: wallSpeedupVal,
        cudaSmEfficiency,
        stats: !isCompare ? sanitizeStats(entry.stats) : null,
        cpuStats: isCompare ? sanitizeStats(entry.cpuStats) : null,
        gpuStats: isCompare ? sanitizeStats(entry.gpuStats) : null,
        execMeta: singleExecMeta,
        cpuExecMeta,
        gpuExecMeta,
        hardware,
        perImageMs: !isCompare ? sanitizeSeries(entry.perImageMs) : null,
        cpuPerImageMs: isCompare ? sanitizeSeries(entry.cpuPerImageMs) : null,
        gpuPerImageMs: isCompare ? sanitizeSeries(entry.gpuPerImageMs) : null,
      };
      const updated = [record, ...readHistory()];
      writeHistory(updated);
      return sendJson(res, 201, { saved: record, history: updated.slice(0, 100) });
    } catch (err) {
      return sendJson(res, 400, { error: err.message || 'Invalid JSON' });
    }
  }

  if (req.method === 'DELETE' && url.pathname === '/api/benchmarks') {
    writeHistory([]);
    return sendJson(res, 200, { history: [] });
  }

  // Python Session Endpoints (NVIDIA CUDA / OpenCV C++ Backend)
  const getExistingIndices = (inputDir) => {
    if (!fs.existsSync(inputDir)) return [];
    return fs
      .readdirSync(inputDir)
      .map((name) => {
        const m = name.match(/^(\d{6})\./);
        return m ? Number(m[1]) : -1;
      })
      .filter((idx) => idx >= 0)
      .sort((a, b) => a - b);
  };

  const resolveServerDataset = (name) => {
    const clean = String(name || '').trim();
    if (!clean || clean.includes('/') || clean.includes('\\') || clean.includes('..')) return null;
    if (!fs.existsSync(DATASETS_DIR)) return null;
    const candidate = path.resolve(DATASETS_DIR, clean);
    if (!candidate.startsWith(path.resolve(DATASETS_DIR) + path.sep)) return null;
    if (!fs.existsSync(candidate) || !fs.statSync(candidate).isDirectory()) return null;
    const files = fs.readdirSync(candidate).filter((f) => VALID_IMG_EXT.test(f)).sort();
    if (!files.length) return null;
    return { name: clean, dir: candidate, files };
  };

  const listServerDatasets = () => {
    if (!fs.existsSync(DATASETS_DIR)) return [];
    const entries = fs.readdirSync(DATASETS_DIR, { withFileTypes: true });
    const out = [];
    for (const ent of entries) {
      if (!ent.isDirectory()) continue;
      const ds = resolveServerDataset(ent.name);
      if (ds) out.push({ name: ds.name, count: ds.files.length });
    }
    return out.sort((a, b) => a.name.localeCompare(b.name));
  };

  const linkDatasetToSession = (ds, inputDir) => {
    ds.files.forEach((fname, idx) => {
      const ext = path.extname(fname).toLowerCase() || '.jpg';
      const src = path.join(ds.dir, fname);
      const dst = path.join(inputDir, `${String(idx).padStart(6, '0')}${ext}`);
      if (fs.existsSync(dst)) return;
      try {
        fs.symlinkSync(src, dst);
      } catch {
        fs.copyFileSync(src, dst);
      }
    });
  };

  if (req.method === 'GET' && url.pathname === '/api/python/datasets') {
    return sendJson(res, 200, { datasets: listServerDatasets() });
  }

  if (req.method === 'POST' && url.pathname === '/api/python/use-server-dataset') {
    try {
      const raw = await readRequestBody(req, 64 * 1024);
      const body = raw.trim() ? JSON.parse(raw) : {};
      const ds = resolveServerDataset(body.datasetName);
      if (!ds) return sendJson(res, 404, { error: 'Server dataset not found' });

      const folderKey = `server_ds:${ds.name}#${ds.files.length}`;
      if (fs.existsSync(SESSIONS_ROOT)) {
        for (const dirName of fs.readdirSync(SESSIONS_ROOT)) {
          const metaPath = path.join(SESSIONS_ROOT, dirName, 'meta.json');
          if (!fs.existsSync(metaPath)) continue;
          try {
            const meta = JSON.parse(fs.readFileSync(metaPath, 'utf8'));
            if (meta.folderKey === folderKey) {
              const existingPaths = getSessionPaths(dirName);
              if (existingPaths && getExistingIndices(existingPaths.input).length === ds.files.length) {
                return sendJson(res, 200, {
                  sessionId: dirName,
                  folderName: ds.name,
                  count: ds.files.length,
                  names: ds.files,
                  reused: true,
                });
              }
            }
          } catch {
            // Ignore malformed meta
          }
        }
      }

      const id = `ps_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
      const paths = getSessionPaths(id);
      fs.mkdirSync(paths.input, { recursive: true });
      fs.mkdirSync(paths.output, { recursive: true });
      linkDatasetToSession(ds, paths.input);
      fs.writeFileSync(
        path.join(paths.base, 'meta.json'),
        JSON.stringify({ folderKey, total: ds.files.length, createdAt: Date.now() })
      );
      return sendJson(res, 201, {
        sessionId: id,
        folderName: ds.name,
        count: ds.files.length,
        names: ds.files,
        reused: false,
      });
    } catch (err) {
      return sendJson(res, 400, { error: err.message || 'Invalid request' });
    }
  }

  if (req.method === 'POST' && url.pathname === '/api/python/session') {
    let body = {};
    try {
      const raw = await readRequestBody(req, 64 * 1024);
      if (raw.trim()) body = JSON.parse(raw);
    } catch {
      body = {};
    }

    const folderKey = body.folderKey ? String(body.folderKey).slice(0, 200) : '';
    const folderName = body.folderName ? String(body.folderName).slice(0, 120) : '';
    const total = Number(body.total) || 0;

    if (folderKey && fs.existsSync(SESSIONS_ROOT)) {
      const dirs = fs.readdirSync(SESSIONS_ROOT);
      for (const dirName of dirs) {
        const metaPath = path.join(SESSIONS_ROOT, dirName, 'meta.json');
        if (!fs.existsSync(metaPath)) continue;
        try {
          const meta = JSON.parse(fs.readFileSync(metaPath, 'utf8'));
          if (meta.folderKey === folderKey && (!total || meta.total === total)) {
            const paths = getSessionPaths(dirName);
            if (paths && fs.existsSync(paths.input)) {
              const existingIndices = getExistingIndices(paths.input);
              return sendJson(res, 200, {
                sessionId: dirName,
                existingIndices,
                reused: true,
              });
            }
          }
        } catch {
          // Ignore corrupted meta
        }
      }
    }

    const id = `ps_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
    const paths = getSessionPaths(id);
    fs.mkdirSync(paths.input, { recursive: true });
    fs.mkdirSync(paths.output, { recursive: true });

    // Auto-link matching local/Colab dataset folder in datasets/ so 0 bytes upload is needed
    const matchedDs = folderName ? resolveServerDataset(folderName) : null;
    if (matchedDs && (!total || matchedDs.files.length === total)) {
      linkDatasetToSession(matchedDs, paths.input);
      if (folderKey) {
        fs.writeFileSync(
          path.join(paths.base, 'meta.json'),
          JSON.stringify({ folderKey, total: matchedDs.files.length, createdAt: Date.now() })
        );
      }
      return sendJson(res, 200, {
        sessionId: id,
        existingIndices: getExistingIndices(paths.input),
        reused: true,
        serverMatched: true,
      });
    }

    if (folderKey) {
      fs.writeFileSync(
        path.join(paths.base, 'meta.json'),
        JSON.stringify({ folderKey, total, createdAt: Date.now() })
      );
    }
    return sendJson(res, 201, { sessionId: id, existingIndices: [], reused: false });
  }

  if (req.method === 'GET' && url.pathname === '/api/python/session-status') {
    const paths = getSessionPaths(url.searchParams.get('sessionId'));
    if (!paths || !fs.existsSync(paths.input)) {
      return sendJson(res, 200, { exists: false, uploadedCount: 0, existingIndices: [] });
    }
    const existingIndices = getExistingIndices(paths.input);
    return sendJson(res, 200, {
      exists: true,
      uploadedCount: existingIndices.length,
      existingIndices,
    });
  }

  if (req.method === 'DELETE' && url.pathname === '/api/python/session') {
    const paths = getSessionPaths(url.searchParams.get('sessionId'));
    if (paths && fs.existsSync(paths.base)) {
      fs.rmSync(paths.base, { recursive: true, force: true });
    }
    return sendJson(res, 200, { deleted: true });
  }

  if (req.method === 'POST' && url.pathname === '/api/python/upload-batch') {
    try {
      const raw = await readRequestBody(req, 48 * 1024 * 1024);
      const payload = JSON.parse(raw);
      const paths = getSessionPaths(payload.sessionId);
      if (!paths || !fs.existsSync(paths.input)) {
        return sendJson(res, 404, { error: 'Invalid session' });
      }
      const files = Array.isArray(payload.files) ? payload.files : [];
      for (const item of files) {
        const idx = String(Number(item.index) || 0).padStart(6, '0');
        const extMatch = String(item.name || '').match(/\.(jpe?g|png|webp|bmp)$/i);
        const ext = extMatch ? extMatch[0].toLowerCase() : '.png';
        const base64 = String(item.dataUrl || '').replace(/^data:[^;]+;base64,/, '');
        fs.writeFileSync(path.join(paths.input, `${idx}${ext}`), Buffer.from(base64, 'base64'));
      }
      return sendJson(res, 200, { uploaded: files.length });
    } catch (err) {
      return sendJson(res, 400, { error: err.message || 'Upload failed' });
    }
  }

  if (req.method === 'GET' && url.pathname === '/api/python/progress') {
    const sid = url.searchParams.get('sessionId') || '';
    const entry = pythonProgressMap.get(sid);
    if (!entry) {
      return sendJson(res, 200, { found: false, done: 0, total: 0, status: '', finished: false });
    }
    const includeResult = url.searchParams.get('includeResult') === '1';
    return sendJson(res, 200, {
      found: true,
      done: entry.done,
      total: entry.total,
      status: entry.status,
      finished: entry.finished,
      error: entry.error || null,
      result: includeResult ? entry.result || null : null,
    });
  }

  if (req.method === 'POST' && url.pathname === '/api/python/cancel') {
    const sid = url.searchParams.get('sessionId') || '';
    const child = pythonChildMap.get(sid);
    if (child && !child.killed) {
      child.kill('SIGTERM');
    }
    pythonChildMap.delete(sid);
    const prog = pythonProgressMap.get(sid);
    if (prog && !prog.finished) {
      prog.finished = true;
      prog.error = 'Cancelled';
    }
    return sendJson(res, 200, { cancelled: true });
  }

  if (req.method === 'GET' && url.pathname === '/api/python/process') {
    const sessionId = url.searchParams.get('sessionId') || '';
    const paths = getSessionPaths(sessionId);
    if (!paths || !fs.existsSync(paths.input)) {
      return sendJson(res, 404, { error: 'Session not found' });
    }
    const pyInfo = await getPythonInfo();
    if (!pyInfo.bin) {
      return sendJson(res, 500, { error: 'Python environment not found on server' });
    }

    // Clear previous outputs for fresh run on same session
    fs.rmSync(paths.output, { recursive: true, force: true });
    fs.mkdirSync(paths.output, { recursive: true });

    const rawMode = url.searchParams.get('mode') || 'cpu';
    const mode = rawMode === 'integrated' ? 'integrated' : (rawMode === 'cuda' || rawMode === 'gpu' ? 'cuda' : 'cpu');
    const ops = url.searchParams.get('ops') || 'resize,grayscale,gaussian,sobel';
    const size = url.searchParams.get('size') || '1920x1080';
    const parallel = url.searchParams.get('parallel') === '0' ? '0' : '1';

    pythonProgressMap.set(sessionId, {
      done: 0,
      total: 0,
      status: `Initializing ${mode.toUpperCase()}...`,
      finished: false,
      error: null,
      result: null,
    });

    req.setTimeout(0);
    res.setTimeout(0);
    if (req.socket && typeof req.socket.setNoDelay === 'function') req.socket.setNoDelay(true);
    if (res.socket && typeof res.socket.setNoDelay === 'function') res.socket.setNoDelay(true);
    res.writeHead(200, {
      'Content-Type': 'text/event-stream; charset=utf-8',
      'Cache-Control': 'no-cache, no-transform',
      Connection: 'keep-alive',
      'X-Accel-Buffering': 'no',
    });
    if (typeof res.flushHeaders === 'function') res.flushHeaders();
    // Flush 4KB initial SSE comment padding so Cloudflare/reverse proxies stream immediately
    res.write(`: connected ${' '.repeat(4096)}\n\n`);

    const child = spawn(
      pyInfo.bin,
      [
        path.join(__dirname, 'processor.py'),
        '--input-dir', paths.input,
        '--output-dir', paths.output,
        '--mode', mode,
        '--ops', ops,
        '--size', size,
        '--parallel', parallel,
      ],
      { env: { ...process.env, PYTHONUNBUFFERED: '1' } }
    );
    pythonChildMap.set(sessionId, child);

    let doneOrErrorSent = false;
    const heartbeat = setInterval(() => {
      if (!res.writableEnded) {
        res.write(`: ping ${' '.repeat(256)}\n\n`);
      }
    }, 3000);

    const emitLine = (rawLine) => {
      const trimmed = rawLine.trim();
      if (!trimmed) return;
      try {
        const parsed = JSON.parse(trimmed);
        const prog = pythonProgressMap.get(sessionId);
        if (prog) {
          if (parsed.type === 'status') {
            prog.status = parsed.message || prog.status;
          } else if (parsed.type === 'progress') {
            prog.done = Number(parsed.done) || 0;
            prog.total = Number(parsed.total) || prog.total;
            prog.status = '';
          } else if (parsed.type === 'done') {
            prog.done = Number(parsed.count) || prog.total;
            prog.total = Number(parsed.count) || prog.total;
            prog.finished = true;
            prog.result = parsed;
          } else if (parsed.type === 'error') {
            prog.finished = true;
            prog.error = parsed.error || 'Python processing failed';
          }
        }
        if (parsed.type === 'done' || parsed.type === 'error') {
          doneOrErrorSent = true;
        }
        if (!res.writableEnded) {
          res.write(`data: ${JSON.stringify(parsed)}\n\n`);
        }
      } catch {
        // Ignore non-JSON diagnostic lines printed by native libraries (e.g. CUDA/OpenCV)
      }
    };

    let buffer = '';
    child.stdout.on('data', (chunk) => {
      buffer += chunk.toString('utf8');
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';
      for (const line of lines) {
        emitLine(line);
      }
    });

    let stderrText = '';
    child.stderr.on('data', (chunk) => {
      stderrText += chunk.toString('utf8');
    });

    child.on('error', (err) => {
      clearInterval(heartbeat);
      pythonChildMap.delete(sessionId);
      const errMsg = err.message || 'Failed to spawn Python processor';
      const prog = pythonProgressMap.get(sessionId);
      if (prog) {
        prog.finished = true;
        prog.error = errMsg;
      }
      if (!res.writableEnded) {
        doneOrErrorSent = true;
        res.write(`data: ${JSON.stringify({ type: 'error', error: errMsg })}\n\n`);
        res.end();
      }
    });

    child.on('close', (code) => {
      clearInterval(heartbeat);
      pythonChildMap.delete(sessionId);
      if (buffer.trim()) emitLine(buffer);
      if (!doneOrErrorSent) {
        const errMsg = stderrText.trim() || `Python processor exited unexpectedly (code ${code ?? 'unknown'})`;
        const prog = pythonProgressMap.get(sessionId);
        if (prog) {
          prog.finished = true;
          prog.error = errMsg;
        }
        if (!res.writableEnded) {
          res.write(`data: ${JSON.stringify({ type: 'error', error: errMsg })}\n\n`);
        }
      }
      if (!res.writableEnded) res.end();
    });

    res.on('close', () => {
      clearInterval(heartbeat);
    });
    return;
  }

  if (req.method === 'GET' && url.pathname === '/api/python/input-preview') {
    const paths = getSessionPaths(url.searchParams.get('sessionId'));
    const idxPrefix = String(Number(url.searchParams.get('index')) || 0).padStart(6, '0') + '.';
    if (!paths || !fs.existsSync(paths.input)) return sendJson(res, 404, { error: 'Invalid session' });
    const match = fs.readdirSync(paths.input).find((f) => f.startsWith(idxPrefix));
    if (!match) {
      res.writeHead(404);
      res.end('Not Found');
      return;
    }
    const imgPath = path.join(paths.input, match);
    const ext = path.extname(match).toLowerCase();
    fs.readFile(imgPath, (err, data) => {
      if (err) {
        res.writeHead(404);
        res.end('Not Found');
        return;
      }
      res.writeHead(200, { 'Content-Type': MIME_TYPES[ext] || 'image/jpeg', 'Content-Length': data.length });
      res.end(data);
    });
    return;
  }

  if (req.method === 'GET' && url.pathname === '/api/python/preview') {
    const paths = getSessionPaths(url.searchParams.get('sessionId'));
    const idx = String(Number(url.searchParams.get('index')) || 0).padStart(6, '0');
    if (!paths) return sendJson(res, 404, { error: 'Invalid session' });
    const imgPath = path.join(paths.output, `${idx}.png`);
    fs.readFile(imgPath, (err, data) => {
      if (err) {
        res.writeHead(404);
        res.end('Not Found');
        return;
      }
      res.writeHead(200, { 'Content-Type': 'image/png', 'Content-Length': data.length });
      res.end(data);
    });
    return;
  }

  if (req.method === 'GET' && url.pathname === '/api/python/download-zip') {
    const paths = getSessionPaths(url.searchParams.get('sessionId'));
    const folderName = String(url.searchParams.get('folderName') || 'processed').replace(/[^a-zA-Z0-9_-]/g, '_');
    if (!paths || !fs.existsSync(paths.output)) {
      return sendJson(res, 404, { error: 'Outputs not found' });
    }
    const outFiles = fs.readdirSync(paths.output).filter((f) => f.endsWith('.png')).sort();
    const entries = outFiles.map((f) => ({
      name: `${folderName}/${f}`,
      data: fs.readFileSync(path.join(paths.output, f)),
    }));
    const zipBuf = buildZipBuffer(entries);
    res.writeHead(200, {
      'Content-Type': 'application/zip',
      'Content-Disposition': `attachment; filename="Parasight_${folderName}.zip"`,
      'Content-Length': zipBuf.length,
    });
    res.end(zipBuf);
    return;
  }

  if (req.method === 'GET') {
    return serveStatic(url.pathname, res);
  }

  res.writeHead(405, { 'Content-Type': 'text/plain; charset=utf-8' });
  res.end('Method Not Allowed');
});

server.listen(PORT, () => {
  console.log(`Parasight running at http://localhost:${PORT}`);
  getPythonInfo().then((pyInfo) => {
    console.log(
      `Python backend: ${pyInfo.bin || 'not found'} | CUDA available: ${pyInfo.probe.cudaAvailable}`
    );
  });
});
