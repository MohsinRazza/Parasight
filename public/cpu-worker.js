// Sequential Single-Threaded CPU Image Processing Worker
// Mirrors the exact mathematical pipeline executed in parallel by WebGL2 shaders.

const GAUSS_KERNEL = [
  1, 4, 6, 4, 1,
  4, 16, 24, 16, 4,
  6, 24, 36, 24, 6,
  4, 16, 24, 16, 4,
  1, 4, 6, 4, 1,
].map((v) => v / 256);

function clampInt(val, min, max) {
  return val < min ? min : val > max ? max : val;
}

function bilinearResizeFloat(srcUint8, srcW, srcH, dstW, dstH) {
  const out = new Float32Array(dstW * dstH * 3);
  if (srcW === dstW && srcH === dstH) {
    for (let i = 0, j = 0; i < srcUint8.length; i += 4, j += 3) {
      out[j] = srcUint8[i] / 255;
      out[j + 1] = srcUint8[i + 1] / 255;
      out[j + 2] = srcUint8[i + 2] / 255;
    }
    return out;
  }

  const scaleX = srcW / dstW;
  const scaleY = srcH / dstH;

  for (let y = 0; y < dstH; y++) {
    const sy = (y + 0.5) * scaleY - 0.5;
    const y0 = clampInt(Math.floor(sy), 0, srcH - 1);
    const y1 = clampInt(y0 + 1, 0, srcH - 1);
    const wy = sy - Math.floor(sy);
    const wy0 = sy < 0 ? 0 : sy >= srcH - 1 ? 0 : wy;
    const invWy = 1 - wy0;

    for (let x = 0; x < dstW; x++) {
      const sx = (x + 0.5) * scaleX - 0.5;
      const x0 = clampInt(Math.floor(sx), 0, srcW - 1);
      const x1 = clampInt(x0 + 1, 0, srcW - 1);
      const wx = sx < 0 ? 0 : sx >= srcW - 1 ? 0 : sx - Math.floor(sx);
      const invWx = 1 - wx;

      const i00 = (y0 * srcW + x0) * 4;
      const i10 = (y0 * srcW + x1) * 4;
      const i01 = (y1 * srcW + x0) * 4;
      const i11 = (y1 * srcW + x1) * 4;

      const w00 = invWx * invWy;
      const w10 = wx * invWy;
      const w01 = invWx * wy0;
      const w11 = wx * wy0;

      const dstIdx = (y * dstW + x) * 3;
      out[dstIdx] = (srcUint8[i00] * w00 + srcUint8[i10] * w10 + srcUint8[i01] * w01 + srcUint8[i11] * w11) / 255;
      out[dstIdx + 1] = (srcUint8[i00 + 1] * w00 + srcUint8[i10 + 1] * w10 + srcUint8[i01 + 1] * w01 + srcUint8[i11 + 1] * w11) / 255;
      out[dstIdx + 2] = (srcUint8[i00 + 2] * w00 + srcUint8[i10 + 2] * w10 + srcUint8[i01 + 2] * w01 + srcUint8[i11 + 2] * w11) / 255;
    }
  }
  return out;
}

function grayscaleFloat(buf, totalPixels) {
  const out = new Float32Array(totalPixels * 3);
  for (let i = 0; i < totalPixels * 3; i += 3) {
    const lum = 0.299 * buf[i] + 0.587 * buf[i + 1] + 0.114 * buf[i + 2];
    out[i] = lum;
    out[i + 1] = lum;
    out[i + 2] = lum;
  }
  return out;
}

function gaussian5x5Float(buf, w, h) {
  const out = new Float32Array(w * h * 3);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let r = 0;
      let g = 0;
      let b = 0;
      let kIdx = 0;
      for (let ky = -2; ky <= 2; ky++) {
        const py = clampInt(y + ky, 0, h - 1);
        const rowOffset = py * w;
        for (let kx = -2; kx <= 2; kx++) {
          const px = clampInt(x + kx, 0, w - 1);
          const idx = (rowOffset + px) * 3;
          const weight = GAUSS_KERNEL[kIdx++];
          r += buf[idx] * weight;
          g += buf[idx + 1] * weight;
          b += buf[idx + 2] * weight;
        }
      }
      const dst = (y * w + x) * 3;
      out[dst] = r;
      out[dst + 1] = g;
      out[dst + 2] = b;
    }
  }
  return out;
}

function sobel3x3Float(buf, w, h) {
  // Precompute luminance once per pixel for accurate Sobel gradient
  const lum = new Float32Array(w * h);
  for (let i = 0, p = 0; p < lum.length; p++, i += 3) {
    lum[p] = 0.299 * buf[i] + 0.587 * buf[i + 1] + 0.114 * buf[i + 2];
  }

  const out = new Float32Array(w * h * 3);
  for (let y = 0; y < h; y++) {
    const ym1 = clampInt(y - 1, 0, h - 1) * w;
    const y0 = y * w;
    const yp1 = clampInt(y + 1, 0, h - 1) * w;

    for (let x = 0; x < w; x++) {
      const xm1 = clampInt(x - 1, 0, w - 1);
      const xp1 = clampInt(x + 1, 0, w - 1);

      const tl = lum[ym1 + xm1];
      const tc = lum[ym1 + x];
      const tr = lum[ym1 + xp1];
      const ml = lum[y0 + xm1];
      const mr = lum[y0 + xp1];
      const bl = lum[yp1 + xm1];
      const bc = lum[yp1 + x];
      const br = lum[yp1 + xp1];

      const gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
      const gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
      const mag = Math.min(1, Math.sqrt(gx * gx + gy * gy));

      const dst = (y0 + x) * 3;
      out[dst] = mag;
      out[dst + 1] = mag;
      out[dst + 2] = mag;
    }
  }
  return out;
}

self.onmessage = (event) => {
  const { rgba, srcW, srcH, dstW, dstH, operations, iterations } = event.data;
  const srcUint8 = new Uint8ClampedArray(rgba);

  const stageTotals = { resize: 0, grayscale: 0, gaussian: 0, sobel: 0 };
  let finalFloat = null;

  const tStart = performance.now();

  for (let iter = 0; iter < iterations; iter++) {
    const t0 = performance.now();
    let current = bilinearResizeFloat(srcUint8, srcW, srcH, dstW, dstH);
    const t1 = performance.now();
    if (operations.resize) stageTotals.resize += t1 - t0;

    if (operations.grayscale) {
      const tg0 = performance.now();
      current = grayscaleFloat(current, dstW * dstH);
      stageTotals.grayscale += performance.now() - tg0;
    }

    if (operations.gaussian) {
      const tb0 = performance.now();
      current = gaussian5x5Float(current, dstW, dstH);
      stageTotals.gaussian += performance.now() - tb0;
    }

    if (operations.sobel) {
      const ts0 = performance.now();
      current = sobel3x3Float(current, dstW, dstH);
      stageTotals.sobel += performance.now() - ts0;
    }

    finalFloat = current;

    if (iterations > 1) {
      self.postMessage({
        type: 'progress',
        completed: iter + 1,
        total: iterations,
      });
    }
  }

  const totalMs = performance.now() - tStart;

  const outRgba = new Uint8ClampedArray(dstW * dstH * 4);
  for (let p = 0, s = 0, d = 0; p < dstW * dstH; p++, s += 3, d += 4) {
    outRgba[d] = Math.round(clampInt(finalFloat[s] * 255, 0, 255));
    outRgba[d + 1] = Math.round(clampInt(finalFloat[s + 1] * 255, 0, 255));
    outRgba[d + 2] = Math.round(clampInt(finalFloat[s + 2] * 255, 0, 255));
    outRgba[d + 3] = 255;
  }

  self.postMessage(
    {
      type: 'done',
      rgba: outRgba.buffer,
      width: dstW,
      height: dstH,
      totalMs,
      perFrameMs: totalMs / iterations,
      stageTotals,
    },
    [outRgba.buffer]
  );
};
