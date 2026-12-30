const fs = require('fs');
const os = require('os');
const path = require('path');
const sharp = require('sharp');
const ort = require('onnxruntime-node');
const { distanceFromMask } = require('./mask-dist');
const { verifyFrameQuality } = require('./verify');

const MODEL_SIZE = 512;
const MAX_TOTAL_PASSES = 2;
const MODEL_CANDIDATES = [
  'lama_fp32.onnx',
  'big-lama.onnx',
  'lama.onnx',
  'lama_fp16.onnx',
  'lama_int8.onnx',
];

let sessionPromise = null;
let activeInfo = null;

function modelPath() {
  const configured = (process.env.LAMA_MODEL_PATH || '').trim();
  if (configured) {
    return path.isAbsolute(configured) ? configured : path.resolve(__dirname, '..', configured);
  }
  const root = path.resolve(__dirname, '..');
  for (const name of MODEL_CANDIDATES) {
    const candidate = path.join(root, name);
    if (fs.existsSync(candidate)) return candidate;
  }
  return path.join(root, 'lama_fp32.onnx');
}

function available() {
  return fs.existsSync(modelPath());
}

function providerInfo() {
  return activeInfo ? { ...activeInfo } : null;
}

function defaultThreads() {
  const cpus = os.cpus().length;
  const envThreads = Number(process.env.LAMA_THREADS);
  if (Number.isFinite(envThreads) && envThreads > 0) {
    return Math.max(1, Math.min(cpus, Math.round(envThreads)));
  }
  // Avoid oversubscribing hybrid P/E-core CPUs (8 threads beat 14 threads by ~2x in benchmarks).
  return Math.max(2, Math.min(8, cpus > 4 ? Math.floor(cpus / 2) : cpus));
}

function recommendedConcurrency() {
  const envConc = Number(process.env.LAMA_CONCURRENCY);
  if (Number.isFinite(envConc) && envConc > 0) {
    return Math.max(1, Math.round(envConc));
  }
  const cpus = os.cpus().length;
  const threads = activeInfo?.threads || defaultThreads();
  return Math.max(1, Math.min(4, Math.floor(cpus / Math.max(1, threads))));
}

function candidateProviders() {
  const bundled = new Set(
    (typeof ort.listSupportedBackends === 'function' ? ort.listSupportedBackends() : [])
      .map((b) => String(b?.name || '').toLowerCase()),
  );
  const requested = (process.env.LAMA_EXECUTION_PROVIDER || 'auto').trim().toLowerCase();
  const list = [];

  if (requested && requested !== 'auto') {
    if (requested === 'cpu') return ['cpu'];
    if (bundled.has(requested) || requested === 'cuda') list.push(requested);
    list.push('cpu');
    return [...new Set(list)];
  }

  // Prefer CUDA automatically when bundled. DirectML/WebGPU can hang indefinitely on
  // legacy D3D12 GPUs lacking Resource Binding Tier 2, so enable them via env opt-in.
  if (bundled.has('cuda')) list.push('cuda');
  if (process.env.LAMA_ENABLE_DML === 'true' && bundled.has('dml')) list.push('dml');
  if (process.env.LAMA_ENABLE_WEBGPU === 'true' && bundled.has('webgpu')) list.push('webgpu');
  list.push('cpu');
  return [...new Set(list)];
}

function buildSessionOptions(provider, threads) {
  const opts = {
    executionProviders: [provider],
    graphOptimizationLevel: 'all',
    executionMode: 'sequential',
  };
  if (provider === 'cpu') {
    opts.enableCpuMemArena = true;
    opts.enableMemPattern = true;
    opts.intraOpNumThreads = threads;
  } else if (provider === 'dml') {
    // ONNX Runtime DirectML requires sequential execution and disabled memory pattern.
    opts.enableMemPattern = false;
  }
  return opts;
}

function inferModelMeta(session, resolvedPath, provider, threads) {
  const imgMeta = session.inputMetadata?.find((m) => m.name === session.inputNames[0]);
  const shape = Array.isArray(imgMeta?.shape) ? imgMeta.shape : [];
  const rawSize = Number(shape[2]);
  const size = Number.isFinite(rawSize) && rawSize > 0 ? rawSize : MODEL_SIZE;
  const precision = imgMeta?.type || 'float32';
  return { modelPath: resolvedPath, precision, provider, size, threads };
}

async function getSession(onStatus) {
  if (!available()) {
    throw new Error(`LaMa model not found at ${modelPath()}. Place lama_fp32.onnx there or set LAMA_MODEL_PATH in .env.`);
  }
  if (!sessionPromise) {
    const resolvedPath = modelPath();
    const threads = defaultThreads();
    const providers = candidateProviders();
    onStatus?.(`Loading local LaMa AI model (${path.basename(resolvedPath)}, ~15s first run)...`);

    sessionPromise = (async () => {
      let lastErr = null;
      for (const provider of providers) {
        try {
          const opts = buildSessionOptions(provider, threads);
          const session = await ort.InferenceSession.create(resolvedPath, opts);
          const meta = inferModelMeta(session, resolvedPath, provider, threads);

          // Sanity-check GPU providers with one dry inference so broken drivers fall back to CPU.
          if (provider !== 'cpu') {
            const S = meta.size;
            const hw = S * S;
            const probe = await session.run({
              [session.inputNames[0]]: new ort.Tensor('float32', new Float32Array(3 * hw), [1, 3, S, S]),
              [session.inputNames[1]]: new ort.Tensor('float32', new Float32Array(hw), [1, 1, S, S]),
            });
            const data = probe[session.outputNames[0]]?.data;
            if (!data?.length || !Number.isFinite(data[0]) || !Number.isFinite(data[data.length >> 1])) {
              throw new Error(`Provider ${provider} returned non-finite output tensor`);
            }
          }

          activeInfo = meta;
          console.log(`[lama] Loaded ${path.basename(resolvedPath)} (precision=${meta.precision}, size=${meta.size}x${meta.size}, provider=${meta.provider}${meta.provider === 'cpu' ? `, threads=${threads}` : ''})`);
          return session;
        } catch (err) {
          lastErr = err;
          if (provider !== 'cpu') {
            console.warn(`[lama] Execution provider "${provider}" unavailable (${err.message}), falling back...`);
          }
        }
      }
      throw lastErr || new Error('Failed to initialize ONNX Runtime session for LaMa.');
    })().catch((e) => {
      sessionPromise = null;
      activeInfo = null;
      throw e;
    });
  }
  return sessionPromise;
}

function getMaskBounds(maskBin, w, h) {
  let x0 = w, y0 = h, x1 = -1, y1 = -1, count = 0;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      if (maskBin[row + x]) {
        count++;
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
    }
  }
  if (!count) return null;
  return { x0, y0, x1: x1 + 1, y1: y1 + 1, w: x1 - x0 + 1, h: y1 - y0 + 1, count };
}

function buildBaseMask(size, box, customMask) {
  const hw = size * size;
  const base = new Uint8Array(hw);
  if (customMask && customMask.length === hw) {
    let maxVal = 0;
    for (let p = 0; p < hw; p++) {
      if (customMask[p] > maxVal) maxVal = customMask[p];
    }
    // Support both {0, 1} binary masks (from buildAccurateWatermarkMask) and {0..255} soft masks.
    const thresh = maxVal > 1 ? 20 : 1;
    for (let p = 0; p < hw; p++) {
      if (customMask[p] >= thresh) base[p] = 1;
    }
    return { base, isCustom: true };
  }
  const x0 = Math.max(0, Math.floor(box.x));
  const y0 = Math.max(0, Math.floor(box.y));
  const x1 = Math.min(size, Math.ceil(box.x + box.w));
  const y1 = Math.min(size, Math.ceil(box.y + box.h));
  for (let y = y0; y < y1; y++) {
    const row = y * size;
    for (let x = x0; x < x1; x++) base[row + x] = 1;
  }
  return { base, isCustom: false };
}

function buildMasks(size, base, isCustom, expandOverride, featherOverride) {
  const bounds = getMaskBounds(base, size, size);
  if (!bounds) return null;

  const minDim = Math.min(bounds.w, bounds.h);
  const expandPx = expandOverride !== undefined
    ? Math.max(2, Math.round(expandOverride))
    : isCustom
      ? Math.max(5, Math.min(14, Math.round(Math.max(20, minDim) * 0.10)))
      : Math.max(6, Math.min(18, Math.round(Math.max(24, minDim) * 0.12)));
  const featherPx = featherOverride !== undefined
    ? Math.max(3, Math.round(featherOverride))
    : Math.max(4, Math.min(12, Math.round(expandPx * 0.75)));

  // LaMa inpaints through expandPx + featherPx so the feather band blends seamlessly against untouched background.
  const modelRadius = expandPx + featherPx;
  const hw = size * size;
  const dist = distanceFromMask(base, size, size);
  const modelMask = new Uint8Array(hw);
  const alpha = new Float32Array(hw);
  const alphaBytes = Buffer.allocUnsafe(hw);

  for (let p = 0; p < hw; p++) {
    const d = dist[p];
    if (d <= modelRadius) modelMask[p] = 1;
    let a;
    if (d <= expandPx) {
      a = 1;
    } else if (d < modelRadius) {
      const t = (d - expandPx) / featherPx;
      a = 0.5 * (1 + Math.cos(Math.PI * t));
    } else {
      a = 0;
    }
    alpha[p] = a;
    alphaBytes[p] = a <= 0 ? 0 : a >= 1 ? 255 : Math.round(a * 255);
  }

  return { base, dist, modelMask, alpha, alphaBytes, bounds, expandPx, featherPx, modelRadius };
}

function clampByte(v) {
  return v <= 0 ? 0 : v >= 255 ? 255 : Math.round(v);
}

// Smooth harmonic boundary lighting/color match anchored just outside the feather zone.
function matchBoundaryLighting(origRgb, predRgb, dist, size, coreRadius, outerRadius, maxCorrection = 12) {
  const bx0 = Math.max(1, getMaskDimMin(dist, size, outerRadius + 6, 'x'));
  const by0 = Math.max(1, getMaskDimMin(dist, size, outerRadius + 6, 'y'));
  const bx1 = Math.min(size - 1, getMaskDimMax(dist, size, outerRadius + 6, 'x'));
  const by1 = Math.min(size - 1, getMaskDimMax(dist, size, outerRadius + 6, 'y'));
  const bw = bx1 - bx0;
  const bh = by1 - by0;
  if (bw < 6 || bh < 6) return predRgb;

  const subLen = bw * bh;
  const fixed = new Uint8Array(subLen);
  const corr = new Float32Array(subLen * 3);
  const diffs = [[], [], []];

  for (let sy = 0; sy < bh; sy++) {
    const y = by0 + sy;
    for (let sx = 0; sx < bw; sx++) {
      const x = bx0 + sx;
      const p = y * size + x;
      const sp = sy * bw + sx;
      const d = dist[p];
      if (d > outerRadius - 2 && d <= outerRadius + 4) {
        fixed[sp] = 1;
        const i = p * 3;
        const si = sp * 3;
        for (let c = 0; c < 3; c++) {
          const dv = origRgb[i + c] - predRgb[i + c];
          // Ignore sharp local outlier edges so shadows/objects never bleed into the correction.
          const clamped = Math.max(-maxCorrection, Math.min(maxCorrection, dv));
          corr[si + c] = clamped;
          diffs[c].push(dv);
        }
      } else if (d > outerRadius + 4) {
        fixed[sp] = 1;
      }
    }
  }

  if (diffs[0].length < 24) return predRgb;

  // Compute robust median bias; skip if boundary is already tightly matched or highly erratic.
  const med = [0, 0, 0];
  let maxAbsMed = 0;
  for (let c = 0; c < 3; c++) {
    const arr = diffs[c].slice().sort((a, b) => a - b);
    const m = arr[arr.length >> 1];
    med[c] = m;
    if (Math.abs(m) > maxAbsMed) maxAbsMed = Math.abs(m);
    const iqr = arr[Math.floor(arr.length * 0.75)] - arr[Math.floor(arr.length * 0.25)];
    if (iqr > 28) return predRgb;
  }
  if (maxAbsMed < 0.75) return predRgb;

  const inside = [];
  for (let sy = 1; sy < bh - 1; sy++) {
    const y = by0 + sy;
    for (let sx = 1; sx < bw - 1; sx++) {
      const x = bx0 + sx;
      const p = y * size + x;
      const sp = sy * bw + sx;
      if (!fixed[sp] && dist[p] <= outerRadius) {
        inside.push(sp);
        const si = sp * 3;
        corr[si] = Math.max(-maxCorrection, Math.min(maxCorrection, med[0]));
        corr[si + 1] = Math.max(-maxCorrection, Math.min(maxCorrection, med[1]));
        corr[si + 2] = Math.max(-maxCorrection, Math.min(maxCorrection, med[2]));
      }
    }
  }

  const iters = Math.min(80, Math.max(32, Math.round(coreRadius * 2)));
  for (let it = 0; it < iters; it++) {
    for (const sp of inside) {
      const si = sp * 3;
      for (let c = 0; c < 3; c++) {
        corr[si + c] = 0.25 * (
          corr[si - 3 + c] + corr[si + 3 + c] + corr[si - bw * 3 + c] + corr[si + bw * 3 + c]
        );
      }
    }
  }

  const out = Buffer.from(predRgb);
  for (const sp of inside) {
    const sy = (sp / bw) | 0;
    const sx = sp - sy * bw;
    const i = ((by0 + sy) * size + (bx0 + sx)) * 3;
    const si = sp * 3;
    for (let c = 0; c < 3; c++) {
      out[i + c] = clampByte(predRgb[i + c] + corr[si + c]);
    }
  }
  return out;
}

function getMaskDimMin(dist, size, radius, axis) {
  let min = size;
  for (let y = 0; y < size; y++) {
    const row = y * size;
    for (let x = 0; x < size; x++) {
      if (dist[row + x] <= radius) {
        const v = axis === 'x' ? x : y;
        if (v < min) min = v;
      }
    }
  }
  return min;
}

function getMaskDimMax(dist, size, radius, axis) {
  let max = 0;
  for (let y = 0; y < size; y++) {
    const row = y * size;
    for (let x = 0; x < size; x++) {
      if (dist[row + x] <= radius) {
        const v = axis === 'x' ? x + 1 : y + 1;
        if (v > max) max = v;
      }
    }
  }
  return max;
}

function compositeMasked(origRgb, predRgb, alpha, size) {
  const hw = size * size;
  const out = Buffer.allocUnsafe(hw * 3);
  for (let p = 0; p < hw; p++) {
    const a = alpha[p];
    const i = p * 3;
    if (a <= 0) {
      out[i] = origRgb[i];
      out[i + 1] = origRgb[i + 1];
      out[i + 2] = origRgb[i + 2];
    } else if (a >= 1) {
      out[i] = predRgb[i];
      out[i + 1] = predRgb[i + 1];
      out[i + 2] = predRgb[i + 2];
    } else {
      const inv = 1 - a;
      out[i] = clampByte(origRgb[i] * inv + predRgb[i] * a);
      out[i + 1] = clampByte(origRgb[i + 1] * inv + predRgb[i + 1] * a);
      out[i + 2] = clampByte(origRgb[i + 2] * inv + predRgb[i + 2] * a);
    }
  }
  return out;
}

function verifyInpaintQuality(origRgb, outRgb, dist, size, expandPx, modelRadius, opts = {}) {
  return verifyFrameQuality(origRgb, outRgb, dist, size, size, { expandPx, modelRadius, skipGhostCheck: Boolean(opts.skipGhostCheck) });
}

async function runLamaPass(srcRgb, size, modelMaskBin, onStatus) {
  const session = await getSession(onStatus);
  const S = activeInfo?.size || MODEL_SIZE;
  const hw = S * S;

  // Preserve full detail when resizing crop to LaMa's native 512x512 input resolution.
  const rgb = size === S
    ? srcRgb
    : await sharp(srcRgb, { raw: { width: size, height: size, channels: 3 } })
      .resize(S, S, { fit: 'fill', kernel: 'lanczos3' })
      .removeAlpha()
      .raw()
      .toBuffer();

  // Build crisp binary {0, 1} mask tensor at model resolution (LaMa Fourier convs expect binary masks).
  const maskBytes = size === S
    ? modelMaskBin
    : await sharp(modelMaskBin, { raw: { width: size, height: size, channels: 1 } })
      .resize(S, S, { fit: 'fill', kernel: 'nearest' })
      .extractChannel(0)
      .raw()
      .toBuffer();

  const imgTensor = new Float32Array(3 * hw);
  const maskTensor = new Float32Array(hw);
  for (let i = 0; i < hw; i++) {
    const m = maskBytes[i] > 0 ? 1 : 0;
    maskTensor[i] = m;
    // Pre-mask unknown pixels to 0.0 to match LaMa's training distribution cleanly.
    const keep = m ? 0 : 1 / 255;
    imgTensor[i] = rgb[i * 3] * keep;
    imgTensor[hw + i] = rgb[i * 3 + 1] * keep;
    imgTensor[2 * hw + i] = rgb[i * 3 + 2] * keep;
  }

  const outMap = await session.run({
    [session.inputNames[0]]: new ort.Tensor('float32', imgTensor, [1, 3, S, S]),
    [session.inputNames[1]]: new ort.Tensor('float32', maskTensor, [1, 1, S, S]),
  });
  const outData = outMap[session.outputNames[0]].data;

  const outRgb512 = Buffer.allocUnsafe(hw * 3);
  for (let i = 0; i < hw; i++) {
    const r = outData[i];
    const g = outData[hw + i];
    const b = outData[2 * hw + i];
    if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) {
      throw new Error('LaMa ONNX returned non-finite pixel values.');
    }
    outRgb512[i * 3] = clampByte(r);
    outRgb512[i * 3 + 1] = clampByte(g);
    outRgb512[i * 3 + 2] = clampByte(b);
  }

  if (size === S) return outRgb512;
  return sharp(outRgb512, { raw: { width: S, height: S, channels: 3 } })
    .resize(size, size, { fit: 'fill', kernel: 'lanczos3' })
    .removeAlpha()
    .raw()
    .toBuffer();
}

/**
 * Inpaint a full-resolution RGB crop using maximum-quality LaMa ONNX with
 * adaptive mask dilation, cosine feathering, harmonic lighting match,
 * and automatic quality verification (up to 2 passes total).
 */
async function inpaintRaw(srcRgb, size, box, opts = {}) {
  const onStatus = typeof opts === 'function' ? opts : opts.onStatus;
  const maxPasses = Math.max(1, Math.min(MAX_TOTAL_PASSES, Number(opts.maxPasses ?? process.env.LAMA_MAX_PASSES ?? MAX_TOTAL_PASSES)));
  const verify = opts.verify !== false;
  const refineThreshold = Number(opts.refineThreshold ?? process.env.LAMA_REFINE_THRESHOLD ?? 10);

  const { base, isCustom } = buildBaseMask(size, box, opts.mask);
  const masks1 = buildMasks(size, base, isCustom, opts.expandPx, opts.featherPx);
  if (!masks1) {
    return {
      rgb: Buffer.from(srcRgb),
      alphaBytes: Buffer.alloc(size * size),
      passes: 0,
      refined: false,
      initialScore: 0,
      finalScore: 0,
      expandPx: 0,
      featherPx: 0,
      info: providerInfo(),
    };
  }

  const pred1 = await runLamaPass(srcRgb, size, masks1.modelMask, onStatus);
  const matched1 = matchBoundaryLighting(srcRgb, pred1, masks1.dist, size, masks1.expandPx, masks1.modelRadius);
  const comp1 = compositeMasked(srcRgb, matched1, masks1.alpha, size);
  const check1 = verify
    ? verifyInpaintQuality(srcRgb, comp1, masks1.dist, size, masks1.expandPx, masks1.modelRadius, { skipGhostCheck: opts.skipGhostCheck })
    : { score: 0, needsRefine: false };

  let best = {
    rgb: comp1,
    alphaBytes: masks1.alphaBytes,
    score: check1.score,
    expandPx: masks1.expandPx,
    featherPx: masks1.featherPx,
    refined: false,
    passes: 1,
    initialCheck: check1,
    finalCheck: check1,
  };

  if (verify && check1.needsRefine && check1.score >= refineThreshold && maxPasses >= 2) {
    onStatus?.('Refining LaMa output (pass 2/2)...');
    const expand2 = Math.min(24, masks1.expandPx + Math.max(4, Math.round(masks1.expandPx * 0.45)));
    const feather2 = Math.min(14, masks1.featherPx + 2);
    const masks2 = buildMasks(size, base, isCustom, expand2, feather2);
    if (masks2) {
      // Feed pass 1's composited result so pass 2 cleans remaining seam/ghost artifacts.
      const pred2 = await runLamaPass(comp1, size, masks2.modelMask, onStatus);
      const matched2 = matchBoundaryLighting(srcRgb, pred2, masks2.dist, size, masks2.expandPx, masks2.modelRadius);
      const comp2 = compositeMasked(srcRgb, matched2, masks2.alpha, size);
      const check2 = verifyInpaintQuality(srcRgb, comp2, masks2.dist, size, masks2.expandPx, masks2.modelRadius, { skipGhostCheck: opts.skipGhostCheck });
      best.passes = 2;
      if (check2.score < check1.score) {
        best = {
          rgb: comp2,
          alphaBytes: masks2.alphaBytes,
          score: check2.score,
          expandPx: masks2.expandPx,
          featherPx: masks2.featherPx,
          refined: true,
          passes: 2,
          initialCheck: check1,
          finalCheck: check2,
        };
      }
    }
  }

  return {
    rgb: best.rgb,
    alphaBytes: best.alphaBytes,
    passes: best.passes,
    refined: best.refined,
    initialScore: Number(best.initialCheck.score.toFixed(2)),
    finalScore: Number(best.finalCheck.score.toFixed(2)),
    expandPx: best.expandPx,
    featherPx: best.featherPx,
    info: providerInfo(),
  };
}

/**
 * Inpaint an encoded image buffer (PNG/JPEG) and return either a PNG buffer or
 * `{ buffer, alphaBytes, ... }` when `opts.returnMeta` is true.
 */
async function inpaint(srcBuf, box, size, onStatusOrOpts) {
  const opts = typeof onStatusOrOpts === 'function' ? { onStatus: onStatusOrOpts } : (onStatusOrOpts || {});
  const srcRgb = await sharp(srcBuf)
    .resize(size, size, { fit: 'fill', kernel: 'lanczos3' })
    .removeAlpha()
    .raw()
    .toBuffer();

  const res = await inpaintRaw(srcRgb, size, box, opts);
  const buffer = await sharp(res.rgb, { raw: { width: size, height: size, channels: 3 } }).png().toBuffer();
  if (opts.returnMeta) return { ...res, buffer };
  return buffer;
}

module.exports = {
  available,
  modelPath,
  providerInfo,
  recommendedConcurrency,
  warmup: getSession,
  inpaint,
  inpaintRaw,
  distanceFromMask,
  buildMasks,
  verifyInpaintQuality,
};
