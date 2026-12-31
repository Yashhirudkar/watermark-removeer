const fs = require('fs/promises');
const path = require('path');
const { createHash } = require('crypto');
const sharp = require('sharp');
const video = require('./video');
const ai = require('./ai');
const runware = require('./runware');
const lama = require('./lama');
const unblend = require('./unblend');
const { detectWatermark } = require('./detect');
const { buildAccurateWatermarkMask } = require('./verify');
const touchUp = require('./touchup');
const tracker = require('./tracker');
const postProcess = require('./postprocess');
const temporalStabilizer = require('./temporal_stabilizer');

// Square crop around the watermark, giving the model surrounding context.
function region(b, W, H, contextScale = 1.6) {
  const max = Math.min(W, H) & ~1;
  const size = Math.min(max, Math.max(256, Math.round(Math.max(b.w, b.h) * contextScale))) & ~1;
  if (b.w > size - 8 || b.h > size - 8) throw new Error('The selected area is too large for AI crop. Select only the watermark or use local FFmpeg delogo.');
  const at = (c, limit) => Math.max(0, Math.min(limit - size, Math.round(c - size / 2))) & ~1;
  return { size, x: at(b.x + b.w / 2, W), y: at(b.y + b.h / 2, H) };
}

// Mean pixel change around the watermark (the watermark itself is ignored).
function change(a, b, box, size) {
  let sum = 0, n = 0;
  for (let y = 0; y < size; y += 2) for (let x = 0; x < size; x += 2) {
    if (x >= box.x - 8 && x < box.x + box.w + 8 && y >= box.y - 8 && y < box.y + box.h + 8) continue;
    const i = (y * size + x) * 3;
    for (let c = 0; c < 3; c++, n++) sum += Math.abs(a[i + c] - b[i + c]);
  }
  return n ? sum / n : Infinity;
}

const makeCancelled = () => Object.assign(new Error('Job cancelled.'), { cancelled: true });
const checkCancel = (job) => { if (job.cancelled) throw makeCancelled(); };

async function makeMask(local, size) {
  const rect = `<svg width="${size}" height="${size}"><rect width="100%" height="100%" fill="black"/><rect x="${local.x - 6}" y="${local.y - 6}" width="${local.w + 12}" height="${local.h + 12}" fill="white"/></svg>`;
  return sharp(Buffer.from(rect)).blur(2).extractChannel(0).raw().toBuffer();
}

async function runDelogo(job, note) {
  const { input, dir, meta, box } = job;
  checkCancel(job);
  Object.assign(job, {
    method: 'delogo',
    model: 'ffmpeg-delogo',
    note: note || null,
    stage: 'Removing watermark locally (FFmpeg delogo)',
    progress: 5,
  });
  await video.delogo(input, meta, box, path.join(dir, 'output.mp4'), (p) => {
    job.progress = 5 + Math.round(p * 94);
  });
}

const boxKey = (b) => `${Math.floor(b.x)},${Math.floor(b.y)},${Math.ceil(b.w)},${Math.ceil(b.h)}`;

async function ensureDetection(job) {
  if (job.box && Number.isFinite(job.box.w) && Number.isFinite(job.box.h) && job.box.w >= 4 && job.box.h >= 4) {
    return job.box;
  }
  if (job.detection && Number.isFinite(job.detection.w) && job.detection.w >= 4) {
    job.box = { x: job.detection.x, y: job.detection.y, w: job.detection.w, h: job.detection.h };
    return job.box;
  }
  if (!ai.configured()) {
    throw new Error('Select the watermark area first (or configure GEMINI_API_KEYS for auto-detection).');
  }
  job.stage = 'Stage 1/5: Detecting watermark (4 corners + Gemini)...';
  job.progress = 1;
  const detection = await detectWatermark(job);
  if (!detection) throw new Error('No watermark found. Drag a box around it instead.');
  job.detection = detection;
  job.box = { x: detection.x, y: detection.y, w: detection.w, h: detection.h };
  return job.box;
}

async function getOrBuildLamaMask(job, framesDir, files, r, local) {
  const key = `${boxKey(job.box)}@${r.x},${r.y},${r.size}`;
  if (job.maskCache?.key === key && job.maskCache.mask?.length === r.size * r.size) {
    return job.maskCache;
  }

  const maxSamples = Math.min(files.length, 9);
  const sampleFrames = [];
  for (let i = 0; i < maxSamples; i++) {
    const idx = maxSamples === 1 ? 0 : Math.round((i * (files.length - 1)) / (maxSamples - 1));
    sampleFrames.push(await sharp(path.join(framesDir, files[idx])).removeAlpha().raw().toBuffer());
  }
  const built = buildAccurateWatermarkMask(sampleFrames, r.size, r.size, local);
  job.maskCache = { key, mask: built.mask, source: built.source, count: built.count };
  console.log(`[pipeline] Cached watermark mask (${built.source}, ${built.count} px)`);
  return job.maskCache;
}

async function runFrameInpaint(job, engine, opts = {}) {
  const { input, dir, meta, box } = job;
  const frames = path.join(dir, 'frames'), patches = path.join(dir, 'patches');
  try {
    const context = engine === 'lama' ? 2.2 : engine === 'runware' ? 2.0 : 1.6;
    const r = region(box, meta.width, meta.height, context);
    const local = { x: box.x - r.x, y: box.y - r.y, w: box.w, h: box.h };
    for (const d of [frames, patches]) {
      await fs.rm(d, { recursive: true, force: true });
      await fs.mkdir(d);
    }
    Object.assign(job, {
      method: engine,
      model: engine === 'lama' ? 'lama-fp32-onnx' : null,
      note: opts.note || null,
      stage: 'Extracting frames',
      progress: 2,
      calls: 0,
      cost: 0,
    });
    await video.extract(input, meta, r, frames);
    const files = (await fs.readdir(frames)).sort();
    const mask = await makeMask(local, r.size);
    const limit = Number(process.env.MAX_AI_CALLS || 300);
    const threshold = engine === 'lama'
      ? Number(process.env.LAMA_SCENE_THRESHOLD ?? 2)
      : Number(process.env.SCENE_THRESHOLD || 6);
    const skipModels = new Set();
    let lamaPrecision = 'fp32';
    let lamaProvider = 'cpu';
    let lamaMaskCache = null;
    if (engine === 'lama') {
      lamaMaskCache = await getOrBuildLamaMask(job, frames, files, r, local);
      await lama.warmup((msg) => { job.stage = msg; });
      const info = lama.providerInfo();
      if (info) {
        lamaPrecision = info.precision;
        lamaProvider = info.provider;
        job.model = `lama-${info.precision}-onnx`;
      }
    }
    let key, patch, cleaned, lastModel = job.model;
    let totalMs = 0, timedEdits = 0, refinedFrames = 0, verifiedClean = 0;

    // Part 2: Static watermark tracking probe on first 20 frames.
    const probeCount = Math.min(files.length, 20);
    const probeFrames = [];
    for (let i = 0; i < probeCount; i++) {
      probeFrames.push(await sharp(path.join(frames, files[i])).removeAlpha().raw().toBuffer());
    }
    const trackInfo = tracker.analyzeStaticMode(probeFrames, r.size, r.size, local, { probeFrames: 20, maxStaticShiftPx: 3 });
    console.log(`[tracker] STATIC MODE: ${trackInfo.isStatic ? 'ENABLED' : 'DISABLED'} (maxShift=${trackInfo.maxShiftPx}px, conf=${trackInfo.meanConfidence}, tracked=${trackInfo.trackedFrames})`);
    if (trackInfo.lowConfidenceIndices.length >= 8 && ai.configured()) {
      console.warn('[tracker] Low tracking confidence across probe frames — keeping Gemini box fallback.');
    }

    const stats = job.perfStats || (job.perfStats = {
      frames: files.length,
      artifactFrames: 0,
      rawRegions: 0,
      mergedRegions: 0,
      staticTracking: trackInfo.isStatic,
      trackedFrames: trackInfo.trackedFrames,
      skippedFrames: 0,
      cacheHits: 0,
      flowReusedFrames: 0,
      lamaCalls: 0,
      totalInferMs: 0,
      totalStartMs: Date.now(),
    });
    stats.frames = files.length;
    stats.staticTracking = trackInfo.isStatic;
    stats.trackedFrames = trackInfo.trackedFrames;

    const patchCache = new Map();
    let prevKeyframe = null;
    let totalInferMs = 0;
    let localPostKept = 0;
    let localPostReverted = 0;

    for (const [i, file] of files.entries()) {
      checkCancel(job);
      const src = path.join(frames, file);
      const raw = await sharp(src).removeAlpha().raw().toBuffer();
      const maskBytes = engine === 'lama' && lamaMaskCache?.mask ? lamaMaskCache.mask : mask;
      let reuseFlow = false;

      if (engine === 'lama' && key && prevKeyframe && patch) {
        const diff = change(raw, key, local, r.size);
        if (diff <= threshold) {
          stats.skippedFrames++;
          reuseFlow = true;
        } else {
          const flow = tracker.estimateLocalFlow(key, raw, r.size, r.size, local, 6);
          const checkBox = { x0: local.x, y0: local.y, x1: local.x + local.w, y1: local.y + local.h };
          const ringOk = tracker.canReuseKeyframePatch(key, raw, r.size, r.size, checkBox, flow.dx, flow.dy, {
            maxMeanDiff: 7.5,
            maxP90Diff: 18,
          });
          if (flow.confidence >= 0.72 && ringOk.ok) {
            const warped = tracker.warpPatchByFlow(prevKeyframe.rgb, raw, prevKeyframe.alphaBytes, r.size, r.size, flow.dx, flow.dy);
            patch = await sharp(warped.rgb, { raw: { width: r.size, height: r.size, channels: 3 } })
              .joinChannel(prevKeyframe.alphaBytes, { raw: { width: r.size, height: r.size, channels: 1 } })
              .png()
              .toBuffer();
            stats.flowReusedFrames++;
            reuseFlow = true;
          }
        }
      }

      // Unchanged background reuses the last patch, which prevents flicker and lowers cost.
      if (!reuseFlow && (!key || change(raw, key, local, r.size) > threshold)) {
        if (engine !== 'lama' && job.calls >= limit) {
          throw new Error(`Reached MAX_AI_CALLS (${limit}). Use a shorter clip or raise the limit.`);
        }
        job.calls++;
        stats.artifactFrames++;
        stats.rawRegions++;
        stats.mergedRegions++;
        const t0 = Date.now();
        let rgb, alphaMask = mask;
        const info = { raw: { width: r.size, height: r.size, channels: 3 } };
        if (engine === 'lama') {
          const cKey = buildRegionCacheKey(raw, maskBytes, r.size, { x0: local.x, y0: local.y, x1: local.x + local.w, y1: local.y + local.h });
          const cached = patchCache.get(cKey);
          if (cached) {
            rgb = cached.rgb;
            alphaMask = cached.alphaBytes;
            stats.cacheHits++;
          } else {
            const out = await lama.inpaintRaw(raw, r.size, local, {
              mask: lamaMaskCache?.mask,
              onStatus: (msg) => { job.stage = msg; },
              verify: true,
              maxPasses: 2,
            });
            stats.lamaCalls += out.passes;
            const inferMs = Date.now() - t0;
            totalInferMs += inferMs;
            stats.totalInferMs += inferMs;
            // 3-zone seam-ring-only post-processing (Zone 1 LaMa core untouched, Zone 2 2-4px ring blended, Zone 3 untouched).
            const pp = postProcess.localPostProcess(raw, out.rgb, lamaMaskCache?.mask || maskBytes, r.size, r.size, {
              frameIndex: i,
            });
            rgb = pp.rgb;
            if (pp.reverted) localPostReverted++;
            else localPostKept++;
            alphaMask = out.alphaBytes;
            if (out.refined) refinedFrames++;
            if (out.finalScore < 8 || out.refined || out.passes === 1) verifiedClean++;
            patchCache.set(cKey, { rgb, alphaBytes: alphaMask });
          }
          prevKeyframe = { rgb, alphaBytes: alphaMask };
          lastModel = `lama-${lamaPrecision}-onnx`;
          job.model = lastModel;
          cleaned = null;
        } else if (engine === 'runware') {
          const out = await runware.inpaint(await fs.readFile(src), local, r.size, skipModels);
          rgb = await sharp(out.buffer).resize(r.size, r.size, { fit: 'fill', kernel: 'lanczos3' }).removeAlpha().raw().toBuffer();
          lastModel = out.model;
          job.model = out.model;
          job.cost = Number(((job.cost || 0) + (out.cost || 0)).toFixed(6));
          cleaned = null;
        } else {
          const out = await ai.inpaint(await fs.readFile(src), local, r.size, cleaned, skipModels);
          rgb = await sharp(out.buffer).resize(r.size, r.size, { fit: 'fill', kernel: 'lanczos3' }).removeAlpha().raw().toBuffer();
          lastModel = out.model;
          job.model = out.model;
          cleaned = await sharp(rgb, info).png().toBuffer();
        }
        totalMs += Date.now() - t0;
        timedEdits++;
        patch = await sharp(rgb, info).joinChannel(alphaMask, { raw: { width: r.size, height: r.size, channels: 1 } }).png().toBuffer();
        key = raw;
      } else if (!reuseFlow) {
        stats.skippedFrames++;
      }
      await fs.writeFile(path.join(patches, file), patch);
      const avgSec = timedEdits ? totalMs / timedEdits / 1000 : 0;
      const eta = engine === 'lama' && avgSec > 0 ? ` · ~${Math.ceil(((files.length - i - 1) * avgSec) / 60)}m max left` : '';
      const spend = engine === 'runware' && job.cost > 0 ? `, $${job.cost.toFixed(3)}` : '';
      const label = engine === 'lama'
        ? `Local LaMa AI (${lamaPrecision.toUpperCase()}/${lamaProvider}${refinedFrames ? `, ${refinedFrames} refined` : ''})`
        : lastModel;
      Object.assign(job, {
        stage: `Cleaning frame ${i + 1} of ${files.length} (${job.calls} edits, ${label}${spend}${eta})`,
        progress: 5 + Math.round(((i + 1) / files.length) * 85),
      });
    }

    if (engine === 'lama') {
      // Part 5 (Temporal Stabilizer): eliminate frame-to-frame shimmer/flicker after Local Post Processing.
      if (process.env.TEMPORAL_STABILIZER !== 'false' && lamaMaskCache?.mask && files.length >= 2) {
        job.stage = 'Stabilizing temporal consistency...';
        const tsStats = await temporalStabilizer.stabilizeSequence({
          indices: files.map((_, i) => i),
          loadOrigRgb: async (i) => sharp(path.join(frames, files[i])).removeAlpha().raw().toBuffer(),
          loadRepairedRgb: async (i) => {
            const orig = await sharp(path.join(frames, files[i])).removeAlpha().raw().toBuffer();
            const rgba = await sharp(path.join(patches, files[i])).ensureAlpha().raw().toBuffer();
            const out = Buffer.from(orig);
            const hw = r.size * r.size;
            for (let p = 0; p < hw; p++) {
              const a = rgba[p * 4 + 3] / 255;
              if (a <= 0) continue;
              const inv = 1 - a;
              const j = p * 3;
              const k = p * 4;
              out[j] = Math.round(orig[j] * inv + rgba[k] * a);
              out[j + 1] = Math.round(orig[j + 1] * inv + rgba[k + 1] * a);
              out[j + 2] = Math.round(orig[j + 2] * inv + rgba[k + 2] * a);
            }
            return out;
          },
          saveStabilizedRgb: async (i, rgbBuf) => {
            const prevRgba = await sharp(path.join(patches, files[i])).ensureAlpha().raw().toBuffer();
            const hw = r.size * r.size;
            const outAlpha = Buffer.allocUnsafe(hw);
            for (let p = 0; p < hw; p++) outAlpha[p] = prevRgba[p * 4 + 3];
            await sharp(rgbBuf, { raw: { width: r.size, height: r.size, channels: 3 } })
              .joinChannel(outAlpha, { raw: { width: r.size, height: r.size, channels: 1 } })
              .png()
              .toFile(path.join(patches, files[i]));
          },
          mask: lamaMaskCache.mask,
          w: r.size,
          h: r.size,
        });
        job.temporalStats = tsStats;
      }

      if (touchUp.enabled() && lamaMaskCache?.mask) {
        job.stage = 'Gemini Final Touch-Up...';
        const touchSummary = await touchUp.runTouchUpSequence({
          job,
          files,
          loadOrigRgb: async (idx) => sharp(path.join(frames, files[idx])).removeAlpha().raw().toBuffer(),
          loadLamaRgb: async (idx) => {
            const orig = await sharp(path.join(frames, files[idx])).removeAlpha().raw().toBuffer();
            const rgba = await sharp(path.join(patches, files[idx])).ensureAlpha().raw().toBuffer();
            const out = Buffer.from(orig);
            const hw = r.size * r.size;
            for (let p = 0; p < hw; p++) {
              const a = rgba[p * 4 + 3] / 255;
              if (a <= 0) continue;
              const inv = 1 - a;
              const i = p * 3;
              const j = p * 4;
              out[i] = Math.round(orig[i] * inv + rgba[j] * a);
              out[i + 1] = Math.round(orig[i + 1] * inv + rgba[j + 1] * a);
              out[i + 2] = Math.round(orig[i + 2] * inv + rgba[j + 2] * a);
            }
            return out;
          },
          saveCleanedRgb: async (idx, rgbBuf) => {
            const orig = await sharp(path.join(frames, files[idx])).removeAlpha().raw().toBuffer();
            const prevRgba = await sharp(path.join(patches, files[idx])).ensureAlpha().raw().toBuffer();
            const hw = r.size * r.size;
            const outAlpha = Buffer.allocUnsafe(hw);
            for (let p = 0; p < hw; p++) {
              const i = p * 3;
              const changed = orig[i] !== rgbBuf[i] || orig[i + 1] !== rgbBuf[i + 1] || orig[i + 2] !== rgbBuf[i + 2];
              outAlpha[p] = changed ? Math.max(prevRgba[p * 4 + 3], 255) : prevRgba[p * 4 + 3];
            }
            await sharp(rgbBuf, { raw: { width: r.size, height: r.size, channels: 3 } })
              .joinChannel(outAlpha, { raw: { width: r.size, height: r.size, channels: 1 } })
              .png()
              .toFile(path.join(patches, files[idx]));
          },
          binaryMask: lamaMaskCache.mask,
          frameW: r.size,
          frameH: r.size,
          skipModels,
        });
        job.touchUp = touchSummary;
        if (touchSummary.attempted > 0) {
          const tuNote = `Gemini Touch-Up: ${touchSummary.accepted} accepted, ${touchSummary.rejected} kept LaMa`;
          job.note = job.note ? `${job.note} · ${tuNote}` : tuNote;
        }
      }

      job.verification = {
        totalFrames: files.length,
        uniqueEdits: job.calls,
        verifiedClean,
        refinedFrames,
        maskSource: lamaMaskCache?.source || 'box',
        touchUp: job.touchUp || null,
      };
      const detail = `Verified ${files.length}/${files.length} frames (${job.calls} LaMa edits, ${lamaMaskCache?.source || 'box'} mask${refinedFrames ? `, ${refinedFrames} refined in pass 2` : ''})`;
      job.note = job.note ? `${job.note} · ${detail}` : detail;
    }

    checkCancel(job);
    job.stage = 'Building video';
    await video.merge(input, meta, r, patches, path.join(dir, 'output.mp4'), (p) => { job.progress = 90 + Math.round(p * 9); });
  } finally {
    await Promise.all([frames, patches].map((d) => fs.rm(d, { recursive: true, force: true })));
  }
}

const MIN_REGION_SIZE = 8;

// Extract connected-component bounding boxes from a binary mask, drop tiny (<8x8) regions,
// and iteratively merge overlapping or nearby boxes into the fewest regions possible.
function extractMergedRegions(mask, w, h, { minSize = MIN_REGION_SIZE, mergeGap = 12 } = {}) {
  const hw = w * h;
  const seen = new Uint8Array(hw);
  const boxes = [];
  let skippedTiny = 0;
  const stack = [];

  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const start = row + x;
      if (!mask[start] || seen[start]) continue;
      seen[start] = 1;
      stack.push(start);
      let x0 = x, x1 = x, y0 = y, y1 = y, count = 0;
      while (stack.length) {
        const p = stack.pop();
        const py = (p / w) | 0;
        const px = p - py * w;
        count++;
        if (px < x0) x0 = px;
        if (px > x1) x1 = px;
        if (py < y0) y0 = py;
        if (py > y1) y1 = py;
        if (px > 0 && mask[p - 1] && !seen[p - 1]) { seen[p - 1] = 1; stack.push(p - 1); }
        if (px < w - 1 && mask[p + 1] && !seen[p + 1]) { seen[p + 1] = 1; stack.push(p + 1); }
        if (py > 0 && mask[p - w] && !seen[p - w]) { seen[p - w] = 1; stack.push(p - w); }
        if (py < h - 1 && mask[p + w] && !seen[p + w]) { seen[p + w] = 1; stack.push(p + w); }
      }
      const bw = x1 - x0 + 1;
      const bh = y1 - y0 + 1;
      if (bw < minSize || bh < minSize) {
        skippedTiny++;
        continue;
      }
      boxes.push({ x0, y0, x1: x1 + 1, y1: y1 + 1, count });
    }
  }

  // Merge overlapping or adjacent boxes repeatedly until convergence.
  let merged = true;
  while (merged && boxes.length > 1) {
    merged = false;
    for (let i = 0; i < boxes.length && !merged; i++) {
      for (let j = i + 1; j < boxes.length; j++) {
        const a = boxes[i], b = boxes[j];
        const overlaps =
          a.x0 - mergeGap <= b.x1 && b.x0 - mergeGap <= a.x1 &&
          a.y0 - mergeGap <= b.y1 && b.y0 - mergeGap <= a.y1;
        if (overlaps) {
          a.x0 = Math.min(a.x0, b.x0);
          a.y0 = Math.min(a.y0, b.y0);
          a.x1 = Math.max(a.x1, b.x1);
          a.y1 = Math.max(a.y1, b.y1);
          a.count += b.count;
          boxes.splice(j, 1);
          merged = true;
          break;
        }
      }
    }
  }

  return { boxes, skippedTiny };
}

function boxesOverlapOrClose(a, b, gap = 16) {
  return (
    a.x0 - gap <= b.x1 && b.x0 - gap <= a.x1 &&
    a.y0 - gap <= b.y1 && b.y0 - gap <= a.y1
  );
}

// Compute mean and p90 RGB difference between two crops on the surrounding context outside `box`.
function contextRingStats(rgbA, rgbB, w, h, box, ring = 14) {
  const x0 = Math.max(0, box.x0 - ring);
  const y0 = Math.max(0, box.y0 - ring);
  const x1 = Math.min(w, box.x1 + ring);
  const y1 = Math.min(h, box.y1 + ring);
  const diffs = [];
  let sum = 0;
  for (let y = y0; y < y1; y += 2) {
    for (let x = x0; x < x1; x += 2) {
      if (x >= box.x0 && x < box.x1 && y >= box.y0 && y < box.y1) continue;
      const i = (y * w + x) * 3;
      const d = (Math.abs(rgbA[i] - rgbB[i]) + Math.abs(rgbA[i + 1] - rgbB[i + 1]) + Math.abs(rgbA[i + 2] - rgbB[i + 2])) / 3;
      sum += d;
      diffs.push(d);
    }
  }
  if (!diffs.length) return { mean: 0, p90: 0 };
  diffs.sort((a, b) => a - b);
  return {
    mean: sum / diffs.length,
    p90: diffs[Math.floor(diffs.length * 0.9)],
  };
}

// Build a deterministic content hash for a region (quantized lightly outside mask to catch identical regions).
function buildRegionCacheKey(ctxRgb, ctxMask, size, bbox) {
  const h = createHash('sha256');
  h.update(`${size}:${bbox.x0},${bbox.y0},${bbox.x1},${bbox.y1}:`);
  const x0 = Math.max(0, bbox.x0 - 10);
  const y0 = Math.max(0, bbox.y0 - 10);
  const x1 = Math.min(size, bbox.x1 + 10);
  const y1 = Math.min(size, bbox.y1 + 10);
  for (let y = y0; y < y1; y += 2) {
    for (let x = x0; x < x1; x += 2) {
      const p = y * size + x;
      h.update(ctxMask[p] ? '1' : `${ctxRgb[p * 3] >> 2},${ctxRgb[p * 3 + 1] >> 2},${ctxRgb[p * 3 + 2] >> 2}|`);
    }
  }
  return h.digest('hex').slice(0, 24);
}

// Filter a binary mask to only keep pixels belonging to the retained (>=8x8) merged boxes.
function filterMaskByBoxes(mask, w, h, boxes) {
  const out = new Uint8Array(w * h);
  for (const b of boxes) {
    for (let y = b.y0; y < b.y1; y++) {
      const row = y * w;
      for (let x = b.x0; x < b.x1; x++) {
        if (mask[row + x]) out[row + x] = 255;
      }
    }
  }
  return out;
}

async function polishUnblendArtifacts(job, { artifactIndices, artifactMasks, files, r, patches, input, dir, meta, frames }) {
  const ctxDir = path.join(dir, 'lama_ctx');
  const tStart = Date.now();
  try {
    const ctxRegion = region(job.box, meta.width, meta.height, 2.2);
    const localBox = { x: job.box.x - ctxRegion.x, y: job.box.y - ctxRegion.y, w: job.box.w, h: job.box.h };
    const ox = r.x - ctxRegion.x;
    const oy = r.y - ctxRegion.y;
    const maxGroupFrames = Math.max(1, Number(process.env.LAMA_MERGE_MAX_FRAMES || 16));
    const mergeDiffThresh = Number(process.env.LAMA_MERGE_DIFF_THRESHOLD ?? 4.5);
    const mergeP90Thresh = Number(process.env.LAMA_MERGE_P90_THRESHOLD ?? 14);
    const refineThreshold = Number(process.env.LAMA_REFINE_THRESHOLD ?? 10);
    const flowReuseMean = Number(process.env.LAMA_FLOW_MAX_MEAN ?? 8.5);
    const flowReuseP90 = Number(process.env.LAMA_FLOW_MAX_P90 ?? 22);

    // Part 2: Static watermark tracking check on first 20 frames.
    const probeCount = Math.min(files.length, 20);
    const probeBufs = [];
    if (frames) {
      for (let i = 0; i < probeCount; i++) {
        probeBufs.push(await sharp(path.join(frames, files[i])).removeAlpha().raw().toBuffer());
      }
    }
    const trackInfo = probeBufs.length >= 2
      ? tracker.analyzeStaticMode(probeBufs, r.w, r.h, {
        x: Math.max(0, job.box.x - r.x),
        y: Math.max(0, job.box.y - r.y),
        w: Math.min(r.w, job.box.w),
        h: Math.min(r.h, job.box.h),
      }, { probeFrames: 20, maxStaticShiftPx: 3 })
      : { isStatic: true, maxShiftPx: 0, meanConfidence: 1, trackedFrames: probeBufs.length, lowConfidenceIndices: [] };
    console.log(`[tracker] STATIC MODE: ${trackInfo.isStatic ? 'ENABLED' : 'DISABLED'} (maxShift=${trackInfo.maxShiftPx}px, conf=${trackInfo.meanConfidence}, tracked=${trackInfo.trackedFrames})`);

    // Step 1: Spatially merge overlapping/nearby artifacts within each frame and skip tiny (<8x8) regions.
    // If multiple regions fit inside a single 512x512 crop, merge them so LaMa runs only one inference.
    const candidates = [];
    let skippedTiny = 0;
    let rawRegions = 0;
    for (let k = 0; k < artifactIndices.length; k++) {
      const frameIdx = artifactIndices[k];
      const file = files[frameIdx];
      const { boxes, skippedTiny: tiny } = extractMergedRegions(artifactMasks[k], r.w, r.h, { minSize: MIN_REGION_SIZE, mergeGap: 24 });
      skippedTiny += tiny;
      rawRegions += boxes.length + tiny;
      if (!boxes.length) continue;
      const unionBox = boxes.reduce((acc, b) => ({
        x0: Math.min(acc.x0, b.x0),
        y0: Math.min(acc.y0, b.y0),
        x1: Math.max(acc.x1, b.x1),
        y1: Math.max(acc.y1, b.y1),
      }));
      const cleanMask = filterMaskByBoxes(artifactMasks[k], r.w, r.h, boxes);
      const patchBuf = await sharp(path.join(patches, file)).removeAlpha().raw().toBuffer();
      candidates.push({ frameIdx, file, boxes, unionBox, mask: cleanMask, patchBuf });
    }

    const stats = job.perfStats || (job.perfStats = {
      frames: files.length,
      artifactFrames: artifactIndices.length,
      rawRegions,
      mergedRegions: 0,
      staticTracking: trackInfo.isStatic,
      trackedFrames: trackInfo.trackedFrames,
      skippedFrames: files.length - artifactIndices.length,
      cacheHits: 0,
      flowReusedFrames: 0,
      lamaCalls: 0,
      totalInferMs: 0,
      totalStartMs: Date.now(),
    });
    stats.frames = files.length;
    stats.artifactFrames = artifactIndices.length;
    stats.rawRegions = rawRegions;
    stats.staticTracking = trackInfo.isStatic;
    stats.trackedFrames = trackInfo.trackedFrames;
    stats.skippedFrames = Math.max(0, files.length - candidates.length);

    if (!candidates.length) {
      console.log(`[pipeline] Skipped ${skippedTiny} tiny (<${MIN_REGION_SIZE}x${MIN_REGION_SIZE}) artifact region(s) — no LaMa cleanup needed.`);
      return { polished: 0, refined: 0, regions: 0, skippedTiny, cacheHits: 0, flowReusedFrames: 0 };
    }

    // Step 2: Merge overlapping regions across contiguous frames with similar surrounding context.
    const groups = [];
    for (const cand of candidates) {
      const prev = groups[groups.length - 1];
      const ringStats = prev
        ? contextRingStats(prev.anchorPatch, cand.patchBuf, r.w, r.h, {
          x0: Math.min(prev.unionBox.x0, cand.unionBox.x0),
          y0: Math.min(prev.unionBox.y0, cand.unionBox.y0),
          x1: Math.max(prev.unionBox.x1, cand.unionBox.x1),
          y1: Math.max(prev.unionBox.y1, cand.unionBox.y1),
        })
        : null;
      const canMerge =
        prev &&
        prev.members.length < maxGroupFrames &&
        cand.frameIdx - prev.members[prev.members.length - 1].frameIdx <= 3 &&
        boxesOverlapOrClose(prev.unionBox, cand.unionBox, 24) &&
        ringStats.mean <= mergeDiffThresh &&
        ringStats.p90 <= mergeP90Thresh;

      if (canMerge) {
        prev.members.push(cand);
        prev.unionBox = {
          x0: Math.min(prev.unionBox.x0, cand.unionBox.x0),
          y0: Math.min(prev.unionBox.y0, cand.unionBox.y0),
          x1: Math.max(prev.unionBox.x1, cand.unionBox.x1),
          y1: Math.max(prev.unionBox.y1, cand.unionBox.y1),
        };
        for (let p = 0; p < prev.unionMask.length; p++) {
          if (cand.mask[p]) prev.unionMask[p] = 255;
        }
      } else {
        groups.push({
          members: [cand],
          unionBox: { ...cand.unionBox },
          unionMask: new Uint8Array(cand.mask),
          anchorPatch: cand.patchBuf,
        });
      }
    }
    stats.mergedRegions = groups.length;

    await fs.rm(ctxDir, { recursive: true, force: true });
    await fs.mkdir(ctxDir);
    await video.extract(input, meta, ctxRegion, ctxDir);
    await lama.warmup((msg) => { job.stage = msg; });
    const info = lama.providerInfo();
    const precision = info?.precision || 'fp32';

    console.log(
      `[pipeline] Merged ${artifactIndices.length} artifact frames (${rawRegions} raw regions) into ${groups.length} cleanup group${groups.length === 1 ? '' : 's'} ` +
      `(skipped ${skippedTiny} <${MIN_REGION_SIZE}x${MIN_REGION_SIZE})`,
    );

    const regionCache = new Map();
    const keyframeBank = [];
    let completedRegions = 0;
    let polishedFrames = 0;
    let refined = 0;
    let cacheHits = 0;
    let flowReusedFrames = 0;
    let lamaCalls = 0;
    let totalInferMs = 0;

    // Helper: composite a cleaned crop buffer onto a group's members with optional optical flow shift.
    async function applyGroupPatch(group, repairedRgb, alphaBytes, dx = 0, dy = 0) {
      await Promise.all(group.members.map(async (member) => {
        checkCancel(job);
        let finalPatch = Buffer.from(member.patchBuf);
        if (Math.abs(dx) > 0.25 || Math.abs(dy) > 0.25) {
          // Extract sub-patch matching member coords and warp smoothly by flow displacement.
          const anchorSub = Buffer.allocUnsafe(r.w * r.h * 3);
          const subAlpha = Buffer.alloc(r.w * r.h);
          for (let py = 0; py < r.h; py++) {
            const cy = oy + py;
            if (cy < 0 || cy >= ctxRegion.size) continue;
            for (let px = 0; px < r.w; px++) {
              const cx = ox + px;
              if (cx < 0 || cx >= ctxRegion.size) continue;
              const si = (cy * ctxRegion.size + cx) * 3;
              const di = (py * r.w + px) * 3;
              anchorSub[di] = repairedRgb[si];
              anchorSub[di + 1] = repairedRgb[si + 1];
              anchorSub[di + 2] = repairedRgb[si + 2];
              subAlpha[py * r.w + px] = alphaBytes[cy * ctxRegion.size + cx];
            }
          }
          finalPatch = tracker.warpPatchByFlow(anchorSub, member.patchBuf, subAlpha, r.w, r.h, dx, dy).rgb;
        } else {
          for (let py = 0; py < r.h; py++) {
            const cy = oy + py;
            if (cy < 0 || cy >= ctxRegion.size) continue;
            for (let px = 0; px < r.w; px++) {
              const cx = ox + px;
              if (cx < 0 || cx >= ctxRegion.size) continue;
              const alphaByte = alphaBytes[cy * ctxRegion.size + cx];
              if (alphaByte === 0) continue;
              const dstIdx = (py * r.w + px) * 3;
              const srcIdx = (cy * ctxRegion.size + cx) * 3;
              if (alphaByte === 255) {
                finalPatch[dstIdx] = repairedRgb[srcIdx];
                finalPatch[dstIdx + 1] = repairedRgb[srcIdx + 1];
                finalPatch[dstIdx + 2] = repairedRgb[srcIdx + 2];
              } else {
                const a = alphaByte / 255;
                const inv = 1 - a;
                finalPatch[dstIdx] = Math.round(finalPatch[dstIdx] * inv + repairedRgb[srcIdx] * a);
                finalPatch[dstIdx + 1] = Math.round(finalPatch[dstIdx + 1] * inv + repairedRgb[srcIdx + 1] * a);
                finalPatch[dstIdx + 2] = Math.round(finalPatch[dstIdx + 2] * inv + repairedRgb[srcIdx + 2] * a);
              }
            }
          }
        }
        await sharp(finalPatch, { raw: { width: r.w, height: r.h, channels: 3 } })
          .png()
          .toFile(path.join(patches, member.file));
      }));
    }

    // Sequential keyframe processing maximizes optical flow + cache reuse (<10 LaMa calls for ~96 frames).
    for (const group of groups) {
      checkCancel(job);
      const rep = group.members[group.members.length >> 1];

      // Try Optical Flow reuse against existing repaired keyframes BEFORE running LaMa.
      let reusedKf = null;
      let flowDx = 0;
      let flowDy = 0;
      for (let k = keyframeBank.length - 1; k >= Math.max(0, keyframeBank.length - 6); k--) {
        const kf = keyframeBank[k];
        const flow = tracker.estimateLocalFlow(kf.anchorPatch, rep.patchBuf, r.w, r.h, {
          x: group.unionBox.x0,
          y: group.unionBox.y0,
          w: group.unionBox.x1 - group.unionBox.x0,
          h: group.unionBox.y1 - group.unionBox.y0,
        }, 6);
        if (Math.hypot(flow.dx, flow.dy) <= 6 && flow.confidence >= 0.65) {
          const check = tracker.canReuseKeyframePatch(kf.anchorPatch, rep.patchBuf, r.w, r.h, group.unionBox, flow.dx, flow.dy, {
            maxMeanDiff: flowReuseMean,
            maxP90Diff: flowReuseP90,
          });
          if (check.ok) {
            reusedKf = kf;
            flowDx = flow.dx;
            flowDy = flow.dy;
            break;
          }
        }
      }

      if (reusedKf) {
        await applyGroupPatch(group, reusedKf.out.rgb, reusedKf.out.alphaBytes, flowDx, flowDy);
        flowReusedFrames += group.members.length;
      } else {
        const ctxRgb = Buffer.from(await sharp(path.join(ctxDir, rep.file)).removeAlpha().raw().toBuffer());
        const ctxMask = new Uint8Array(ctxRegion.size * ctxRegion.size);
        for (let py = 0; py < r.h; py++) {
          const cy = oy + py;
          if (cy < 0 || cy >= ctxRegion.size) continue;
          for (let px = 0; px < r.w; px++) {
            const cx = ox + px;
            if (cx < 0 || cx >= ctxRegion.size) continue;
            const srcIdx = (py * r.w + px) * 3;
            const dstIdx = (cy * ctxRegion.size + cx) * 3;
            ctxRgb[dstIdx] = rep.patchBuf[srcIdx];
            ctxRgb[dstIdx + 1] = rep.patchBuf[srcIdx + 1];
            ctxRgb[dstIdx + 2] = rep.patchBuf[srcIdx + 2];
            if (group.unionMask[py * r.w + px]) ctxMask[cy * ctxRegion.size + cx] = 255;
          }
        }

        const ctxBbox = {
          x0: Math.max(0, ox + group.unionBox.x0),
          y0: Math.max(0, oy + group.unionBox.y0),
          x1: Math.min(ctxRegion.size, ox + group.unionBox.x1),
          y1: Math.min(ctxRegion.size, oy + group.unionBox.y1),
        };
        const cacheKey = buildRegionCacheKey(ctxRgb, ctxMask, ctxRegion.size, ctxBbox);
        let out = regionCache.get(cacheKey);
        if (out) {
          cacheHits++;
        } else {
          const tInfer = Date.now();
          out = await lama.inpaintRaw(ctxRgb, ctxRegion.size, localBox, {
            mask: ctxMask,
            expandPx: 3,
            featherPx: 3,
            verify: true,
            skipGhostCheck: true,
            refineThreshold,
            maxPasses: 2,
          });
          totalInferMs += Date.now() - tInfer;
          lamaCalls += out.passes;
          regionCache.set(cacheKey, out);
          if (out.refined) refined++;
          job.calls = (job.calls || 0) + out.passes;
        }
        keyframeBank.push({ anchorPatch: rep.patchBuf, out });
        await applyGroupPatch(group, out.rgb, out.alphaBytes, 0, 0);
      }

      polishedFrames += group.members.length;
      completedRegions++;
      Object.assign(job, {
        stage: `Cleaning region ${completedRegions}/${groups.length} (${lamaCalls} LaMa calls, ${flowReusedFrames} flow-reused)`,
        progress: 65 + Math.round((completedRegions / groups.length) * 14),
      });
    }

    stats.cacheHits = cacheHits;
    stats.flowReusedFrames = flowReusedFrames;
    stats.lamaCalls = lamaCalls;
    stats.totalInferMs = totalInferMs;

    const sec = ((Date.now() - tStart) / 1000).toFixed(1);
    console.log(
      `[pipeline] LaMa cleanup done in ${sec}s (${groups.length} groups, ${lamaCalls} LaMa call${lamaCalls === 1 ? '' : 's'}, ` +
      `${flowReusedFrames} flow-reused, ${cacheHits} cache hit${cacheHits === 1 ? '' : 's'}, ${refined} refined in pass 2)`,
    );
    return { polished: polishedFrames, refined, precision, regions: groups.length, skippedTiny, cacheHits, flowReusedFrames, lamaCalls, elapsedSec: Number(sec) };
  } catch (err) {
    if (err?.cancelled) throw err;
    console.warn(`[pipeline] Post-unblend LaMa cleanup skipped: ${err.message}`);
    return { polished: 0, refined: 0, regions: 0, skippedTiny: 0, cacheHits: 0, flowReusedFrames: 0, lamaCalls: 0 };
  } finally {
    await fs.rm(ctxDir, { recursive: true, force: true });
  }
}

function printPerformanceReport(job, totalStartMs) {
  const s = job.perfStats || {};
  const totalSec = ((Date.now() - totalStartMs) / 1000).toFixed(1);
  const avgInf = s.lamaCalls > 0 ? `${Math.round(s.totalInferMs / s.lamaCalls)}ms` : '0ms';
  console.log(`Frames: ${s.frames ?? 0}`);
  console.log(`Artifact Frames: ${s.artifactFrames ?? 0}`);
  console.log(`Raw Regions: ${s.rawRegions ?? 0}`);
  console.log(`Merged Regions: ${s.mergedRegions ?? 0}`);
  console.log(`Static Tracking: ${s.staticTracking ? 'ENABLED' : 'DISABLED'}`);
  console.log(`Tracked Frames: ${s.trackedFrames ?? 0}`);
  console.log(`Skipped Frames: ${s.skippedFrames ?? 0}`);
  console.log(`Cache Hits: ${s.cacheHits ?? 0}`);
  console.log(`Optical Flow Reused Frames: ${s.flowReusedFrames ?? 0}`);
  console.log(`LaMa Calls: ${s.lamaCalls ?? 0}`);
  console.log(`Average Inference: ${avgInf}`);
  console.log(`Total Time: ${totalSec}s`);
}

module.exports = async function process_(job) {
  const totalStartMs = Date.now();
  job.perfStats = {
    frames: 0,
    artifactFrames: 0,
    rawRegions: 0,
    mergedRegions: 0,
    staticTracking: false,
    trackedFrames: 0,
    skippedFrames: 0,
    cacheHits: 0,
    flowReusedFrames: 0,
    lamaCalls: 0,
    totalInferMs: 0,
    totalStartMs,
  };
  const mode = job.mode || 'auto';
  const allowLama = process.env.ALLOW_LAMA_FALLBACK !== 'false' && lama.available();
  const allowDelogo = process.env.ALLOW_DELOGO_FALLBACK !== 'false';

  // Stage 1: Gemini Detection (cached model: gemini-3.1-flash-lite) -> Corner -> Multi-scale -> Temporal -> Mask Refinement.
  await ensureDetection(job);

  if (mode === 'delogo') { await runDelogo(job); printPerformanceReport(job, totalStartMs); return; }
  if (mode === 'unblend') { await unblend.run(job); printPerformanceReport(job, totalStartMs); return; }
  if (mode === 'lama') { await runFrameInpaint(job, 'lama'); printPerformanceReport(job, totalStartMs); return; }
  if (mode === 'runware') {
    if (!runware.available()) {
      throw new Error(`Runware unavailable: ${runware.disabledReason() || 'disabled'}`);
    }
    await runFrameInpaint(job, 'runware');
    printPerformanceReport(job, totalStartMs);
    return;
  }
  if (mode === 'ai') { await runFrameInpaint(job, 'gemini'); printPerformanceReport(job, totalStartMs); return; }

  // Production pipeline order (completely local restoration after detection):
  // Gemini Detection -> Corner/Multi-scale/Temporal -> Mask Refinement -> Static Tracking ->
  // Smart Unblend -> Quality Verify -> Local LaMa -> Local Post Processing -> Final Verify ->
  // Optional Gemini Final Touch-Up (only if explicitly enabled & quota exists) -> Export.
  try {
    const confidence = job.detection?.confidence ?? 100;
    const sharedSkipModels = new Set();
    const res = await unblend.run(job, {
      requireAuto: true,
      forceTrial: confidence > 80,
      postInpaint: allowLama ? (ctx) => polishUnblendArtifacts(job, ctx) : undefined,
      postProcess: async ({ artifactIndices, files, r, est, frames, patches }) => {
        let kept = 0, reverted = 0, coreModifiedTotal = 0;
        for (let k = 0; k < artifactIndices.length; k++) {
          checkCancel(job);
          const idx = artifactIndices[k];
          const file = files[idx];
          const origRgb = await sharp(path.join(frames, file)).removeAlpha().raw().toBuffer();
          const cleanedRgb = await sharp(path.join(patches, file)).removeAlpha().raw().toBuffer();
          const pp = postProcess.localPostProcess(origRgb, cleanedRgb, est.maskBin, r.w, r.h, {
            frameIndex: idx,
            skipGhostCheck: true,
          });
          coreModifiedTotal += pp.zoneStats?.coreModifiedPixels || 0;
          if (!pp.reverted) {
            await sharp(pp.rgb, { raw: { width: r.w, height: r.h, channels: 3 } })
              .png()
              .toFile(path.join(patches, file));
            kept++;
          } else {
            reverted++;
          }
        }
        console.log(`[postprocess] Seam-ring-only blend done (${kept} accepted, ${reverted} reverted, coreModified=${coreModifiedTotal})`);
        // Temporal Stabilizer right after Local Post Processing (ZERO changes to detect/unblend/LaMa).
        if (process.env.TEMPORAL_STABILIZER !== 'false' && artifactIndices.length >= 2) {
          const tsStats = await temporalStabilizer.stabilizeSequence({
            indices: artifactIndices,
            loadOrigRgb: async (k) => sharp(path.join(frames, files[artifactIndices[k]])).removeAlpha().raw().toBuffer(),
            loadRepairedRgb: async (k) => sharp(path.join(patches, files[artifactIndices[k]])).removeAlpha().raw().toBuffer(),
            saveStabilizedRgb: async (k, rgbBuf) => {
              await sharp(rgbBuf, { raw: { width: r.w, height: r.h, channels: 3 } })
                .png()
                .toFile(path.join(patches, files[artifactIndices[k]]));
            },
            mask: est.maskBin,
            w: r.w,
            h: r.h,
          });
          job.temporalStats = tsStats;
        }
        return { processed: artifactIndices.length, kept, reverted, fabricFrames, patchMatchFrames };
      },
      postTouchUp: touchUp.enabled()
        ? async ({ artifactIndices, files, r, est, frames, patches }) => {
          const loadPatch = async (fileIdx) => (
            fileIdx >= 0 && fileIdx < files.length
              ? sharp(path.join(patches, files[fileIdx])).removeAlpha().raw().toBuffer()
              : null
          );
          const summary = await touchUp.runTouchUpSequence({
            job,
            files: artifactIndices,
            loadOrigRgb: async (k) => sharp(path.join(frames, files[artifactIndices[k]])).removeAlpha().raw().toBuffer(),
            loadLamaRgb: async (k) => loadPatch(artifactIndices[k]),
            loadPrevRgb: async (k) => loadPatch(artifactIndices[k] - 1),
            loadNextRgb: async (k) => loadPatch(artifactIndices[k] + 1),
            saveCleanedRgb: async (k, rgbBuf) => {
              await sharp(rgbBuf, { raw: { width: r.w, height: r.h, channels: 3 } })
                .png()
                .toFile(path.join(patches, files[artifactIndices[k]]));
            },
            binaryMask: est.maskBin,
            frameW: r.w,
            frameH: r.h,
            skipModels: sharedSkipModels,
            skipGhostCheck: true,
          });
          job.touchUp = summary;
          return summary;
        }
        : undefined,
    });
    job.verification = {
      method: job.method,
      artifactsFound: res.artifactsFound,
      lamaPolished: res.lamaPolished,
      touchUp: job.touchUp || null,
    };
    printPerformanceReport(job, totalStartMs);
    return;
  } catch (err) {
    if (err?.cancelled) throw err;
    if (!err?.unblendReverted) {
      console.warn(`[pipeline] Smart Unblend reverted (${err.message}), continuing with Local LaMa ONNX...`);
    }
  }

  const reasons = [];
  if (runware.configured() && !runware.available()) {
    console.log(`[pipeline] Skipping Runware (${runware.disabledReason()}).`);
  }
  if (allowLama) {
    try {
      await runFrameInpaint(job, 'lama');
      printPerformanceReport(job, totalStartMs);
      return;
    } catch (err) {
      if (err?.cancelled) throw err;
      reasons.push(`lama failed (${err.message.slice(0, 90)})`);
      console.warn(`[pipeline] ${reasons[reasons.length - 1]}`);
    }
  } else {
    reasons.push('lama model unavailable');
  }

  if (allowDelogo) {
    await runDelogo(job, `${reasons.join('; ')} — used free local FFmpeg delogo`);
    printPerformanceReport(job, totalStartMs);
    return;
  }
  throw new Error(reasons.join('; ') || 'No removal provider is available.');
};
