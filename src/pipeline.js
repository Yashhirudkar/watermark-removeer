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

    for (const [i, file] of files.entries()) {
      checkCancel(job);
      const src = path.join(frames, file);
      const raw = await sharp(src).removeAlpha().raw().toBuffer();
      // Unchanged background reuses the last patch, which prevents flicker and lowers cost.
      if (!key || change(raw, key, local, r.size) > threshold) {
        if (engine !== 'lama' && job.calls >= limit) {
          throw new Error(`Reached MAX_AI_CALLS (${limit}). Use a shorter clip or raise the limit.`);
        }
        job.calls++;
        const t0 = Date.now();
        let rgb, alphaMask = mask;
        const info = { raw: { width: r.size, height: r.size, channels: 3 } };
        if (engine === 'lama') {
          const out = await lama.inpaintRaw(raw, r.size, local, {
            mask: lamaMaskCache?.mask,
            onStatus: (msg) => { job.stage = msg; },
            verify: true,
            maxPasses: 2,
          });
          rgb = out.rgb;
          alphaMask = out.alphaBytes;
          if (out.refined) refinedFrames++;
          if (out.finalScore < 8 || out.refined || out.passes === 1) verifiedClean++;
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
      job.verification = {
        totalFrames: files.length,
        uniqueEdits: job.calls,
        verifiedClean,
        refinedFrames,
        maskSource: lamaMaskCache?.source || 'box',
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

// Compute mean RGB difference between two crops on the surrounding context outside `box`.
function contextRingDiff(rgbA, rgbB, w, h, box, ring = 14) {
  const x0 = Math.max(0, box.x0 - ring);
  const y0 = Math.max(0, box.y0 - ring);
  const x1 = Math.min(w, box.x1 + ring);
  const y1 = Math.min(h, box.y1 + ring);
  let sum = 0, n = 0;
  for (let y = y0; y < y1; y += 2) {
    for (let x = x0; x < x1; x += 2) {
      if (x >= box.x0 && x < box.x1 && y >= box.y0 && y < box.y1) continue;
      const i = (y * w + x) * 3;
      sum += Math.abs(rgbA[i] - rgbB[i]) + Math.abs(rgbA[i + 1] - rgbB[i + 1]) + Math.abs(rgbA[i + 2] - rgbB[i + 2]);
      n += 3;
    }
  }
  return n ? sum / n : 0;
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

async function polishUnblendArtifacts(job, { artifactIndices, artifactMasks, files, r, patches, input, dir, meta }) {
  const ctxDir = path.join(dir, 'lama_ctx');
  const tStart = Date.now();
  try {
    const ctxRegion = region(job.box, meta.width, meta.height, 2.2);
    const localBox = { x: job.box.x - ctxRegion.x, y: job.box.y - ctxRegion.y, w: job.box.w, h: job.box.h };
    const ox = r.x - ctxRegion.x;
    const oy = r.y - ctxRegion.y;
    const maxGroupFrames = Math.max(1, Number(process.env.LAMA_MERGE_MAX_FRAMES || 8));
    const mergeDiffThresh = Number(process.env.LAMA_MERGE_DIFF_THRESHOLD ?? 10);
    const refineThreshold = Number(process.env.LAMA_REFINE_THRESHOLD ?? 10);

    // Step 1: Spatially merge overlapping/nearby artifacts within each frame and skip tiny (<8x8) regions.
    const candidates = [];
    let skippedTiny = 0;
    for (let k = 0; k < artifactIndices.length; k++) {
      const frameIdx = artifactIndices[k];
      const file = files[frameIdx];
      const { boxes, skippedTiny: tiny } = extractMergedRegions(artifactMasks[k], r.w, r.h);
      skippedTiny += tiny;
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

    if (!candidates.length) {
      console.log(`[pipeline] Skipped ${skippedTiny} tiny (<${MIN_REGION_SIZE}x${MIN_REGION_SIZE}) artifact region(s) — no LaMa cleanup needed.`);
      return { polished: 0, refined: 0, regions: 0, skippedTiny, cacheHits: 0 };
    }

    // Step 2: Merge overlapping regions across contiguous frames with similar surrounding context.
    const groups = [];
    for (const cand of candidates) {
      const prev = groups[groups.length - 1];
      const canMerge =
        prev &&
        prev.members.length < maxGroupFrames &&
        cand.frameIdx - prev.members[prev.members.length - 1].frameIdx <= 2 &&
        boxesOverlapOrClose(prev.unionBox, cand.unionBox, 16) &&
        contextRingDiff(prev.anchorPatch, cand.patchBuf, r.w, r.h, {
          x0: Math.min(prev.unionBox.x0, cand.unionBox.x0),
          y0: Math.min(prev.unionBox.y0, cand.unionBox.y0),
          x1: Math.max(prev.unionBox.x1, cand.unionBox.x1),
          y1: Math.max(prev.unionBox.y1, cand.unionBox.y1),
        }) <= mergeDiffThresh;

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

    await fs.rm(ctxDir, { recursive: true, force: true });
    await fs.mkdir(ctxDir);
    await video.extract(input, meta, ctxRegion, ctxDir);
    await lama.warmup((msg) => { job.stage = msg; });
    const info = lama.providerInfo();
    const precision = info?.precision || 'fp32';
    const concurrency = Math.max(1, Math.min(groups.length, lama.recommendedConcurrency()));

    console.log(
      `[pipeline] Merged ${artifactIndices.length} artifact frames into ${groups.length} cleanup region${groups.length === 1 ? '' : 's'} ` +
      `(skipped ${skippedTiny} <${MIN_REGION_SIZE}x${MIN_REGION_SIZE}, concurrency=${concurrency})`,
    );

    const regionCache = new Map();
    let completedRegions = 0;
    let polishedFrames = 0;
    let refined = 0;
    let cacheHits = 0;
    let nextIdx = 0;

    async function processGroup(group) {
      checkCancel(job);
      const rep = group.members[group.members.length >> 1];
      const ctxRgb = Buffer.from(await sharp(path.join(ctxDir, rep.file)).removeAlpha().raw().toBuffer());

      // Overlay Smart Unblend's already-cleaned patch onto the full-context crop before LaMa runs.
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
        out = await lama.inpaintRaw(ctxRgb, ctxRegion.size, localBox, {
          mask: ctxMask,
          expandPx: 5,
          featherPx: 4,
          verify: true,
          skipGhostCheck: true,
          refineThreshold,
          maxPasses: 2,
        });
        regionCache.set(cacheKey, out);
        if (out.refined) refined++;
        job.calls = (job.calls || 0) + out.passes;
      }

      // Composite only the masked/feathered cleaned pixels back onto every frame in this group.
      await Promise.all(group.members.map(async (member) => {
        checkCancel(job);
        const finalPatch = Buffer.from(member.patchBuf);
        for (let py = 0; py < r.h; py++) {
          const cy = oy + py;
          if (cy < 0 || cy >= ctxRegion.size) continue;
          for (let px = 0; px < r.w; px++) {
            const cx = ox + px;
            if (cx < 0 || cx >= ctxRegion.size) continue;
            const alphaByte = out.alphaBytes[cy * ctxRegion.size + cx];
            if (alphaByte === 0) continue;
            const dstIdx = (py * r.w + px) * 3;
            const srcIdx = (cy * ctxRegion.size + cx) * 3;
            if (alphaByte === 255) {
              finalPatch[dstIdx] = out.rgb[srcIdx];
              finalPatch[dstIdx + 1] = out.rgb[srcIdx + 1];
              finalPatch[dstIdx + 2] = out.rgb[srcIdx + 2];
            } else {
              const a = alphaByte / 255;
              const inv = 1 - a;
              finalPatch[dstIdx] = Math.round(finalPatch[dstIdx] * inv + out.rgb[srcIdx] * a);
              finalPatch[dstIdx + 1] = Math.round(finalPatch[dstIdx + 1] * inv + out.rgb[srcIdx + 1] * a);
              finalPatch[dstIdx + 2] = Math.round(finalPatch[dstIdx + 2] * inv + out.rgb[srcIdx + 2] * a);
            }
          }
        }
        await sharp(finalPatch, { raw: { width: r.w, height: r.h, channels: 3 } })
          .png()
          .toFile(path.join(patches, member.file));
      }));

      polishedFrames += group.members.length;
      completedRegions++;
      Object.assign(job, {
        stage: `Cleaning region ${completedRegions}/${groups.length}`,
        progress: 65 + Math.round((completedRegions / groups.length) * 14),
      });
    }

    const workers = Array.from({ length: concurrency }, async () => {
      while (true) {
        const idx = nextIdx++;
        if (idx >= groups.length) break;
        await processGroup(groups[idx]);
      }
    });
    await Promise.all(workers);

    const sec = ((Date.now() - tStart) / 1000).toFixed(1);
    console.log(
      `[pipeline] LaMa cleanup done in ${sec}s (${groups.length} regions covering ${polishedFrames} frames, ` +
      `${cacheHits} cache hit${cacheHits === 1 ? '' : 's'}, ${refined} refined in pass 2)`,
    );
    return { polished: polishedFrames, refined, precision, regions: groups.length, skippedTiny, cacheHits, elapsedSec: Number(sec) };
  } catch (err) {
    if (err?.cancelled) throw err;
    console.warn(`[pipeline] Post-unblend LaMa cleanup skipped: ${err.message}`);
    return { polished: 0, refined: 0, regions: 0, skippedTiny: 0, cacheHits: 0 };
  } finally {
    await fs.rm(ctxDir, { recursive: true, force: true });
  }
}

module.exports = async function process_(job) {
  const mode = job.mode || 'auto';
  const allowLama = process.env.ALLOW_LAMA_FALLBACK !== 'false' && lama.available();
  const allowDelogo = process.env.ALLOW_DELOGO_FALLBACK !== 'false';

  // Stage 1: Ensure detected watermark box (reuses cached Gemini detection & working model).
  await ensureDetection(job);

  if (mode === 'delogo') return runDelogo(job);
  if (mode === 'unblend') return unblend.run(job);
  if (mode === 'lama') return runFrameInpaint(job, 'lama');
  if (mode === 'runware') {
    if (!runware.available()) {
      throw new Error(`Runware unavailable: ${runware.disabledReason() || 'disabled'}`);
    }
    return runFrameInpaint(job, 'runware');
  }
  if (mode === 'ai') return runFrameInpaint(job, 'gemini');

  // Redesigned Auto pipeline order (quality first, no wasted network waits):
  // 1. Gemini Detection (cached model + cached accurate mask)
  // 2. Smart Unblend (translucent watermarks only)
  // 3. Quality Verification (ghosting, blur, texture loss, white patches, remaining watermark)
  // 4. Local LaMa ONNX (only damaged regions, highest quality, auto-feathered)
  // 5. Final Verification (every frame, max 2 LaMa passes total)
  try {
    // If watermark confidence > 80% (or user-confirmed box), always run one Smart Unblend trial first.
    const confidence = job.detection?.confidence ?? 100;
    const res = await unblend.run(job, {
      requireAuto: true,
      forceTrial: confidence > 80,
      postInpaint: allowLama ? (ctx) => polishUnblendArtifacts(job, ctx) : undefined,
    });
    job.verification = {
      method: job.method,
      artifactsFound: res.artifactsFound,
      lamaPolished: res.lamaPolished,
    };
    return;
  } catch (err) {
    if (err?.cancelled) throw err;
    if (!err?.unblendReverted) {
      console.warn(`[pipeline] Smart Unblend reverted (${err.message}), continuing with Local LaMa ONNX...`);
    }
  }

  // Opaque/colored/non-translucent watermarks go directly to Local LaMa ONNX with accurate cached mask.
  // Unavailable cloud providers (Fal.ai absent, Runware skipped when credits unavailable) are bypassed.
  const reasons = [];
  if (runware.configured() && !runware.available()) {
    console.log(`[pipeline] Skipping Runware (${runware.disabledReason()}).`);
  }
  if (allowLama) {
    try {
      await runFrameInpaint(job, 'lama');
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
    return;
  }
  throw new Error(reasons.join('; ') || 'No removal provider is available.');
};
