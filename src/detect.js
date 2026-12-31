const fs = require('fs/promises');
const path = require('path');
const sharp = require('sharp');
const video = require('./video');
const ai = require('./ai');

const MIN_WM_PX = 12;
const MAX_WM_PX = 180;
const ZOOM_SCALES = [1, 2, 4]; // 100%, 200%, 400%
const GEMINI_PASS2_CONFIDENCE = 95;

const lumAt = (buf, i) => 0.299 * buf[i] + 0.587 * buf[i + 1] + 0.114 * buf[i + 2];

// Fast separable box blur on single-channel Float32Array.
function blur1ch(src, w, h, r) {
  const tmp = new Float32Array(w * h);
  const dst = new Float32Array(w * h);
  const rad = Math.max(1, Math.round(r));
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let sum = 0;
    const initEnd = Math.min(w - 1, rad);
    for (let x = 0; x <= initEnd; x++) sum += src[row + x];
    let cnt = initEnd + 1;
    for (let x = 0; x < w; x++) {
      tmp[row + x] = sum / cnt;
      const addX = x + rad + 1;
      const remX = x - rad;
      if (addX < w) { sum += src[row + addX]; cnt++; }
      if (remX >= 0) { sum -= src[row + remX]; cnt--; }
    }
  }
  for (let x = 0; x < w; x++) {
    let sum = 0;
    const initEnd = Math.min(h - 1, rad);
    for (let y = 0; y <= initEnd; y++) sum += tmp[y * w + x];
    let cnt = initEnd + 1;
    for (let y = 0; y < h; y++) {
      dst[y * w + x] = sum / cnt;
      const addY = y + rad + 1;
      const remY = y - rad;
      if (addY < h) { sum += tmp[addY * w + x]; cnt++; }
      if (remY >= 0) { sum -= tmp[remY * w + x]; cnt--; }
    }
  }
  return dst;
}

function getCornerRois(W, H) {
  const rw = Math.max(96, Math.min(Math.round(W * 0.28), Math.min(W, 300)));
  const rh = Math.max(96, Math.min(Math.round(H * 0.24), Math.min(H, 260)));
  return [
    { name: 'top-left', x: 0, y: 0, w: rw, h: rh },
    { name: 'top-right', x: W - rw, y: 0, w: rw, h: rh },
    { name: 'bottom-left', x: 0, y: H - rh, w: rw, h: rh },
    { name: 'bottom-right', x: W - rw, y: H - rh, w: rw, h: rh },
  ];
}

function boxesOverlapOrClose(a, b, gap = 10) {
  return (
    a.x - gap <= b.x + b.w && b.x - gap <= a.x + a.w &&
    a.y - gap <= b.y + b.h && b.y - gap <= a.y + a.h
  );
}

function mergeBoxPair(a, b) {
  const x0 = Math.min(a.x, b.x);
  const y0 = Math.min(a.y, b.y);
  const x1 = Math.max(a.x + a.w, b.x + b.w);
  const y1 = Math.max(a.y + a.h, b.y + b.h);
  return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
}

function classifyLogoKind(avgDiff, sat, haloRatio, tempDelta) {
  if (tempDelta >= 6.5 && avgDiff >= 4) return 'animated';
  if (haloRatio >= 0.35 && avgDiff >= 6) return 'glowing';
  if (avgDiff >= 26 && sat <= 25) return 'white';
  if (avgDiff >= 10 && avgDiff < 26 && sat <= 28) return 'gray';
  return 'transparent';
}

// Analyze one corner ROI across multiple frames (including neighboring pairs) at a given zoom scale.
async function scanCornerAtScale(frameBufs, W, H, roi, scale) {
  const targetW = Math.min(360, Math.round(roi.w * scale));
  const targetH = Math.min(320, Math.round(roi.h * scale));
  const effScaleX = targetW / roi.w;
  const effScaleY = targetH / roi.h;

  const crops = [];
  for (const buf of frameBufs) {
    crops.push(
      await sharp(buf, { raw: { width: W, height: H, channels: 3 } })
        .extract({ left: roi.x, top: roi.y, width: roi.w, height: roi.h })
        .resize(targetW, targetH, { fit: 'fill', kernel: 'lanczos3' })
        .raw()
        .toBuffer(),
    );
  }

  const N = crops.length;
  const hw = targetW * targetH;
  const lums = crops.map((c) => {
    const l = new Float32Array(hw);
    for (let p = 0; p < hw; p++) l[p] = lumAt(c, p * 3);
    return l;
  });

  // Temporal median luminance and saturation per pixel.
  const medLum = new Float32Array(hw);
  const medSat = new Float32Array(hw);
  const scratch = new Float32Array(N);
  for (let p = 0; p < hw; p++) {
    for (let k = 0; k < N; k++) scratch[k] = lums[k][p];
    scratch.sort();
    medLum[p] = scratch[N >> 1];
    const i = p * 3;
    const c0 = crops[0];
    const mx = Math.max(c0[i], c0[i + 1], c0[i + 2]);
    const mn = Math.min(c0[i], c0[i + 1], c0[i + 2]);
    medSat[p] = mx - mn;
  }

  // Smooth local background using wide separable blur (exposes small logos + glow halos).
  const bgRad = Math.max(10, Math.min(28, Math.round(Math.max(targetW, targetH) * 0.14)));
  const bgLum = blur1ch(medLum, targetW, targetH, bgRad);
  const haloRad = Math.max(4, Math.round(bgRad * 0.45));
  const diffSigned = new Float32Array(hw);
  const diffAbs = new Float32Array(hw);
  for (let p = 0; p < hw; p++) {
    const d = medLum[p] - bgLum[p];
    diffSigned[p] = d;
    diffAbs[p] = Math.abs(d);
  }
  const haloBlur = blur1ch(diffAbs, targetW, targetH, haloRad);

  // Neighboring-frame comparison: detect consistent semi-transparent overlays and animated pulsing marks.
  const signPosCount = new Uint8Array(hw);
  const signNegCount = new Uint8Array(hw);
  const tempDeltaSum = new Float32Array(hw);
  let pairCount = 0;
  for (let k = 0; k < N; k++) {
    const bgK = blur1ch(lums[k], targetW, targetH, bgRad);
    for (let p = 0; p < hw; p++) {
      const dk = lums[k][p] - bgK[p];
      if (dk >= 3.5) signPosCount[p]++;
      else if (dk <= -3.5) signNegCount[p]++;
    }
    if (k + 1 < N) {
      pairCount++;
      for (let p = 0; p < hw; p++) {
        tempDeltaSum[p] += Math.abs(lums[k + 1][p] - lums[k][p]);
      }
    }
  }
  const avgTempDelta = new Float32Array(hw);
  let cornerTempBase = 0;
  if (pairCount > 0) {
    for (let p = 0; p < hw; p++) {
      avgTempDelta[p] = tempDeltaSum[p] / pairCount;
      cornerTempBase += avgTempDelta[p];
    }
    cornerTempBase /= hw;
  }

  // Adaptive background noise baseline inside this corner.
  const sortedDiff = Array.from(diffAbs).sort((a, b) => a - b);
  const p50 = sortedDiff[sortedDiff.length >> 1] || 0;
  const p85 = sortedDiff[Math.floor(sortedDiff.length * 0.85)] || 0;
  const baseThresh = Math.max(4.5, Math.min(18, Math.max(p50 * 2.4, p85 * 1.15)));

  const hitMask = new Uint8Array(hw);
  const minPersist = Math.max(2, Math.ceil(N * 0.65));
  for (let y = 2; y < targetH - 2; y++) {
    for (let x = 2; x < targetW - 2; x++) {
      const p = y * targetW + x;
      const persistentSign = signPosCount[p] >= minPersist || signNegCount[p] >= minPersist;
      const staticHit = diffAbs[p] >= baseThresh && persistentSign;
      const lowOpacityHit = diffAbs[p] >= 4.2 && persistentSign && haloBlur[p] >= 2.6;
      const animHit = pairCount > 0 && avgTempDelta[p] > Math.max(6.5, cornerTempBase * 2.4) && diffAbs[p] >= 3.5;
      if (staticHit || lowOpacityHit || animHit) {
        hitMask[p] = 1;
      }
    }
  }

  // Connected components -> filter to 12..180 original px and score confidence.
  const seen = new Uint8Array(hw);
  const stack = [];
  const candidates = [];
  for (let y = 2; y < targetH - 2; y++) {
    for (let x = 2; x < targetW - 2; x++) {
      const start = y * targetW + x;
      if (!hitMask[start] || seen[start]) continue;
      seen[start] = 1;
      stack.push(start);
      let x0 = x, x1 = x, y0 = y, y1 = y, count = 0;
      let sumDiff = 0, sumSat = 0, sumTemp = 0, haloPx = 0, posPx = 0, negPx = 0;
      const pixels = [];
      while (stack.length) {
        const p = stack.pop();
        const py = (p / targetW) | 0;
        const px = p - py * targetW;
        count++;
        pixels.push(p);
        sumDiff += diffAbs[p];
        sumSat += medSat[p];
        sumTemp += avgTempDelta[p];
        if (diffSigned[p] > 0) posPx++; else negPx++;
        if (haloBlur[p] >= 3.0 && diffAbs[p] < baseThresh * 1.35) haloPx++;
        if (px < x0) x0 = px;
        if (px > x1) x1 = px;
        if (py < y0) y0 = py;
        if (py > y1) y1 = py;
        if (px > 0 && hitMask[p - 1] && !seen[p - 1]) { seen[p - 1] = 1; stack.push(p - 1); }
        if (px < targetW - 1 && hitMask[p + 1] && !seen[p + 1]) { seen[p + 1] = 1; stack.push(p + 1); }
        if (py > 0 && hitMask[p - targetW] && !seen[p - targetW]) { seen[p - targetW] = 1; stack.push(p - targetW); }
        if (py < targetH - 1 && hitMask[p + targetW] && !seen[p + targetW]) { seen[p + targetW] = 1; stack.push(p + targetW); }
      }

      const ox = roi.x + x0 / effScaleX;
      const oy = roi.y + y0 / effScaleY;
      const ow = (x1 - x0 + 1) / effScaleX;
      const oh = (y1 - y0 + 1) / effScaleY;
      if (ow < MIN_WM_PX || oh < MIN_WM_PX || ow > MAX_WM_PX || oh > MAX_WM_PX) continue;

      const avgDiff = sumDiff / count;
      const avgSat = sumSat / count;
      const avgTemp = sumTemp / count;
      const haloRatio = haloPx / count;
      const areaFill = count / ((x1 - x0 + 1) * (y1 - y0 + 1));
      // Ignore ultra-thin 1px wall cracks/edges spanning across the corner.
      const aspect = Math.max(ow / oh, oh / ow);
      if (aspect > 6.5 || areaFill < 0.08) continue;
      // Ignore flat blobs touching the ROI interior border (usually real moving subject/window).
      const touchesInnerEdge =
        (roi.x > 0 && x0 <= 2) ||
        (roi.x === 0 && x1 >= targetW - 3) ||
        (roi.y > 0 && y0 <= 2) ||
        (roi.y === 0 && y1 >= targetH - 3);
      if (touchesInnerEdge && ow > 70 && oh > 70) continue;

      const polarityRatio = Math.max(posPx, negPx) / count;
      const kind = classifyLogoKind(avgDiff, avgSat, haloRatio, Math.max(0, avgTemp - cornerTempBase));
      const score = Math.min(96, Math.round(
        38 +
        Math.min(28, avgDiff * 0.9) +
        (polarityRatio - 0.5) * 32 +
        Math.min(10, areaFill * 18) +
        (scale > 1 ? 4 : 0),
      ));
      if (score < 56) continue;

      // Save tight pixel mask mapped to full-frame ROI coordinates later during merge.
      const localMask = new Uint8Array(roi.w * roi.h);
      for (const p of pixels) {
        const py = (p / targetW) | 0;
        const px = p - py * targetW;
        const fy = Math.min(roi.h - 1, Math.max(0, Math.round(py / effScaleY)));
        const fx = Math.min(roi.w - 1, Math.max(0, Math.round(px / effScaleX)));
        localMask[fy * roi.w + fx] = 255;
      }

      candidates.push({
        corner: roi.name,
        scale,
        kind,
        confidence: score,
        x: Math.max(0, Math.floor(ox)),
        y: Math.max(0, Math.floor(oy)),
        w: Math.min(W - Math.floor(ox), Math.ceil(ow)),
        h: Math.min(H - Math.floor(oy), Math.ceil(oh)),
        roi,
        localMask,
      });
    }
  }

  return candidates;
}

/**
 * Scan all 4 corners at 100%, 200%, and 400% zoom using temporal median + neighboring-frame
 * comparisons before calling Gemini AI.
 */
async function detectCornersMultiScale(framePaths, W, H, scales = ZOOM_SCALES) {
  const frameBufs = await Promise.all(
    framePaths.map((p) => sharp(p).resize(W, H, { fit: 'fill' }).removeAlpha().raw().toBuffer()),
  );
  const rois = getCornerRois(W, H);
  const rawHits = [];
  for (const roi of rois) {
    for (const scale of scales) {
      const hits = await scanCornerAtScale(frameBufs, W, H, roi, scale);
      rawHits.push(...hits);
    }
  }

  // Merge overlapping multi-scale hits within each corner.
  const merged = [];
  for (const hit of rawHits.sort((a, b) => b.confidence - a.confidence)) {
    const existing = merged.find((m) => m.corner === hit.corner && boxesOverlapOrClose(m, hit, 14));
    if (existing) {
      const box = mergeBoxPair(existing, hit);
      Object.assign(existing, box);
      existing.confidence = Math.min(97, Math.max(existing.confidence, hit.confidence) + 2);
      if (!existing.scales.includes(hit.scale)) existing.scales.push(hit.scale);
      for (let p = 0; p < existing.localMask.length; p++) {
        if (hit.localMask[p]) existing.localMask[p] = 255;
      }
    } else {
      merged.push({ ...hit, scales: [hit.scale] });
    }
  }

  return merged.sort((a, b) => b.confidence - a.confidence);
}

// Build a crisp high-resolution zoomed 2x2 corner montage for Gemini Pass 2.
async function buildHighResCornerMontage(framePath, W, H) {
  const rois = getCornerRois(W, H);
  const cellW = 512;
  const cellH = 448;
  const tiles = [];
  for (const [idx, roi] of rois.entries()) {
    const buf = await sharp(framePath)
      .extract({ left: roi.x, top: roi.y, width: roi.w, height: roi.h })
      .resize(cellW, cellH, { fit: 'fill', kernel: 'lanczos3' })
      .png()
      .toBuffer();
    tiles.push({
      input: buf,
      left: (idx % 2) * cellW,
      top: Math.floor(idx / 2) * cellH,
    });
  }
  const png = await sharp({
    create: { width: cellW * 2, height: cellH * 2, channels: 3, background: { r: 0, g: 0, b: 0 } },
  }).composite(tiles).png().toBuffer();
  return { png, rois, cellW, cellH };
}

function mapMontageBoxToFrame(normBox, montage) {
  const [ymin, xmin, ymax, xmax] = normBox;
  const cx = ((xmin + xmax) / 2000) * (montage.cellW * 2);
  const cy = ((ymin + ymax) / 2000) * (montage.cellH * 2);
  const idx = (cy >= montage.cellH ? 2 : 0) + (cx >= montage.cellW ? 1 : 0);
  const roi = montage.rois[idx];
  const ox = (idx % 2) * montage.cellW;
  const oy = Math.floor(idx / 2) * montage.cellH;
  const x0 = Math.max(0, Math.min(montage.cellW, (xmin / 1000) * montage.cellW * 2 - ox));
  const y0 = Math.max(0, Math.min(montage.cellH, (ymin / 1000) * montage.cellH * 2 - oy));
  const x1 = Math.max(0, Math.min(montage.cellW, (xmax / 1000) * montage.cellW * 2 - ox));
  const y1 = Math.max(0, Math.min(montage.cellH, (ymax / 1000) * montage.cellH * 2 - oy));
  if (x1 - x0 < 4 || y1 - y0 < 4) return null;
  return {
    x: Math.floor(roi.x + (x0 / montage.cellW) * roi.w),
    y: Math.floor(roi.y + (y0 / montage.cellH) * roi.h),
    w: Math.ceil(((x1 - x0) / montage.cellW) * roi.w),
    h: Math.ceil(((y1 - y0) / montage.cellH) * roi.h),
    corner: roi.name,
  };
}

// Morphological 3x3 erosion/dilation helpers for binary mask refinement.
function morphOp(mask, w, h, kind) {
  const out = new Uint8Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      let hit = kind === 'erode' ? 1 : 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const val = mask[(y + dy) * w + (x + dx)] > 0 ? 1 : 0;
          if (kind === 'erode' && !val) { hit = 0; break; }
          if (kind === 'dilate' && val) { hit = 1; break; }
        }
        if ((kind === 'erode' && !hit) || (kind === 'dilate' && hit)) break;
      }
      out[y * w + x] = hit ? 255 : 0;
    }
  }
  return out;
}

// Flood-fill from outer border so any enclosed interior hole inside a logo becomes solid 255.
function fillHoles(mask, w, h) {
  const hw = w * h;
  const outside = new Uint8Array(hw);
  const stack = [];
  for (let x = 0; x < w; x++) {
    if (!mask[x]) { outside[x] = 1; stack.push(x); }
    const b = (h - 1) * w + x;
    if (!mask[b]) { outside[b] = 1; stack.push(b); }
  }
  for (let y = 1; y < h - 1; y++) {
    const l = y * w;
    const r = y * w + w - 1;
    if (!mask[l]) { outside[l] = 1; stack.push(l); }
    if (!mask[r]) { outside[r] = 1; stack.push(r); }
  }
  while (stack.length) {
    const p = stack.pop();
    const py = (p / w) | 0;
    const px = p - py * w;
    if (px > 0 && !mask[p - 1] && !outside[p - 1]) { outside[p - 1] = 1; stack.push(p - 1); }
    if (px < w - 1 && !mask[p + 1] && !outside[p + 1]) { outside[p + 1] = 1; stack.push(p + 1); }
    if (py > 0 && !mask[p - w] && !outside[p - w]) { outside[p - w] = 1; stack.push(p - w); }
    if (py < h - 1 && !mask[p + w] && !outside[p + w]) { outside[p + w] = 1; stack.push(p + w); }
  }
  const out = new Uint8Array(hw);
  for (let p = 0; p < hw; p++) out[p] = (mask[p] || !outside[p]) ? 255 : 0;
  return out;
}

// Connected component filtering + nearby component merge (rejects specks, thin hair, compression noise).
function filterAndMergeComponents(mask, w, h, { minArea = 16, maxAspect = 7.5, mergeGap = 6 } = {}) {
  const hw = w * h;
  const seen = new Uint8Array(hw);
  const stack = [];
  const kept = [];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const start = y * w + x;
      if (!mask[start] || seen[start]) continue;
      seen[start] = 1;
      stack.push(start);
      const pixels = [];
      let x0 = x, x1 = x, y0 = y, y1 = y;
      while (stack.length) {
        const p = stack.pop();
        const py = (p / w) | 0;
        const px = p - py * w;
        pixels.push(p);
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
      const aspect = Math.max(bw / bh, bh / bw);
      const fill = pixels.length / (bw * bh);
      // Reject isolated image noise specks, thin hair/scratch lines, and sparse motion-blur streaks.
      if (pixels.length < minArea || aspect > maxAspect || fill < 0.06) continue;
      kept.push({ x0, y0, x1: x1 + 1, y1: y1 + 1, pixels });
    }
  }

  // Merge nearby valid components belonging to the same watermark.
  let merged = true;
  while (merged && kept.length > 1) {
    merged = false;
    for (let i = 0; i < kept.length && !merged; i++) {
      for (let j = i + 1; j < kept.length; j++) {
        const a = kept[i], b = kept[j];
        const near = a.x0 - mergeGap <= b.x1 && b.x0 - mergeGap <= a.x1 && a.y0 - mergeGap <= b.y1 && b.y0 - mergeGap <= a.y1;
        if (near) {
          a.x0 = Math.min(a.x0, b.x0); a.y0 = Math.min(a.y0, b.y0);
          a.x1 = Math.max(a.x1, b.x1); a.y1 = Math.max(a.y1, b.y1);
          a.pixels.push(...b.pixels);
          kept.splice(j, 1);
          merged = true;
          break;
        }
      }
    }
  }

  const out = new Uint8Array(hw);
  for (const comp of kept) for (const p of comp.pixels) out[p] = 255;
  return out;
}

// Compute pixel count helper.
function countMask(mask) {
  let c = 0;
  for (let p = 0; p < mask.length; p++) if (mask[p] > 0) c++;
  return c;
}

/**
 * Part 1 mask refinement pipeline:
 * Raw Mask -> Opening -> Closing -> Hole Filling -> Connected Component Filtering -> Component Merge.
 * Produces rawMask, cleanMask, finalMask, and exact coverage statistics.
 */
function refineBinaryMask(rawMask, W, H, box) {
  const bx = Math.max(0, Math.floor(box.x));
  const by = Math.max(0, Math.floor(box.y));
  const bw = Math.min(W - bx, Math.max(1, Math.ceil(box.w)));
  const bh = Math.min(H - by, Math.max(1, Math.ceil(box.h)));
  const rawPixels = countMask(rawMask);

  // Extract ROI sub-mask for ultra-fast morphology (even on 4K frames!).
  const sub = new Uint8Array(bw * bh);
  for (let y = 0; y < bh; y++) {
    for (let x = 0; x < bw; x++) {
      sub[y * bw + x] = rawMask[(by + y) * W + (bx + x)] > 0 ? 255 : 0;
    }
  }

  // Opening (erode -> dilate) removes isolated noise & thin hair strands.
  const opened = morphOp(morphOp(sub, bw, bh, 'erode'), bw, bh, 'dilate');
  // Closing (dilate -> erode) seals broken watermark strokes/gaps.
  const closed = morphOp(morphOp(opened, bw, bh, 'dilate'), bw, bh, 'erode');
  // Connected component filtering removes stray compression blocks / noise / reflections.
  const cleanSub = filterAndMergeComponents(closed, bw, bh);
  // Hole filling seals interior holes inside solid logos.
  let finalSub = fillHoles(cleanSub, bw, bh);

  // Guard: if aggressive opening wiped out a tiny low-opacity mark, retain the raw box mask.
  let finalSubPixels = countMask(finalSub);
  if (finalSubPixels < Math.max(12, Math.floor(bw * bh * 0.03))) {
    finalSub = sub;
    finalSubPixels = countMask(finalSub);
  }

  const cleanMask = new Uint8Array(W * H);
  const finalMask = new Uint8Array(W * H);
  let noiseRemoved = 0;
  for (let y = 0; y < bh; y++) {
    for (let x = 0; x < bw; x++) {
      const idx = (by + y) * W + (bx + x);
      cleanMask[idx] = cleanSub[y * bw + x];
      finalMask[idx] = finalSub[y * bw + x];
      if (rawMask[idx] > 0 && finalMask[idx] === 0) noiseRemoved++;
    }
  }
  const finalPixels = countMask(finalMask);
  const coveragePct = Number(((finalPixels / Math.max(1, bw * bh)) * 100).toFixed(2));
  return { rawMask, cleanMask, finalMask, rawPixels, noiseRemoved, finalPixels, coveragePct };
}

async function saveBinaryMaskPng(mask, W, H, outPath) {
  const buf = Buffer.allocUnsafe(W * H);
  for (let p = 0; p < W * H; p++) buf[p] = mask[p] > 0 ? 255 : 0;
  await sharp(buf, { raw: { width: W, height: H, channels: 1 } }).png().toFile(outPath);
}

// Build a semi-transparent magenta overlay PNG of the final merged detection mask for UI debugging.
async function saveMaskOverlayPng(mask, W, H, outPath) {
  const rgba = Buffer.alloc(W * H * 4);
  for (let p = 0; p < W * H; p++) {
    if (!mask[p]) continue;
    const i = p * 4;
    rgba[i] = 255;
    rgba[i + 1] = 36;
    rgba[i + 2] = 128;
    rgba[i + 3] = 150;
  }
  await sharp(rgba, { raw: { width: W, height: H, channels: 4 } }).png().toFile(outPath);
}

/**
 * Full multi-stage watermark detection:
 * 1. Dedicated 4-corner multi-scale (100%, 200%, 400%) + neighboring-frame scan before AI.
 * 2. Gemini Pass 1 (cached working model).
 * 3. Gemini Pass 2 at higher-resolution zoomed corners when confidence < 95%.
 * 4. Merge all overlapping detections into ONE final bounding box + pixel mask overlay.
 */
async function detectWatermark(job, opts = {}) {
  const { width: W, height: H } = job.meta;
  const dur = Math.max(0.1, job.meta.duration || 1);
  const sampleFractions = [0.08, 0.12, 0.35, 0.39, 0.65, 0.69, 0.88];
  const framePaths = [];
  for (const [i, at] of sampleFractions.entries()) {
    const file = path.join(job.dir, `d${i}.png`);
    await video.snapshot(job.input, Math.min(dur - 0.05, Math.max(0, dur * at)), file);
    framePaths.push(file);
  }

  const sources = [];
  // Step 1: Scan all 4 corners across 100%, 200%, 400% zoom before invoking Gemini.
  const cornerHits = await detectCornersMultiScale(framePaths, W, H, ZOOM_SCALES);
  if (cornerHits.length) {
    sources.push('corner-multiscale');
    console.log(
      `[detect] Corner scan found ${cornerHits.length} candidate(s): ` +
      cornerHits.slice(0, 3).map((h) => `${h.corner} ${h.kind} ${h.w}x${h.h}px (conf=${h.confidence}%, scales=${h.scales.join('/')}x)`).join('; '),
    );
  } else {
    console.log('[detect] Corner scan found no candidates; checking Gemini...');
  }

  // Step 2: Gemini Pass 1 using full frames (cached working model).
  let geminiHit = null;
  let model = null;
  let keyIndex = null;
  const shotBufs = await Promise.all([framePaths[0], framePaths[2], framePaths[6]].map((p) => fs.readFile(p)));
  if (ai.configured()) {
    try {
      const res1 = await ai.detect(shotBufs);
      model = res1.model;
      keyIndex = res1.keyIndex;
      if (res1.box) {
        const b = res1.box;
        geminiHit = {
          x: Math.max(0, Math.floor((b[1] / 1000) * W)),
          y: Math.max(0, Math.floor((b[0] / 1000) * H)),
          w: Math.max(4, Math.ceil(((b[3] - b[1]) / 1000) * W)),
          h: Math.max(4, Math.ceil(((b[2] - b[0]) / 1000) * H)),
          confidence: res1.confidence ?? 85,
          source: 'gemini-pass1',
        };
        sources.push('gemini-pass1');
      }
    } catch (err) {
      console.warn(`[detect] Gemini pass 1 failed (${err.message})`);
    }
  }

  // Step 3: If Gemini confidence < 95%, run a second detection pass at higher zoomed corner resolution.
  if (ai.configured() && (!geminiHit || geminiHit.confidence < GEMINI_PASS2_CONFIDENCE)) {
    try {
      const montage = await buildHighResCornerMontage(framePaths[2], W, H);
      const res2 = await ai.detect([montage.png], { highRes: true });
      model = res2.model || model;
      keyIndex = res2.keyIndex || keyIndex;
      if (res2.box) {
        const mapped = mapMontageBoxToFrame(res2.box, montage);
        if (mapped) {
          const hit2 = {
            ...mapped,
            confidence: res2.confidence ?? 90,
            source: 'gemini-pass2-highres',
          };
          sources.push('gemini-pass2-highres');
          if (!geminiHit || hit2.confidence >= geminiHit.confidence) {
            geminiHit = hit2;
          }
        }
      }
    } catch (err) {
      console.warn(`[detect] Gemini high-res pass 2 skipped (${err.message})`);
    }
  }

  // Step 4: Merge valid detections into one tight final box + pixel mask.
  // Never let noisy textured corner blobs (e.g. waves/clouds) blow up a tight Gemini detection box.
  const boxCenterInside = (inner, outer, pad = 12) => {
    const cx = inner.x + inner.w / 2;
    const cy = inner.y + inner.h / 2;
    return cx >= outer.x - pad && cx <= outer.x + outer.w + pad && cy >= outer.y - pad && cy <= outer.y + outer.h + pad;
  };
  const matchingCornerHits = geminiHit
    ? cornerHits.filter((c) => (
      boxCenterInside(c, geminiHit, 10) &&
      c.w <= Math.max(88, geminiHit.w * 1.45) &&
      c.h <= Math.max(88, geminiHit.h * 1.45)
    ))
    : cornerHits.slice(0, 1);

  if (!geminiHit && !matchingCornerHits.length) {
    return null;
  }

  let finalBox = geminiHit
    ? { x: geminiHit.x, y: geminiHit.y, w: geminiHit.w, h: geminiHit.h }
    : { x: matchingCornerHits[0].x, y: matchingCornerHits[0].y, w: matchingCornerHits[0].w, h: matchingCornerHits[0].h };

  if (!geminiHit) {
    for (const ch of matchingCornerHits) {
      if (boxesOverlapOrClose(finalBox, ch, 12)) {
        finalBox = mergeBoxPair(finalBox, ch);
      }
    }
  } else {
    const maxW = Math.min(W, Math.round(geminiHit.w * 1.35) + 12);
    const maxH = Math.min(H, Math.round(geminiHit.h * 1.35) + 12);
    for (const ch of matchingCornerHits) {
      const candidate = mergeBoxPair(finalBox, ch);
      if (candidate.w <= maxW && candidate.h <= maxH) {
        finalBox = candidate;
      }
    }
  }

  finalBox.x = Math.max(0, Math.floor(finalBox.x));
  finalBox.y = Math.max(0, Math.floor(finalBox.y));
  finalBox.w = Math.min(W - finalBox.x, Math.ceil(finalBox.w));
  finalBox.h = Math.min(H - finalBox.y, Math.ceil(finalBox.h));

  // Combine pixel mask strictly inside finalBox so stray background pixels never leak into the mask.
  const fullMask = new Uint8Array(W * H);
  let maskPixels = 0;
  for (const ch of matchingCornerHits) {
    const { roi, localMask } = ch;
    for (let py = 0; py < roi.h; py++) {
      const fy = roi.y + py;
      if (fy < finalBox.y || fy >= finalBox.y + finalBox.h) continue;
      for (let px = 0; px < roi.w; px++) {
        if (!localMask[py * roi.w + px]) continue;
        const fx = roi.x + px;
        if (fx < finalBox.x || fx >= finalBox.x + finalBox.w) continue;
        const idx = fy * W + fx;
        if (!fullMask[idx]) { fullMask[idx] = 255; maskPixels++; }
      }
    }
  }
  if (maskPixels < MIN_WM_PX * MIN_WM_PX * 0.4) {
    for (let y = finalBox.y; y < finalBox.y + finalBox.h; y++) {
      for (let x = finalBox.x; x < finalBox.x + finalBox.w; x++) {
        const idx = y * W + x;
        if (!fullMask[idx]) { fullMask[idx] = 255; maskPixels++; }
      }
    }
  }

  let confidence = geminiHit ? geminiHit.confidence : (matchingCornerHits[0]?.confidence || 70);
  if (geminiHit && matchingCornerHits.length) {
    confidence = Math.min(99, Math.max(confidence, matchingCornerHits[0].confidence) + 5);
  }

  // Run full Part 1 mask refinement: Opening -> Closing -> Hole Filling -> Component Filter -> Merge.
  const refined = refineBinaryMask(fullMask, W, H, finalBox);
  const rawMaskPath = path.join(job.dir, 'raw_mask.png');
  const cleanMaskPath = path.join(job.dir, 'clean_mask.png');
  const finalMaskPath = path.join(job.dir, 'final_mask.png');
  const maskPath = path.join(job.dir, 'detect_mask.png');
  await Promise.all([
    saveBinaryMaskPng(refined.rawMask, W, H, rawMaskPath),
    saveBinaryMaskPng(refined.cleanMask, W, H, cleanMaskPath),
    saveBinaryMaskPng(refined.finalMask, W, H, finalMaskPath),
    saveMaskOverlayPng(refined.finalMask, W, H, maskPath),
  ]);
  console.log(`Raw Pixels: ${refined.rawPixels}`);
  console.log(`Noise Removed: ${refined.noiseRemoved}`);
  console.log(`Final Pixels: ${refined.finalPixels}`);
  console.log(`Coverage %: ${refined.coveragePct}%`);

  return {
    ...finalBox,
    confidence: Math.round(confidence),
    model: model || 'corner-detector',
    keyIndex,
    sources: [...new Set(sources)],
    cornerKinds: [...new Set(matchingCornerHits.map((c) => c.kind))],
    maskPath,
    rawMaskPath,
    cleanMaskPath,
    finalMaskPath,
    maskPixels: refined.finalPixels,
    maskStats: {
      rawPixels: refined.rawPixels,
      noiseRemoved: refined.noiseRemoved,
      finalPixels: refined.finalPixels,
      coveragePct: refined.coveragePct,
    },
    maskUrl: opts.jobId ? `/api/jobs/${opts.jobId}/mask?t=${Date.now()}` : null,
  };
}

module.exports = {
  detectWatermark,
  detectCornersMultiScale,
  getCornerRois,
  buildHighResCornerMontage,
  refineBinaryMask,
  saveBinaryMaskPng,
  saveMaskOverlayPng,
};
