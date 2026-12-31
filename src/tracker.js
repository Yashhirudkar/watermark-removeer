const lumAt = (buf, i) => 0.299 * buf[i] + 0.587 * buf[i + 1] + 0.114 * buf[i + 2];
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const clampByte = (v) => (v <= 0 ? 0 : v >= 255 ? 255 : Math.round(v));

function toLuma(rgb, w, h) {
  const out = new Float32Array(w * h);
  for (let p = 0; p < w * h; p++) out[p] = lumAt(rgb, p * 3);
  return out;
}

// Compute strongest corner/gradient keypoints (Shi-Tomasi-like score) inside `box`.
function detectKeypoints(luma, w, h, box, maxPoints = 24) {
  const x0 = Math.max(2, Math.floor(box.x));
  const y0 = Math.max(2, Math.floor(box.y));
  const x1 = Math.min(w - 2, Math.ceil(box.x + box.w));
  const y1 = Math.min(h - 2, Math.ceil(box.y + box.h));
  const scored = [];
  for (let y = y0; y < y1; y += 2) {
    for (let x = x0; x < x1; x += 2) {
      let ixx = 0, iyy = 0, ixy = 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const p = (y + dy) * w + (x + dx);
          const gx = 0.5 * (luma[p + 1] - luma[p - 1]);
          const gy = 0.5 * (luma[p + w] - luma[p - w]);
          ixx += gx * gx;
          iyy += gy * gy;
          ixy += gx * gy;
        }
      }
      const tr = ixx + iyy;
      const det = ixx * iyy - ixy * ixy;
      const disc = Math.sqrt(Math.max(0, tr * tr * 0.25 - det));
      const minEig = tr * 0.5 - disc;
      if (minEig > 25) scored.push({ x, y, score: minEig });
    }
  }
  scored.sort((a, b) => b.score - a.score);
  const picked = [];
  for (const pt of scored) {
    if (picked.every((q) => (pt.x - q.x) ** 2 + (pt.y - q.y) ** 2 >= 9)) {
      picked.push(pt);
      if (picked.length >= maxPoints) break;
    }
  }
  return picked;
}

// Sparse Lucas-Kanade optical flow estimate for a set of feature keypoints.
function trackFeaturesLK(prevLuma, curLuma, w, h, keypoints, win = 4) {
  if (!keypoints.length) return { dx: 0, dy: 0, confidence: 0, tracked: 0 };
  const shiftsX = [];
  const shiftsY = [];

  for (const pt of keypoints) {
    let u = 0, v = 0;
    let valid = true;
    for (let iter = 0; iter < 5; iter++) {
      let sxx = 0, syy = 0, sxy = 0, sxt = 0, syt = 0;
      for (let dy = -win; dy <= win; dy++) {
        const y = Math.round(pt.y + dy);
        const ny = y + v;
        if (y < 1 || y >= h - 1 || ny < 1 || ny >= h - 1) { valid = false; break; }
        for (let dx = -win; dx <= win; dx++) {
          const x = Math.round(pt.x + dx);
          const nx = x + u;
          if (x < 1 || x >= w - 1 || nx < 1 || nx >= w - 1) { valid = false; break; }
          const p = y * w + x;
          const ix = 0.5 * (prevLuma[p + 1] - prevLuma[p - 1]);
          const iy = 0.5 * (prevLuma[p + w] - prevLuma[p - w]);
          const sample = sampleBilinear(curLuma, w, h, nx, ny);
          const it = sample - prevLuma[p];
          sxx += ix * ix;
          syy += iy * iy;
          sxy += ix * iy;
          sxt += ix * it;
          syt += iy * it;
        }
        if (!valid) break;
      }
      if (!valid) break;
      const det = sxx * syy - sxy * sxy;
      if (Math.abs(det) < 1e-3) { valid = false; break; }
      const du = -(syy * sxt - sxy * syt) / det;
      const dv = -(-sxy * sxt + sxx * syt) / det;
      if (!Number.isFinite(du) || !Number.isFinite(dv) || Math.abs(du) > 10 || Math.abs(dv) > 10) {
        valid = false;
        break;
      }
      u += du;
      v += dv;
      if (du * du + dv * dv < 0.01) break;
    }
    if (valid && Math.abs(u) <= 12 && Math.abs(v) <= 12) {
      shiftsX.push(u);
      shiftsY.push(v);
    }
  }

  if (!shiftsX.length) return { dx: 0, dy: 0, confidence: 0, tracked: 0 };
  shiftsX.sort((a, b) => a - b);
  shiftsY.sort((a, b) => a - b);
  const mid = shiftsX.length >> 1;
  return {
    dx: shiftsX[mid],
    dy: shiftsY[mid],
    confidence: Math.min(1, shiftsX.length / Math.max(4, keypoints.length * 0.65)),
    tracked: shiftsX.length,
  };
}

function sampleBilinear(arr, w, h, x, y) {
  const cx = clamp(x, 0, w - 1);
  const cy = clamp(y, 0, h - 1);
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const x1 = Math.min(w - 1, x0 + 1);
  const y1 = Math.min(h - 1, y0 + 1);
  const fx = cx - x0;
  const fy = cy - y0;
  const v00 = arr[y0 * w + x0];
  const v10 = arr[y0 * w + x1];
  const v01 = arr[y1 * w + x0];
  const v11 = arr[y1 * w + x1];
  return (v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy;
}

// Fast normalized cross-correlation (NCC) template matching inside a local search radius.
function matchTemplateNcc(refLuma, curLuma, w, h, box, searchRadius = 6) {
  const bx = Math.max(0, Math.floor(box.x));
  const by = Math.max(0, Math.floor(box.y));
  const bw = Math.min(w - bx, Math.max(6, Math.ceil(box.w)));
  const bh = Math.min(h - by, Math.max(6, Math.ceil(box.h)));
  const step = Math.max(1, Math.floor(Math.max(bw, bh) / 28));

  let refSum = 0, refN = 0;
  for (let y = 0; y < bh; y += step) {
    for (let x = 0; x < bw; x += step) {
      refSum += refLuma[(by + y) * w + (bx + x)];
      refN++;
    }
  }
  if (!refN) return { dx: 0, dy: 0, score: 0 };
  const refMean = refSum / refN;
  let refVar = 0;
  for (let y = 0; y < bh; y += step) {
    for (let x = 0; x < bw; x += step) {
      const d = refLuma[(by + y) * w + (bx + x)] - refMean;
      refVar += d * d;
    }
  }
  if (refVar < 1e-2) return { dx: 0, dy: 0, score: 1 };

  let bestScore = -2;
  let bestDx = 0;
  let bestDy = 0;
  const r = Math.max(1, Math.round(searchRadius));
  for (let dy = -r; dy <= r; dy++) {
    const ty = by + dy;
    if (ty < 0 || ty + bh > h) continue;
    for (let dx = -r; dx <= r; dx++) {
      const tx = bx + dx;
      if (tx < 0 || tx + bw > w) continue;
      let curSum = 0;
      for (let y = 0; y < bh; y += step) {
        const row = (ty + y) * w + tx;
        for (let x = 0; x < bw; x += step) curSum += curLuma[row + x];
      }
      const curMean = curSum / refN;
      let cov = 0, curVar = 0;
      for (let y = 0; y < bh; y += step) {
        const rRow = (by + y) * w + bx;
        const cRow = (ty + y) * w + tx;
        for (let x = 0; x < bw; x += step) {
          const dr = refLuma[rRow + x] - refMean;
          const dc = curLuma[cRow + x] - curMean;
          cov += dr * dc;
          curVar += dc * dc;
        }
      }
      const denom = Math.sqrt(refVar * curVar);
      const ncc = denom > 1e-3 ? cov / denom : 0;
      if (ncc > bestScore) {
        bestScore = ncc;
        bestDx = dx;
        bestDy = dy;
      }
    }
  }

  return { dx: bestDx, dy: bestDy, score: Math.max(0, bestScore) };
}

/**
 * Local motion estimation fusing Sparse Lucas-Kanade Optical Flow + NCC Template Matching.
 */
function estimateLocalFlow(prevRgb, curRgb, w, h, box, searchRadius = 6) {
  const prevLuma = prevRgb instanceof Float32Array ? prevRgb : toLuma(prevRgb, w, h);
  const curLuma = curRgb instanceof Float32Array ? curRgb : toLuma(curRgb, w, h);
  const kps = detectKeypoints(prevLuma, w, h, box, 20);
  const lk = trackFeaturesLK(prevLuma, curLuma, w, h, kps, 4);
  const tm = matchTemplateNcc(prevLuma, curLuma, w, h, box, searchRadius);

  const agree = Math.hypot(lk.dx - tm.dx, lk.dy - tm.dy) <= 2.5;
  let dx, dy, confidence;
  if (lk.tracked >= 4 && agree) {
    dx = 0.6 * lk.dx + 0.4 * tm.dx;
    dy = 0.6 * lk.dy + 0.4 * tm.dy;
    confidence = Math.min(1, 0.5 * lk.confidence + 0.5 * tm.score);
  } else if (tm.score >= 0.55) {
    dx = tm.dx;
    dy = tm.dy;
    confidence = tm.score;
  } else {
    dx = lk.dx;
    dy = lk.dy;
    confidence = Math.max(tm.score, lk.confidence * 0.7);
  }
  return {
    dx: Number(dx.toFixed(2)),
    dy: Number(dy.toFixed(2)),
    confidence: Number(confidence.toFixed(3)),
    flow: lk,
    template: tm,
  };
}

/**
 * Analyze first 20 frames (Optical Flow + Template Matching + Feature Tracking) to decide
 * whether to enable STATIC WATERMARK MODE (movement < 3 pixels).
 */
function analyzeStaticMode(frames, w, h, initBox, opts = {}) {
  const maxFrames = Math.min(frames.length, Number(opts.probeFrames || 20));
  const maxStaticShift = Number(opts.maxStaticShiftPx ?? 3);
  if (maxFrames < 2) {
    return { isStatic: true, maxShiftPx: 0, meanConfidence: 1, trackedFrames: maxFrames, lowConfidenceIndices: [], boxes: [{ ...initBox }] };
  }

  const refLuma = toLuma(frames[0], w, h);
  const refKps = detectKeypoints(refLuma, w, h, initBox, 24);
  let maxShiftPx = 0;
  let confSum = 0;
  const lowConfidenceIndices = [];
  const boxes = [{ ...initBox }];
  let prevLuma = refLuma;
  let curBox = { ...initBox };

  for (let i = 1; i < maxFrames; i++) {
    const curLuma = toLuma(frames[i], w, h);
    const tmRef = matchTemplateNcc(refLuma, curLuma, w, h, initBox, 8);
    const lkStep = trackFeaturesLK(prevLuma, curLuma, w, h, refKps, 4);
    const dispRef = Math.hypot(tmRef.dx, tmRef.dy);
    const disp = tmRef.score >= 0.45 ? dispRef : Math.hypot(lkStep.dx, lkStep.dy);
    const conf = Math.max(tmRef.score, lkStep.confidence * 0.85);
    if (disp > maxShiftPx) maxShiftPx = disp;
    confSum += conf;
    if (conf < 0.45) lowConfidenceIndices.push(i);
    curBox = {
      x: clamp(initBox.x + tmRef.dx, 0, Math.max(0, w - initBox.w)),
      y: clamp(initBox.y + tmRef.dy, 0, Math.max(0, h - initBox.h)),
      w: initBox.w,
      h: initBox.h,
    };
    boxes.push(curBox);
    prevLuma = curLuma;
  }

  const isStatic = maxShiftPx < maxStaticShift;
  return {
    isStatic,
    maxShiftPx: Number(maxShiftPx.toFixed(2)),
    meanConfidence: Number((confSum / Math.max(1, maxFrames - 1)).toFixed(3)),
    trackedFrames: maxFrames,
    lowConfidenceIndices,
    boxes,
  };
}

/**
 * Bilinearly warp a repaired RGB patch by (dx, dy) using the supplied alpha/binary mask,
 * leaving every pixel outside the mask byte-identical to `dstBaseRgb`.
 */
function warpPatchByFlow(srcRepairedRgb, dstBaseRgb, alphaBytes, w, h, dx, dy) {
  const out = Buffer.from(dstBaseRgb);
  let movedPx = 0;
  for (let y = 0; y < h; y++) {
    const sy = y - dy;
    for (let x = 0; x < w; x++) {
      const p = y * w + x;
      const aByte = alphaBytes[p];
      if (aByte <= 0) continue;
      const sx = x - dx;
      if (sx < 0 || sy < 0 || sx >= w - 1 || sy >= h - 1) continue;
      const x0 = Math.floor(sx);
      const y0 = Math.floor(sy);
      const fx = sx - x0;
      const fy = sy - y0;
      const a = aByte / 255;
      const inv = 1 - a;
      const i = p * 3;
      const i00 = (y0 * w + x0) * 3;
      const i10 = (y0 * w + x0 + 1) * 3;
      const i01 = ((y0 + 1) * w + x0) * 3;
      const i11 = ((y0 + 1) * w + x0 + 1) * 3;
      for (let c = 0; c < 3; c++) {
        const wv =
          (srcRepairedRgb[i00 + c] * (1 - fx) + srcRepairedRgb[i10 + c] * fx) * (1 - fy) +
          (srcRepairedRgb[i01 + c] * (1 - fx) + srcRepairedRgb[i11 + c] * fx) * fy;
        out[i + c] = aByte >= 255 ? clampByte(wv) : clampByte(out[i + c] * inv + wv * a);
      }
      movedPx++;
    }
  }
  return { rgb: out, movedPx };
}

/**
 * Measure outer-ring mismatch between a keyframe patch and candidate frame around `box`
 * to confirm optical flow propagation stays seamless and never smears sharp moving edges.
 */
function canReuseKeyframePatch(anchorRgb, candRgb, w, h, box, dx = 0, dy = 0, opts = {}) {
  const ring = Number(opts.ring || 10);
  const maxMeanDiff = Number(opts.maxMeanDiff ?? 5.5);
  const maxP90Diff = Number(opts.maxP90Diff ?? 14);
  const x0 = Math.max(0, Math.floor(box.x0 - ring));
  const y0 = Math.max(0, Math.floor(box.y0 - ring));
  const x1 = Math.min(w, Math.ceil(box.x1 + ring));
  const y1 = Math.min(h, Math.ceil(box.y1 + ring));
  const diffs = [];
  let sum = 0;

  for (let y = y0; y < y1; y += 2) {
    const sy = Math.round(y - dy);
    if (sy < 0 || sy >= h) continue;
    for (let x = x0; x < x1; x += 2) {
      if (x >= box.x0 && x < box.x1 && y >= box.y0 && y < box.y1) continue;
      const sx = Math.round(x - dx);
      if (sx < 0 || sx >= w) continue;
      const ai = (sy * w + sx) * 3;
      const ci = (y * w + x) * 3;
      const d = (
        Math.abs(anchorRgb[ai] - candRgb[ci]) +
        Math.abs(anchorRgb[ai + 1] - candRgb[ci + 1]) +
        Math.abs(anchorRgb[ai + 2] - candRgb[ci + 2])
      ) / 3;
      sum += d;
      diffs.push(d);
    }
  }
  if (!diffs.length) return { ok: false, mean: 99, p90: 99 };
  diffs.sort((a, b) => a - b);
  const mean = sum / diffs.length;
  const p90 = diffs[Math.floor(diffs.length * 0.9)];
  return {
    ok: mean <= maxMeanDiff && p90 <= maxP90Diff,
    mean: Number(mean.toFixed(2)),
    p90: Number(p90.toFixed(2)),
  };
}

module.exports = {
  toLuma,
  detectKeypoints,
  trackFeaturesLK,
  matchTemplateNcc,
  estimateLocalFlow,
  analyzeStaticMode,
  warpPatchByFlow,
  canReuseKeyframePatch,
};
