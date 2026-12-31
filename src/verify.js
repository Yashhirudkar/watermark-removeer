const { distanceFromMask } = require('./mask-dist');

// Shared helper to measure luminance of an RGB pixel index.
const lumAt = (buf, i) => 0.299 * buf[i] + 0.587 * buf[i + 1] + 0.114 * buf[i + 2];

function boxBlur3(buf, w, h, x0, y0, x1, y1) {
  const bw = x1 - x0;
  const bh = y1 - y0;
  const out = new Float32Array(bw * bh * 3);
  for (let sy = 0; sy < bh; sy++) {
    const y = y0 + sy;
    const ya = Math.max(0, y - 1);
    const yb = Math.min(h - 1, y + 1);
    for (let sx = 0; sx < bw; sx++) {
      const x = x0 + sx;
      const xa = Math.max(0, x - 1);
      const xb = Math.min(w - 1, x + 1);
      let sr = 0, sg = 0, sb = 0, cnt = 0;
      for (let yy = ya; yy <= yb; yy++) {
        for (let xx = xa; xx <= xb; xx++) {
          const i = (yy * w + xx) * 3;
          sr += buf[i];
          sg += buf[i + 1];
          sb += buf[i + 2];
          cnt++;
        }
      }
      const si = (sy * bw + sx) * 3;
      out[si] = sr / cnt;
      out[si + 1] = sg / cnt;
      out[si + 2] = sb / cnt;
    }
  }
  return out;
}

function getBounds(maskBin, w, h, pad = 0) {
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
  return {
    x0: Math.max(1, x0 - pad),
    y0: Math.max(1, y0 - pad),
    x1: Math.min(w - 1, x1 + 1 + pad),
    y1: Math.min(h - 1, y1 + 1 + pad),
    count,
  };
}

/**
 * Build the most accurate pixel-level watermark mask possible inside `localBox`
 * using Smart Unblend's alpha mask when translucent, or multi-frame temporal/contrast
 * refinement when opaque/colored.
 */
function buildAccurateWatermarkMask(frames, w, h, localBox, unblendEst = null) {
  const hw = w * h;
  if (unblendEst?.ok && unblendEst.maskBin?.length === hw) {
    const mask = new Uint8Array(unblendEst.maskBin);
    let count = 0;
    for (let p = 0; p < hw; p++) if (mask[p]) count++;
    if (count > 0) return { mask, source: 'unblend-alpha', count };
  }

  const mask = new Uint8Array(hw);
  const bx0 = Math.max(0, Math.floor(localBox.x));
  const by0 = Math.max(0, Math.floor(localBox.y));
  const bx1 = Math.min(w, Math.ceil(localBox.x + localBox.w));
  const by1 = Math.min(h, Math.ceil(localBox.y + localBox.h));
  const bw = bx1 - bx0;
  const bh = by1 - by0;
  if (bw <= 2 || bh <= 2 || !frames?.length) {
    for (let y = by0; y < by1; y++) for (let x = bx0; x < bx1; x++) mask[y * w + x] = 1;
    return { mask, source: 'box-fallback', count: Math.max(0, bw * bh) };
  }

  // Compute temporal median image across sampled frames inside a padded window around the box.
  const px0 = Math.max(0, bx0 - 8);
  const py0 = Math.max(0, by0 - 8);
  const px1 = Math.min(w, bx1 + 8);
  const py1 = Math.min(h, by1 + 8);
  const pw = px1 - px0;
  const ph = py1 - py0;
  const N = frames.length;
  const med = new Float32Array(pw * ph * 3);
  const tempStd = new Float32Array(pw * ph);
  const scratch = new Float32Array(N);

  for (let sy = 0; sy < ph; sy++) {
    const y = py0 + sy;
    for (let sx = 0; sx < pw; sx++) {
      const x = px0 + sx;
      const i = (y * w + x) * 3;
      const si = (sy * pw + sx) * 3;
      let sumVar = 0;
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let k = 0; k < N; k++) {
          const val = frames[k][i + c];
          scratch[k] = val;
          sum += val;
        }
        scratch.sort();
        med[si + c] = scratch[N >> 1];
        if (N >= 3) {
          const mean = sum / N;
          let v = 0;
          for (let k = 0; k < N; k++) {
            const d = frames[k][i + c] - mean;
            v += d * d;
          }
          sumVar += v / N;
        }
      }
      tempStd[sy * pw + sx] = N >= 3 ? Math.sqrt(sumVar / 3) : 0;
    }
  }

  // Interpolate expected clean background from the padded outer border of the median patch.
  const bg = new Float32Array(med);
  for (let sy = 1; sy < ph - 1; sy++) {
    const ty = sy / (ph - 1);
    for (let sx = 1; sx < pw - 1; sx++) {
      const tx = sx / (pw - 1);
      const si = (sy * pw + sx) * 3;
      for (let c = 0; c < 3; c++) {
        bg[si + c] = 0.5 * (
          (1 - tx) * med[sy * pw * 3 + c] + tx * med[(sy * pw + pw - 1) * 3 + c] +
          (1 - ty) * med[sx * 3 + c] + ty * med[((ph - 1) * pw + sx) * 3 + c]
        );
      }
    }
  }
  const iters = Math.min(80, Math.max(30, Math.max(pw, ph)));
  for (let it = 0; it < iters; it++) {
    for (let sy = 1; sy < ph - 1; sy++) {
      for (let sx = 1; sx < pw - 1; sx++) {
        const si = (sy * pw + sx) * 3;
        for (let c = 0; c < 3; c++) {
          bg[si + c] = 0.25 * (bg[si - 3 + c] + bg[si + 3 + c] + bg[si - pw * 3 + c] + bg[si + pw * 3 + c]);
        }
      }
    }
  }

  // Estimate border background variance to set adaptive contrast threshold.
  const borderDiffs = [];
  for (let sy = 0; sy < ph; sy++) {
    for (let sx = 0; sx < pw; sx++) {
      if (sy > 2 && sy < ph - 3 && sx > 2 && sx < pw - 3) continue;
      const si = (sy * pw + sx) * 3;
      const d = (Math.abs(med[si] - bg[si]) + Math.abs(med[si + 1] - bg[si + 1]) + Math.abs(med[si + 2] - bg[si + 2])) / 3;
      borderDiffs.push(d);
    }
  }
  borderDiffs.sort((a, b) => a - b);
  const borderP90 = borderDiffs.length ? borderDiffs[Math.floor(borderDiffs.length * 0.9)] : 5;
  const borderStd = [];
  if (N >= 3) {
    for (let sy = 0; sy < ph; sy++) {
      for (let sx = 0; sx < pw; sx++) {
        if (sy > 2 && sy < ph - 3 && sx > 2 && sx < pw - 3) continue;
        borderStd.push(tempStd[sy * pw + sx]);
      }
    }
    borderStd.sort((a, b) => a - b);
  }
  const bgTempMed = borderStd.length ? borderStd[borderStd.length >> 1] : 0;
  const contrastThresh = Math.max(12, borderP90 * 1.8);

  let count = 0;
  for (let y = by0; y < by1; y++) {
    const sy = y - py0;
    for (let x = bx0; x < bx1; x++) {
      const sx = x - px0;
      const si = (sy * pw + sx) * 3;
      const diff = (Math.abs(med[si] - bg[si]) + Math.abs(med[si + 1] - bg[si + 1]) + Math.abs(med[si + 2] - bg[si + 2])) / 3;
      const isStaticOverlay = bgTempMed > 6 && tempStd[sy * pw + sx] < bgTempMed * 0.55 && diff > 6;
      if (diff >= contrastThresh || isStaticOverlay) {
        mask[y * w + x] = 1;
        count++;
      }
    }
  }

  // Filter isolated 1px speckles and fall back to box if the refined mask is degenerate.
  const boxArea = bw * bh;
  const cov = count / boxArea;
  if (cov < 0.04 || cov > 0.98) {
    mask.fill(0);
    for (let y = by0; y < by1; y++) for (let x = bx0; x < bx1; x++) mask[y * w + x] = 1;
    return { mask, source: 'box-fallback', count: boxArea };
  }

  // Keep pixels with at least one neighbor to eliminate single-pixel noise.
  const clean = new Uint8Array(hw);
  let cleanCount = 0;
  for (let y = by0; y < by1; y++) {
    for (let x = bx0; x < bx1; x++) {
      const p = y * w + x;
      if (!mask[p]) continue;
      let nb = 0;
      for (let dy = -1; dy <= 1; dy++) {
        const yy = y + dy;
        if (yy < 0 || yy >= h) continue;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const xx = x + dx;
          if (xx >= 0 && xx < w && mask[yy * w + xx]) nb++;
        }
      }
      if (nb >= 1) {
        clean[p] = 1;
        cleanCount++;
      }
    }
  }

  if (cleanCount / boxArea < 0.03) {
    mask.fill(0);
    for (let y = by0; y < by1; y++) for (let x = bx0; x < bx1; x++) mask[y * w + x] = 1;
    return { mask, source: 'box-fallback', count: boxArea };
  }

  return { mask: clean, source: N >= 3 ? 'temporal-contrast' : 'contrast', count: cleanCount };
}

/**
 * Comprehensive quality verification comparing processed RGB vs original RGB inside the
 * watermark mask against the clean outer reference ring.
 * Detects: ghosting, blur, texture loss, white patches, and remaining watermark/rim seams.
 */
function verifyFrameQuality(origRgb, procRgb, dist, w, h, opts = {}) {
  const expandPx = opts.expandPx ?? 0;
  const modelRadius = opts.modelRadius ?? 0;
  const ringInner = modelRadius + 1;
  const ringOuter = modelRadius + 8;

  const b = getBoundsFromDist(dist, w, h, ringOuter);
  if (!b) {
    return {
      ok: true,
      needsRefine: false,
      score: 0,
      reasons: [],
      metrics: {},
      damageMask: null,
      damagePixels: 0,
    };
  }

  const { x0, y0, x1, y1 } = b;
  const bw = x1 - x0;
  const bh = y1 - y0;
  const origBlur = boxBlur3(origRgb, w, h, x0, y0, x1, y1);
  const procBlur = boxBlur3(procRgb, w, h, x0, y0, x1, y1);

  let sumR = 0, sumG = 0, sumB = 0, ringN = 0;
  let ringGradSum = 0, ringGradN = 0;
  let seamGradSum = 0, seamGradN = 0;
  let coreGradSum = 0, coreGradN = 0;
  let ringTexSum = 0, coreTexSum = 0;
  const ringLums = [];
  const ringGrads = [];
  const seamGrads = [];

  for (let sy = 0; sy < bh; sy++) {
    const y = y0 + sy;
    if (y < 1 || y >= h - 1) continue;
    for (let sx = 0; sx < bw; sx++) {
      const x = x0 + sx;
      if (x < 1 || x >= w - 1) continue;
      const p = y * w + x;
      const d = dist[p];
      const i = p * 3;
      const si = (sy * bw + sx) * 3;
      const gOut = (
        Math.abs(procRgb[i] - procRgb[i + 3]) +
        Math.abs(procRgb[i + 1] - procRgb[i + 4]) +
        Math.abs(procRgb[i + 2] - procRgb[i + 5]) +
        Math.abs(procRgb[i] - procRgb[i + w * 3]) +
        Math.abs(procRgb[i + 1] - procRgb[i + w * 3 + 1]) +
        Math.abs(procRgb[i + 2] - procRgb[i + w * 3 + 2])
      ) / 6;
      const texOut = (
        Math.abs(procRgb[i] - procBlur[si]) +
        Math.abs(procRgb[i + 1] - procBlur[si + 1]) +
        Math.abs(procRgb[i + 2] - procBlur[si + 2])
      ) / 3;

      if (d > ringInner && d <= ringOuter) {
        sumR += origRgb[i];
        sumG += origRgb[i + 1];
        sumB += origRgb[i + 2];
        ringLums.push(lumAt(origRgb, i));
        ringN++;
        ringGradSum += gOut;
        ringGradN++;
        ringTexSum += texOut;
        ringGrads.push(gOut);
      } else if (d >= Math.max(0, expandPx - 1) && d <= modelRadius + 2) {
        seamGradSum += gOut;
        seamGradN++;
        seamGrads.push(gOut);
      }
      if (d <= Math.max(1, expandPx - 1)) {
        coreGradSum += gOut;
        coreGradN++;
        coreTexSum += texOut;
      }
    }
  }

  ringLums.sort((a, bVal) => a - bVal);
  const ringMeanR = ringN ? sumR / ringN : 128;
  const ringMeanG = ringN ? sumG / ringN : 128;
  const ringMeanB = ringN ? sumB / ringN : 128;
  const ringP90 = ringLums.length ? ringLums[Math.floor(ringLums.length * 0.9)] : 220;
  const ringGrad = ringGradN ? ringGradSum / ringGradN : 0;
  const seamGrad = seamGradN ? seamGradSum / seamGradN : 0;
  const coreGrad = coreGradN ? coreGradSum / coreGradN : 0;
  const ringTex = ringGradN ? ringTexSum / ringGradN : 0;
  const coreTex = coreGradN ? coreTexSum / coreGradN : 0;

  const hotThresh = Math.max(14, ringGrad * 3);
  const ringHotRatio = ringGrads.length ? ringGrads.filter((g) => g > hotThresh).length / ringGrads.length : 0;
  const seamHotRatio = seamGrads.length ? seamGrads.filter((g) => g > hotThresh).length / seamGrads.length : 0;
  const seamHotExcess = Math.max(0, seamHotRatio - ringHotRatio);

  // Build smooth Laplace background field from the untouched outer ring to isolate watermark ghosting and white patches.
  const bgField = new Float32Array(bw * bh * 3);
  const inside = [];
  for (let sy = 0; sy < bh; sy++) {
    const y = y0 + sy;
    for (let sx = 0; sx < bw; sx++) {
      const x = x0 + sx;
      const p = y * w + x;
      const sp = sy * bw + sx;
      const si = sp * 3;
      if (dist[p] > modelRadius) {
        const i = p * 3;
        bgField[si] = origRgb[i];
        bgField[si + 1] = origRgb[i + 1];
        bgField[si + 2] = origRgb[i + 2];
      } else {
        bgField[si] = ringMeanR;
        bgField[si + 1] = ringMeanG;
        bgField[si + 2] = ringMeanB;
        if (sy > 0 && sx > 0 && sy < bh - 1 && sx < bw - 1) inside.push(sp);
      }
    }
  }
  const iters = Math.min(80, Math.max(30, Math.round(modelRadius * 2)));
  for (let it = 0; it < iters; it++) {
    for (const sp of inside) {
      const si = sp * 3;
      for (let c = 0; c < 3; c++) {
        bgField[si + c] = 0.25 * (bgField[si - 3 + c] + bgField[si + 3 + c] + bgField[si - bw * 3 + c] + bgField[si + bw * 3 + c]);
      }
    }
  }

  let origDot = 0, outDot = 0, origNorm = 0, coreN = 0;
  let whitePatchPixels = 0;
  let damagePixels = 0;
  const damageMask = new Uint8Array(w * h);

  for (const sp of inside) {
    const sy = (sp / bw) | 0;
    const sx = sp - sy * bw;
    const y = y0 + sy;
    const x = x0 + sx;
    const p = y * w + x;
    const d = dist[p];
    if (d > Math.max(1, expandPx - 1)) continue;
    const i = p * 3;
    const si = sp * 3;

    const lumOrig = lumAt(origRgb, i);
    const lumProc = lumAt(procRgb, i);
    const lumBg = lumAt(bgField, si);

    let pixelDot = 0;
    let pixelOrigSq = 0;
    for (let c = 0; c < 3; c++) {
      const oDiff = origRgb[i + c] - bgField[si + c];
      const pDiff = procRgb[i + c] - bgField[si + c];
      origDot += oDiff * oDiff;
      outDot += oDiff * pDiff;
      origNorm += Math.abs(oDiff);
      pixelDot += oDiff * pDiff;
      pixelOrigSq += oDiff * oDiff;
      coreN++;
    }

    // White patch detector: detects blown-out white blobs/patches that do not match surroundings.
    const isWhitePatch = (
      ringP90 < 220 &&
      lumProc >= 232 &&
      ((lumProc - lumOrig >= 14) || (lumProc - lumBg >= 35))
    );
    if (isWhitePatch) {
      whitePatchPixels++;
      damageMask[p] = 255;
      damagePixels++;
    } else if (pixelOrigSq > 300 && pixelDot / pixelOrigSq > 0.25) {
      // Mark pixels still retaining original watermark contrast signature.
      const resMag = Math.abs(lumProc - lumBg);
      if (resMag > 10) {
        damageMask[p] = 255;
        damagePixels++;
      }
    }

    // Unused variable guard kept clean via origBlur check below for structural blur.
    void origBlur[si];
  }

  const origContrast = coreN ? origNorm / coreN : 0;
  // When refining an already Smart-Unblended frame, matching the underlying object edge is expected, not ghosting.
  const ghostRatio = (!opts.skipGhostCheck && origDot > 1e-3) ? Math.max(0, outDot / origDot) : 0;
  const ghostResidual = origContrast * ghostRatio;
  const seamExcess = Math.max(0, seamGrad - ringGrad);
  const coreExcess = opts.skipGhostCheck ? 0 : Math.max(0, coreGrad - ringGrad);
  const whitePatchRatio = coreGradN ? whitePatchPixels / coreGradN : 0;
  const hasBlur = ringGrad > 4.0 && coreGrad < ringGrad * 0.35;
  const hasTextureLoss = ringTex > 3.5 && coreTex < ringTex * 0.28;
  const blurPenalty = hasBlur ? (ringGrad - coreGrad) * 0.5 : 0;
  const texPenalty = hasTextureLoss ? (ringTex - coreTex) * 0.5 : 0;

  const reasons = [];
  if (seamExcess > Math.max(5.5, ringGrad * 0.9)) reasons.push('seam');
  if (seamHotExcess > 0.035) reasons.push('rim');
  if (!opts.skipGhostCheck && origContrast > 12 && ghostRatio > 0.22 && ghostResidual > 5.5) reasons.push('ghosting');
  if (!opts.skipGhostCheck && origContrast > 18 && coreExcess > Math.max(6.5, ringGrad * 1.1)) reasons.push('remaining-watermark');
  if (whitePatchPixels >= 12 && whitePatchRatio >= 0.015) reasons.push('white-patch');
  if (hasBlur) reasons.push('blur');
  if (hasTextureLoss) reasons.push('texture-loss');

  const score =
    seamExcess * 1.2 +
    seamHotExcess * 40 +
    ghostResidual * 1.5 +
    coreExcess * 0.6 +
    whitePatchRatio * 80 +
    blurPenalty +
    texPenalty;

  const needsRefine = reasons.length > 0;
  return {
    ok: !needsRefine,
    needsRefine,
    score: Number(score.toFixed(2)),
    reasons,
    metrics: {
      seamExcess: Number(seamExcess.toFixed(2)),
      seamHotExcess: Number(seamHotExcess.toFixed(4)),
      ghostRatio: Number(ghostRatio.toFixed(3)),
      ghostResidual: Number(ghostResidual.toFixed(2)),
      coreExcess: Number(coreExcess.toFixed(2)),
      whitePatchPixels,
      whitePatchRatio: Number(whitePatchRatio.toFixed(4)),
      ringGrad: Number(ringGrad.toFixed(2)),
      coreGrad: Number(coreGrad.toFixed(2)),
      ringTex: Number(ringTex.toFixed(2)),
      coreTex: Number(coreTex.toFixed(2)),
      origContrast: Number(origContrast.toFixed(2)),
    },
    damageMask: damagePixels > 0 ? damageMask : null,
    damagePixels,
  };
}

function getBoundsFromDist(dist, w, h, radius) {
  let x0 = w, y0 = h, x1 = -1, y1 = -1;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      if (dist[row + x] <= radius) {
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
    }
  }
  if (x1 < x0 || y1 < y0) return null;
  return {
    x0: Math.max(0, x0),
    y0: Math.max(0, y0),
    x1: Math.min(w, x1 + 1),
    y1: Math.min(h, y1 + 1),
  };
}

/**
 * Post-Smart-Unblend frame quality verification combining contour-aligned residual checks
 * with white-patch, blur, and texture-loss checks to isolate ONLY damaged regions for LaMa.
 */
function verifyUnblendFrame(rawRgb, cleanedRgb, est, w, h) {
  const hw = w * h;
  const pairs = est?.pairs || [];
  if (!pairs.length) {
    return {
      ok: true,
      hasArtifact: false,
      reasons: [],
      artifactMask: null,
      score: 0,
      edgeResidual: 0,
      residualFraction: 0,
      pixelCount: 0,
    };
  }

  const sign = est.logoVal === 255 ? 1 : -1;
  const artifactMask = new Uint8Array(hw);
  let validPairs = 0;
  let flaggedPairs = 0;
  let alignedSum = 0;
  let absCleanSum = 0;
  let absOrigSum = 0;
  const marked = new Set();

  // Outer clean ring brightness & texture baseline for white-patch / blur / texture-loss checks.
  const ringLums = [];
  let ringGradSum = 0, ringGradN = 0, coreGradSum = 0, coreGradN = 0;
  let ringTexSum = 0, coreTexSum = 0;
  let whitePatchCount = 0;
  const b = getBounds(est.maskBin, w, h, 6);
  const blurPatch = b ? boxBlur3(cleanedRgb, w, h, b.x0, b.y0, b.x1, b.y1) : null;

  if (b && blurPatch) {
    const bw = b.x1 - b.x0;
    for (let y = b.y0 + 1; y < b.y1 - 1; y++) {
      for (let x = b.x0 + 1; x < b.x1 - 1; x++) {
        const p = y * w + x;
        const i = p * 3;
        const si = ((y - b.y0) * bw + (x - b.x0)) * 3;
        const gClean = (
          Math.abs(cleanedRgb[i] - cleanedRgb[i + 3]) +
          Math.abs(cleanedRgb[i + 1] - cleanedRgb[i + 4]) +
          Math.abs(cleanedRgb[i + 2] - cleanedRgb[i + 5]) +
          Math.abs(cleanedRgb[i] - cleanedRgb[i + w * 3]) +
          Math.abs(cleanedRgb[i + 1] - cleanedRgb[i + w * 3 + 1]) +
          Math.abs(cleanedRgb[i + 2] - cleanedRgb[i + w * 3 + 2])
        ) / 6;
        const tex = (
          Math.abs(cleanedRgb[i] - blurPatch[si]) +
          Math.abs(cleanedRgb[i + 1] - blurPatch[si + 1]) +
          Math.abs(cleanedRgb[i + 2] - blurPatch[si + 2])
        ) / 3;
        if (!est.maskBin[p]) {
          ringLums.push(lumAt(rawRgb, i));
          ringGradSum += gClean;
          ringGradN++;
          ringTexSum += tex;
        } else {
          coreGradSum += gClean;
          coreGradN++;
          coreTexSum += tex;
        }
      }
    }
  }
  ringLums.sort((a, bVal) => a - bVal);
  const ringP90 = ringLums.length ? ringLums[Math.floor(ringLums.length * 0.9)] : 220;
  const ringGrad = ringGradN ? ringGradSum / ringGradN : 0;
  const coreGrad = coreGradN ? coreGradSum / coreGradN : 0;
  const ringTex = ringGradN ? ringTexSum / ringGradN : 0;
  const coreTex = coreGradN ? coreTexSum / coreGradN : 0;

  // Detect blown-out white patch artifacts inside the mask (e.g. over-brightening regression).
  if (ringP90 < 220 && est.maskBin) {
    for (let p = 0; p < hw; p++) {
      if (!est.maskBin[p]) continue;
      const i = p * 3;
      const lumClean = lumAt(cleanedRgb, i);
      const lumRaw = lumAt(rawRgb, i);
      if (lumClean >= 232 && (lumClean - lumRaw >= 14 || lumClean - ringP90 >= 38)) {
        whitePatchCount++;
        marked.add(p);
      }
    }
  }

  for (const [pIn, qOut] of pairs) {
    const ip = pIn * 3;
    const iq = qOut * 3;
    let origDiff = 0, cleanDiff = 0, origAbs = 0, cleanAbs = 0;
    for (let c = 0; c < 3; c++) {
      const od = rawRgb[ip + c] - rawRgb[iq + c];
      const cd = cleanedRgb[ip + c] - cleanedRgb[iq + c];
      origDiff += od;
      cleanDiff += cd;
      origAbs += Math.abs(od);
      cleanAbs += Math.abs(cd);
    }
    origDiff /= 3;
    cleanDiff /= 3;
    origAbs /= 3;
    cleanAbs /= 3;

    // Ignore contour pairs straddling a strong background object edge of opposite polarity
    // or a sharp crossing edge where Smart Unblend already removed the watermark cleanly.
    if (sign * origDiff < 8) continue;
    const gIn = (
      Math.abs(cleanedRgb[ip] - cleanedRgb[ip + 3]) +
      Math.abs(cleanedRgb[ip + 1] - cleanedRgb[ip + 4]) +
      Math.abs(cleanedRgb[ip + 2] - cleanedRgb[ip + 5])
    ) / 3;
    if (gIn > 22 && Math.abs(cleanDiff) < Math.abs(origDiff) * 0.45) continue;
    validPairs++;
    const aligned = sign * cleanDiff;
    absOrigSum += origAbs;
    absCleanSum += cleanAbs;
    if (aligned > 0) alignedSum += aligned;

    const ratio = aligned / Math.max(8, sign * origDiff);
    if (aligned > 6.5 && aligned <= sign * origDiff + 10 && ratio > 0.16) {
      flaggedPairs++;
      marked.add(pIn);
    }
  }

  const edgeResidual = validPairs ? alignedSum / validPairs : 0;
  const residualFraction = validPairs ? flaggedPairs / validPairs : 0;
  const reductionAfter = absOrigSum > 1 ? 1 - absCleanSum / absOrigSum : 1;
  const whitePatchRatio = coreGradN ? whitePatchCount / coreGradN : 0;
  const hasWhitePatch = whitePatchCount >= 12 && whitePatchRatio >= 0.015;
  const hasBlur = ringGrad > 4.0 && coreGrad < ringGrad * 0.35;
  const hasTextureLoss = ringTex > 3.5 && coreTex < ringTex * 0.28;
  // Require meaningful unremoved watermark residual before invoking LaMa (avoids blurry smears
  // on crisp frames and busy natural textures like petals/foliage where Smart Unblend already
  // removed the watermark cleanly). White patches, blur, and texture loss always trigger cleanup.
  const hasGhostOrRemaining = validPairs > 0 && reductionAfter < 0.72 && (
    (flaggedPairs >= Math.max(12, Math.round(validPairs * 0.22)) && edgeResidual >= 7.5) ||
    (edgeResidual >= 10.5 && reductionAfter < 0.62) ||
    residualFraction >= 0.42
  );

  const reasons = [];
  if (hasGhostOrRemaining) reasons.push('ghosting/remaining-watermark');
  if (hasWhitePatch) reasons.push('white-patch');
  if (hasBlur) reasons.push('blur');
  if (hasTextureLoss) reasons.push('texture-loss');

  if (!reasons.length) {
    return {
      ok: true,
      hasArtifact: false,
      reasons: [],
      artifactMask: null,
      score: Number(edgeResidual.toFixed(2)),
      edgeResidual: Number(edgeResidual.toFixed(2)),
      residualFraction: Number(residualFraction.toFixed(3)),
      pixelCount: 0,
    };
  }

  // Build artifact mask covering the watermark cleanly when genuinely damaged — never feed a hollow
  // partial contour-ring mask into LaMa (which smears adjacent background colors across sharp edges).
  let pixelCount = 0;
  const isolatedWhitePatch = hasWhitePatch && !hasGhostOrRemaining && !hasBlur && !hasTextureLoss && whitePatchRatio < 0.35;
  if (!isolatedWhitePatch) {
    if (est.maskInside?.length) {
      for (const p of est.maskInside) {
        artifactMask[p] = 255;
        pixelCount++;
      }
    } else {
      for (let p = 0; p < hw; p++) {
        if (est.maskBin[p]) {
          artifactMask[p] = 255;
          pixelCount++;
        }
      }
    }
  } else {
    const spread = 4;
    for (const p of marked) {
      const py = (p / w) | 0;
      const px = p - py * w;
      const y0s = Math.max(0, py - spread);
      const y1s = Math.min(h - 1, py + spread);
      const x0s = Math.max(0, px - spread);
      const x1s = Math.min(w - 1, px + spread);
      for (let yy = y0s; yy <= y1s; yy++) {
        const row = yy * w;
        for (let xx = x0s; xx <= x1s; xx++) {
          const idx = row + xx;
          if (est.maskBin[idx] && !artifactMask[idx]) {
            const dx = xx - px;
            const dy = yy - py;
            if (dx * dx + dy * dy <= spread * spread) {
              artifactMask[idx] = 255;
              pixelCount++;
            }
          }
        }
      }
    }
  }

  return {
    ok: pixelCount === 0,
    hasArtifact: pixelCount > 0,
    reasons,
    artifactMask: pixelCount > 0 ? artifactMask : null,
    score: Number((edgeResidual + whitePatchRatio * 80).toFixed(2)),
    edgeResidual: Number(edgeResidual.toFixed(2)),
    residualFraction: Number(residualFraction.toFixed(3)),
    pixelCount,
  };
}

module.exports = {
  buildAccurateWatermarkMask,
  verifyFrameQuality,
  verifyUnblendFrame,
  distanceFromMask,
};
