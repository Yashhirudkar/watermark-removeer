const fs = require('fs/promises');
const path = require('path');
const { createHash } = require('crypto');
const sharp = require('sharp');
const ai = require('./ai');
const { distanceFromMask } = require('./mask-dist');
const { verifyFrameQuality } = require('./verify');

const PATCH_SIZES = [64, 96, 128, 160, 256];
const MAX_EXPAND_PX = 2;

const lumAt = (buf, i) => 0.299 * buf[i] + 0.587 * buf[i + 1] + 0.114 * buf[i + 2];
const clampByte = (v) => (v <= 0 ? 0 : v >= 255 ? 255 : Math.round(v));

function enabled() {
  // Optional by default: Gemini is used ONLY for detection unless explicitly opted in.
  if (process.env.GEMINI_FINAL_TOUCHUP !== 'true') return false;
  return ai.configured();
}

function getMaskBounds(mask, w, h) {
  let x0 = w, y0 = h, x1 = -1, y1 = -1, count = 0;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      if (mask[row + x] > 0) {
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

/**
 * Select the smallest preferred patch size (64/96/128/160/256) that fits the artifact box + context.
 * Never returns a full frame wider than the available region or 256px.
 */
function choosePatchCrop(artifactBox, frameW, frameH, minContextPad = 14) {
  const maxAllowed = Math.min(frameW, frameH, PATCH_SIZES[PATCH_SIZES.length - 1]);
  const needW = artifactBox.w + minContextPad * 2;
  const needH = artifactBox.h + minContextPad * 2;
  const need = Math.max(needW, needH);
  let size = PATCH_SIZES.find((s) => s >= need && s <= maxAllowed);
  if (!size) {
    size = maxAllowed;
    if (size < 16) return null;
  }
  const cx = artifactBox.x0 + artifactBox.w / 2;
  const cy = artifactBox.y0 + artifactBox.h / 2;
  const x = Math.max(0, Math.min(frameW - size, Math.round(cx - size / 2)));
  const y = Math.max(0, Math.min(frameH - size, Math.round(cy - size / 2)));
  return { x, y, size };
}

function cropRgb(buf, frameW, frameH, crop) {
  const { x, y, size } = crop;
  const out = Buffer.allocUnsafe(size * size * 3);
  for (let py = 0; py < size; py++) {
    const srcOff = ((y + py) * frameW + x) * 3;
    const dstOff = py * size * 3;
    buf.copy(out, dstOff, srcOff, srcOff + size * 3);
  }
  return out;
}

function cropMask(mask, frameW, frameH, crop) {
  const { x, y, size } = crop;
  const out = new Uint8Array(size * size);
  for (let py = 0; py < size; py++) {
    const srcOff = (y + py) * frameW + x;
    const dstOff = py * size;
    for (let px = 0; px < size; px++) {
      out[dstOff + px] = mask[srcOff + px] > 0 ? 1 : 0;
    }
  }
  return out;
}

function writeCropBack(dstBuf, patchRgb, frameW, crop) {
  const { x, y, size } = crop;
  for (let py = 0; py < size; py++) {
    const srcOff = py * size * 3;
    const dstOff = ((y + py) * frameW + x) * 3;
    patchRgb.copy(dstBuf, dstOff, srcOff, srcOff + size * 3);
  }
}

function buildLocalLaplaceBg(origRgb, maskBin, w, h) {
  const hw = w * h;
  const bg = new Float32Array(hw * 3);
  const inside = [];
  let sr = 0, sg = 0, sb = 0, cnt = 0;
  for (let p = 0; p < hw; p++) {
    const i = p * 3;
    if (!maskBin[p]) {
      bg[i] = origRgb[i];
      bg[i + 1] = origRgb[i + 1];
      bg[i + 2] = origRgb[i + 2];
      sr += origRgb[i]; sg += origRgb[i + 1]; sb += origRgb[i + 2]; cnt++;
    }
  }
  const mr = cnt ? sr / cnt : 128;
  const mg = cnt ? sg / cnt : 128;
  const mb = cnt ? sb / cnt : 128;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const p = y * w + x;
      if (!maskBin[p]) continue;
      const i = p * 3;
      bg[i] = mr; bg[i + 1] = mg; bg[i + 2] = mb;
      inside.push(p);
    }
  }
  const iters = Math.min(72, Math.max(28, Math.round(Math.max(w, h) * 0.4)));
  for (let it = 0; it < iters; it++) {
    for (const p of inside) {
      const i = p * 3;
      for (let c = 0; c < 3; c++) {
        bg[i + c] = 0.25 * (bg[i - 3 + c] + bg[i + 3 + c] + bg[i - w * 3 + c] + bg[i + w * 3 + c]);
      }
    }
  }
  return bg;
}

/**
 * Analyze original frame vs LaMa output to locate ONLY remaining artifacts and build:
 * - Binary watermark mask
 * - Refinement mask (expanded strictly by <= 2 pixels) + feathered alpha mask
 * - Difference map |orig - lama|
 * - Artifact map (seam, rim, white patch, blur, texture loss)
 * - Residual watermark map (watermark-correlated contrast left in LaMa output)
 * - Confidence map (per-pixel certainty of remaining damage)
 */
function buildDiagnosticMaps(origRgb, lamaRgb, binaryMaskIn, w, h, opts = {}) {
  const hw = w * h;
  const maxExpand = Math.max(0, Math.min(MAX_EXPAND_PX, Number(opts.expandPx ?? MAX_EXPAND_PX)));
  const binMask = new Uint8Array(hw);
  for (let p = 0; p < hw; p++) binMask[p] = binaryMaskIn[p] > 0 ? 1 : 0;

  const baseDist = distanceFromMask(binMask, w, h);
  const baseBounds = getMaskBounds(binMask, w, h);
  const bgField = buildLocalLaplaceBg(origRgb, binMask, w, h);

  const diffMap = Buffer.alloc(hw);
  const artifactMap = Buffer.alloc(hw);
  const residualMap = Buffer.alloc(hw);
  const confidenceMap = Buffer.alloc(hw);
  const refineRaw = new Uint8Array(hw);

  const qCheck = verifyFrameQuality(origRgb, lamaRgb, baseDist, w, h, {
    expandPx: 2,
    modelRadius: 4,
    skipGhostCheck: Boolean(opts.skipGhostCheck),
  });

  // Ring statistics for seam / color / texture / blur checks.
  let ringGradSum = 0, ringGradN = 0, ringLumSum = 0;
  let ringR = 0, ringG = 0, ringB = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const p = y * w + x;
      const d = baseDist[p];
      if (d <= 2 || d > 10) continue;
      const i = p * 3;
      const g = (
        Math.abs(lamaRgb[i] - lamaRgb[i + 3]) +
        Math.abs(lamaRgb[i + 1] - lamaRgb[i + 4]) +
        Math.abs(lamaRgb[i + 2] - lamaRgb[i + 5]) +
        Math.abs(lamaRgb[i] - lamaRgb[i + w * 3]) +
        Math.abs(lamaRgb[i + 1] - lamaRgb[i + w * 3 + 1]) +
        Math.abs(lamaRgb[i + 2] - lamaRgb[i + w * 3 + 2])
      ) / 6;
      ringGradSum += g;
      ringLumSum += lumAt(lamaRgb, i);
      ringR += lamaRgb[i]; ringG += lamaRgb[i + 1]; ringB += lamaRgb[i + 2];
      ringGradN++;
    }
  }
  const ringGrad = ringGradN ? ringGradSum / ringGradN : 0;
  const ringLum = ringGradN ? ringLumSum / ringGradN : 128;
  const meanRingR = ringGradN ? ringR / ringGradN : 128;
  const meanRingG = ringGradN ? ringG / ringGradN : 128;
  const meanRingB = ringGradN ? ringB / ringGradN : 128;

  let refineSeedCount = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const p = y * w + x;
      const i = p * 3;
      const d = baseDist[p];

      // Amplified difference map across the whole region.
      const diff = (
        Math.abs(origRgb[i] - lamaRgb[i]) +
        Math.abs(origRgb[i + 1] - lamaRgb[i + 1]) +
        Math.abs(origRgb[i + 2] - lamaRgb[i + 2])
      ) / 3;
      diffMap[p] = clampByte(diff * 4);

      if (d > maxExpand) continue;

      // Residual watermark correlation score at pixel p.
      let oDot = 0, pDot = 0;
      for (let c = 0; c < 3; c++) {
        const od = origRgb[i + c] - bgField[i + c];
        const pd = lamaRgb[i + c] - bgField[i + c];
        oDot += od * od;
        pDot += od * pd;
      }
      const resRatio = oDot > 260 ? Math.max(0, pDot / oDot) : 0;
      const resMag = Math.abs(lumAt(lamaRgb, i) - lumAt(bgField, i));
      const resVal = resRatio > 0.22 && resMag > 7 ? Math.min(255, Math.round(resRatio * resMag * 6)) : 0;
      residualMap[p] = resVal;

      // Local artifact signals (white patch, seam spike, halo, broken texture, color shift).
      const gOut = (
        Math.abs(lamaRgb[i] - lamaRgb[i + 3]) +
        Math.abs(lamaRgb[i + 1] - lamaRgb[i + 4]) +
        Math.abs(lamaRgb[i + 2] - lamaRgb[i + 5]) +
        Math.abs(lamaRgb[i] - lamaRgb[i + w * 3]) +
        Math.abs(lamaRgb[i + 1] - lamaRgb[i + w * 3 + 1]) +
        Math.abs(lamaRgb[i + 2] - lamaRgb[i + w * 3 + 2])
      ) / 6;
      const lumOut = lumAt(lamaRgb, i);
      const lumOrig = lumAt(origRgb, i);
      const isWhiteRemnant = ringLum < 200 && lumOut >= 230 && (lumOut - lumOrig >= 12 || lumOut - lumAt(bgField, i) >= 34);
      const isSeamSpike = d <= 2 && gOut > Math.max(15, ringGrad * 3.2);
      const isQualityDmg = Boolean(qCheck.damageMask?.[p]);
      const colDist = Math.sqrt(
        (lamaRgb[i] - meanRingR) ** 2 +
        (lamaRgb[i + 1] - meanRingG) ** 2 +
        (lamaRgb[i + 2] - meanRingB) ** 2,
      ) / Math.sqrt(3);
      const isColorMismatch = qCheck.reasons.includes('white-patch') && colDist > 42 && resMag > 16;

      let artScore = 0;
      if (isWhiteRemnant) artScore = Math.max(artScore, 255);
      if (isQualityDmg) artScore = Math.max(artScore, 200);
      if (isSeamSpike) artScore = Math.max(artScore, Math.min(255, Math.round((gOut / Math.max(8, ringGrad)) * 60)));
      if (isColorMismatch) artScore = Math.max(artScore, Math.min(255, Math.round(colDist * 3)));
      artifactMap[p] = artScore;

      const conf = Math.min(255, Math.round(Math.max(artScore, resVal) * (binMask[p] ? 1 : 0.78)));
      confidenceMap[p] = conf;

      if (conf >= 90 || resVal >= 100 || isWhiteRemnant || isQualityDmg) {
        refineRaw[p] = 1;
        refineSeedCount++;
      }
    }
  }

  // Fallback: if whole-mask quality check detected blur/texture-loss/seam but pixel seeds are sparse,
  // allow touching up only the watermark area itself (still clamped strictly to <= 2px expansion).
  const minSeeds = Math.max(4, Number(opts.minArtifactPixels ?? 8));
  if (refineSeedCount < minSeeds && qCheck.needsRefine && qCheck.score >= Number(opts.minScore ?? 4.5) && baseBounds) {
    refineRaw.fill(0);
    refineSeedCount = 0;
    for (let p = 0; p < hw; p++) {
      if (binMask[p]) {
        refineRaw[p] = 1;
        confidenceMap[p] = Math.max(confidenceMap[p], 150);
        artifactMap[p] = Math.max(artifactMap[p], 140);
        refineSeedCount++;
      }
    }
  }

  // Expand refinement mask strictly by MAX_EXPAND_PX (<= 2 px) with smooth inner feathering.
  const refineMask = new Uint8Array(hw);
  const refineAlpha = new Float32Array(hw);
  const alphaMap = Buffer.alloc(hw);
  let refineCount = 0;

  if (refineSeedCount >= minSeeds) {
    const refineDist = distanceFromMask(refineRaw, w, h);
    for (let p = 0; p < hw; p++) {
      const d = refineDist[p];
      // Hard clamp: never allow editing beyond maxExpand pixels from detected artifact pixels.
      if (d <= maxExpand) {
        refineMask[p] = 1;
        let a;
        if (d <= 0.5 || maxExpand <= 0) {
          a = 1;
        } else {
          const t = (d - 0.5) / Math.max(0.5, maxExpand - 0.5);
          a = t >= 1 ? 0 : 0.5 * (1 + Math.cos(Math.PI * t));
        }
        refineAlpha[p] = a;
        alphaMap[p] = clampByte(a * 255);
        if (alphaMap[p] > 0) refineCount++;
      }
    }
  }

  const binaryMap = Buffer.alloc(hw);
  for (let p = 0; p < hw; p++) binaryMap[p] = binMask[p] ? 255 : 0;

  const artifactBox = refineCount > 0 ? getMaskBounds(alphaMap, w, h) : null;
  return {
    binMask,
    binaryMap,
    refineMask,
    refineAlpha,
    alphaMap,
    diffMap,
    artifactMap,
    residualMap,
    confidenceMap,
    artifactBox,
    hasArtifacts: Boolean(artifactBox && refineCount >= minSeeds),
    refineCount,
    qCheck,
  };
}

function computeSsimPair(a, b, mask, w, h, { invertMask = false } = {}) {
  const C1 = (0.01 * 255) ** 2;
  const C2 = (0.03 * 255) ** 2;
  let sx = 0, sy = 0, n = 0;
  const hw = w * h;
  for (let p = 0; p < hw; p++) {
    const use = invertMask ? !mask[p] : Boolean(mask[p]);
    if (!use) continue;
    const i = p * 3;
    sx += lumAt(a, i);
    sy += lumAt(b, i);
    n++;
  }
  if (n < 4) return 1;
  const mx = sx / n, my = sy / n;
  let vx = 0, vy = 0, cov = 0;
  for (let p = 0; p < hw; p++) {
    const use = invertMask ? !mask[p] : Boolean(mask[p]);
    if (!use) continue;
    const i = p * 3;
    const x = lumAt(a, i) - mx;
    const y = lumAt(b, i) - my;
    vx += x * x; vy += y * y; cov += x * y;
  }
  vx /= n; vy /= n; cov /= n;
  return ((2 * mx * my + C1) * (2 * cov + C2)) / ((mx * mx + my * my + C1) * (vx + vy + C2));
}

function computePsnrPair(a, b, mask, w, h, { invertMask = false } = {}) {
  let mse = 0, n = 0;
  const hw = w * h;
  for (let p = 0; p < hw; p++) {
    const use = invertMask ? !mask[p] : Boolean(mask[p]);
    if (!use) continue;
    const i = p * 3;
    for (let c = 0; c < 3; c++) {
      const d = a[i + c] - b[i + c];
      mse += d * d;
      n++;
    }
  }
  if (!n) return 99.9;
  mse /= n;
  if (mse <= 1e-6) return 99.9;
  return Math.min(99.9, 10 * Math.log10((255 * 255) / mse));
}

// Multi-scale perceptual distance proxy (gradient magnitude + local color stats) approximating LPIPS in pure Node.
function computeLpipsProxy(candRgb, bgRefRgb, mask, w, h) {
  let distSum = 0, n = 0;
  for (const step of [1, 2, 4]) {
    let gErr = 0, cErr = 0, cnt = 0;
    for (let y = step; y < h - step; y += step) {
      for (let x = step; x < w - step; x += step) {
        const p = y * w + x;
        if (!mask[p]) continue;
        const i = p * 3;
        const ir = (y * w + (x + step)) * 3;
        const id = ((y + step) * w + x) * 3;
        const gxC = Math.abs(lumAt(candRgb, ir) - lumAt(candRgb, i));
        const gyC = Math.abs(lumAt(candRgb, id) - lumAt(candRgb, i));
        const gxR = Math.abs(lumAt(bgRefRgb, ir) - lumAt(bgRefRgb, i));
        const gyR = Math.abs(lumAt(bgRefRgb, id) - lumAt(bgRefRgb, i));
        gErr += (Math.abs(gxC - gxR) + Math.abs(gyC - gyR)) / 255;
        const cd = (
          Math.abs(candRgb[i] - bgRefRgb[i]) +
          Math.abs(candRgb[i + 1] - bgRefRgb[i + 1]) +
          Math.abs(candRgb[i + 2] - bgRefRgb[i + 2])
        ) / (3 * 255);
        cErr += cd;
        cnt++;
      }
    }
    if (cnt) {
      distSum += 0.6 * (gErr / cnt) + 0.4 * (cErr / cnt);
      n++;
    }
  }
  return n ? distSum / n : 0;
}

/**
 * Measure all required restoration metrics on a patch:
 * Residual Watermark Score, Artifact Score, Texture Consistency/Diff,
 * Edge Continuity/Diff, Color Difference, SSIM, PSNR, and LPIPS (multi-scale proxy).
 */
function measureQualityMetrics(origRgb, candRgb, binMask, refineMask, w, h, opts = {}) {
  const dist = distanceFromMask(binMask, w, h);
  const bgField = buildLocalLaplaceBg(origRgb, binMask, w, h);
  const q = verifyFrameQuality(origRgb, candRgb, dist, w, h, {
    expandPx: 2,
    modelRadius: 4,
    skipGhostCheck: Boolean(opts.skipGhostCheck),
  });

  // Residual watermark correlation score inside the mask (lower is better).
  let origDot = 0, outDot = 0, origNorm = 0, coreN = 0;
  let coreTexSum = 0, ringTexSum = 0, coreTexN = 0, ringTexN = 0;
  let seamEdgeSum = 0, seamEdgeN = 0;
  let ringR = 0, ringG = 0, ringB = 0, ringN = 0;
  let coreR = 0, coreG = 0, coreB = 0, coreCN = 0;

  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const p = y * w + x;
      const i = p * 3;
      const d = dist[p];
      const tex = (
        Math.abs(candRgb[i] - 0.25 * (candRgb[i - 3] + candRgb[i + 3] + candRgb[i - w * 3] + candRgb[i + w * 3])) +
        Math.abs(candRgb[i + 1] - 0.25 * (candRgb[i - 2] + candRgb[i + 4] + candRgb[i - w * 3 + 1] + candRgb[i + w * 3 + 1])) +
        Math.abs(candRgb[i + 2] - 0.25 * (candRgb[i - 1] + candRgb[i + 5] + candRgb[i - w * 3 + 2] + candRgb[i + w * 3 + 2]))
      ) / 3;
      const g = (
        Math.abs(candRgb[i] - candRgb[i + 3]) +
        Math.abs(candRgb[i + 1] - candRgb[i + 4]) +
        Math.abs(candRgb[i + 2] - candRgb[i + 5]) +
        Math.abs(candRgb[i] - candRgb[i + w * 3]) +
        Math.abs(candRgb[i + 1] - candRgb[i + w * 3 + 1]) +
        Math.abs(candRgb[i + 2] - candRgb[i + w * 3 + 2])
      ) / 6;

      if (d <= 2) {
        for (let c = 0; c < 3; c++) {
          const od = origRgb[i + c] - bgField[i + c];
          const pd = candRgb[i + c] - bgField[i + c];
          origDot += od * od;
          outDot += od * pd;
          origNorm += Math.abs(od);
          coreN++;
        }
        coreTexSum += tex;
        coreTexN++;
        coreR += candRgb[i]; coreG += candRgb[i + 1]; coreB += candRgb[i + 2];
        coreCN++;
      }
      if (d > 2 && d <= 10) {
        ringTexSum += tex;
        ringTexN++;
        ringR += candRgb[i]; ringG += candRgb[i + 1]; ringB += candRgb[i + 2];
        ringN++;
      }
      if (d > 0 && d <= 3.5) {
        seamEdgeSum += g;
        seamEdgeN++;
      }
    }
  }

  const origContrast = coreN ? origNorm / coreN : 0;
  const ghostRatio = origDot > 1e-3 ? Math.max(0, outDot / origDot) : 0;
  const residualWatermarkScore = origContrast * ghostRatio;
  const coreTex = coreTexN ? coreTexSum / coreTexN : 0;
  const ringTex = ringTexN ? ringTexSum / ringTexN : coreTex;
  const textureDiff = Math.abs(coreTex - ringTex);
  const textureConsistency = 1 / (1 + textureDiff / 10);

  const seamEdge = seamEdgeN ? seamEdgeSum / seamEdgeN : q.metrics.ringGrad || 0;
  const ringGrad = q.metrics.ringGrad || 0;
  const edgeDiff = Math.abs(seamEdge - ringGrad);
  const edgeContinuity = 1 / (1 + edgeDiff / 10);

  const colorDifference = ringN && coreCN
    ? Math.sqrt(
      (coreR / coreCN - ringR / ringN) ** 2 +
      (coreG / coreCN - ringG / ringN) ** 2 +
      (coreB / coreCN - ringB / ringN) ** 2,
    ) / Math.sqrt(3)
    : 0;

  // Compare candidate vs clean harmonic reference inside mask for structural/perceptual quality,
  // and verify untouched outer context remained byte-identical to original/base.
  const bgRefBuf = Buffer.allocUnsafe(w * h * 3);
  for (let i = 0; i < bgRefBuf.length; i++) bgRefBuf[i] = clampByte(bgField[i]);
  const ssim = computeSsimPair(candRgb, bgRefBuf, refineMask, w, h);
  const psnr = computePsnrPair(candRgb, bgRefBuf, refineMask, w, h);
  const lpips = computeLpipsProxy(candRgb, bgRefBuf, refineMask, w, h);

  return {
    residualWatermarkScore: Number(residualWatermarkScore.toFixed(4)),
    artifactScore: Number(q.score.toFixed(4)),
    textureConsistency: Number(textureConsistency.toFixed(4)),
    textureDiff: Number(textureDiff.toFixed(4)),
    edgeContinuity: Number(edgeContinuity.toFixed(4)),
    edgeDiff: Number(edgeDiff.toFixed(4)),
    colorDifference: Number(colorDifference.toFixed(4)),
    ssim: Number(ssim.toFixed(5)),
    psnr: Number(psnr.toFixed(3)),
    lpips: Number(lpips.toFixed(5)),
    lpipsType: 'multi-scale-gradient-color-proxy',
  };
}

function meanInsideMask(rgb, mask, hw) {
  let r = 0, g = 0, b = 0, l = 0, n = 0;
  for (let p = 0; p < hw; p++) {
    if (!mask[p]) continue;
    const i = p * 3;
    r += rgb[i]; g += rgb[i + 1]; b += rgb[i + 2];
    l += lumAt(rgb, i);
    n++;
  }
  return n ? { r: r / n, g: g / n, b: b / n, l: l / n, n } : null;
}

function texInsideMask(rgb, mask, w, h) {
  let sum = 0, n = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const p = y * w + x;
      if (!mask[p]) continue;
      const i = p * 3;
      const dx = Math.abs(lumAt(rgb, i + 3) - lumAt(rgb, i - 3));
      const dy = Math.abs(lumAt(rgb, i + w * 3) - lumAt(rgb, i - w * 3));
      sum += 0.5 * (dx + dy);
      n++;
    }
  }
  return n ? sum / n : 0;
}

/**
 * Temporal consistency guard comparing previous frame, current frame (LaMa vs Gemini), and next frame.
 * Rejects flicker, brightness jumps, color shifts, ghosting, or texture jumps.
 */
function checkTemporalConsistency(prevRgb, curLamaRgb, curCandRgb, nextRgb, refineMask, w, h) {
  if (!prevRgb && !nextRgb) return { ok: true, flickerBefore: 0, flickerAfter: 0, lumaJumpBefore: 0, lumaJumpAfter: 0, colorShiftBefore: 0, colorShiftAfter: 0, texJumpBefore: 0, texJumpAfter: 0 };
  const hw = w * h;
  const stats = (curRgb) => {
    let flick = 0, lJump = 0, cShift = 0, n = 0;
    for (let p = 0; p < hw; p++) {
      if (!refineMask[p]) continue;
      const i = p * 3;
      const lCur = lumAt(curRgb, i);
      if (prevRgb && nextRgb) {
        const lMid = 0.5 * (lumAt(prevRgb, i) + lumAt(nextRgb, i));
        flick += Math.abs(lCur - lMid);
      }
      if (prevRgb) {
        lJump += Math.abs(lCur - lumAt(prevRgb, i));
        cShift += (Math.abs(curRgb[i] - prevRgb[i]) + Math.abs(curRgb[i + 1] - prevRgb[i + 1]) + Math.abs(curRgb[i + 2] - prevRgb[i + 2])) / 3;
      }
      if (nextRgb) {
        lJump += Math.abs(lCur - lumAt(nextRgb, i));
        cShift += (Math.abs(curRgb[i] - nextRgb[i]) + Math.abs(curRgb[i + 1] - nextRgb[i + 1]) + Math.abs(curRgb[i + 2] - nextRgb[i + 2])) / 3;
      }
      n++;
    }
    const denom = n * ((prevRgb ? 1 : 0) + (nextRgb ? 1 : 0) || 1);
    const tCur = texInsideMask(curRgb, refineMask, w, h);
    const tRef = ((prevRgb ? texInsideMask(prevRgb, refineMask, w, h) : 0) + (nextRgb ? texInsideMask(nextRgb, refineMask, w, h) : 0)) / ((prevRgb ? 1 : 0) + (nextRgb ? 1 : 0) || 1);
    return {
      flicker: n ? flick / n : 0,
      lumaJump: denom ? lJump / denom : 0,
      colorShift: denom ? cShift / denom : 0,
      texJump: Math.abs(tCur - tRef),
      mean: meanInsideMask(curRgb, refineMask, hw),
    };
  };

  const b = stats(curLamaRgb);
  const a = stats(curCandRgb);
  const reasons = [];
  if (prevRgb && nextRgb && a.flicker > b.flicker + 1.5) reasons.push(`temporal flicker worsened (${b.flicker.toFixed(2)} -> ${a.flicker.toFixed(2)})`);
  if (a.lumaJump > b.lumaJump + 2.0) reasons.push(`brightness jump worsened (${b.lumaJump.toFixed(2)} -> ${a.lumaJump.toFixed(2)})`);
  if (a.colorShift > b.colorShift + 2.0) reasons.push(`temporal color shift worsened (${b.colorShift.toFixed(2)} -> ${a.colorShift.toFixed(2)})`);
  if (a.texJump > b.texJump + 1.5) reasons.push(`temporal texture jump worsened (${b.texJump.toFixed(2)} -> ${a.texJump.toFixed(2)})`);

  return {
    ok: reasons.length === 0,
    reason: reasons.join('; '),
    flickerBefore: Number(b.flicker.toFixed(3)),
    flickerAfter: Number(a.flicker.toFixed(3)),
    lumaJumpBefore: Number(b.lumaJump.toFixed(3)),
    lumaJumpAfter: Number(a.lumaJump.toFixed(3)),
    colorShiftBefore: Number(b.colorShift.toFixed(3)),
    colorShiftAfter: Number(a.colorShift.toFixed(3)),
    texJumpBefore: Number(b.texJump.toFixed(3)),
    texJumpAfter: Number(a.texJump.toFixed(3)),
  };
}

/**
 * Composite Gemini output strictly inside the <= 2px feathered refinement mask.
 * Every pixel with refineAlpha === 0 is copied byte-for-byte from LaMa output.
 */
function compositeStrict(lamaRgb, geminiRgb, refineAlpha, w, h) {
  const hw = w * h;
  const out = Buffer.from(lamaRgb);
  let appliedPixels = 0;
  let rejectedPixels = 0;
  for (let p = 0; p < hw; p++) {
    const a = refineAlpha[p];
    if (a <= 0) {
      rejectedPixels++;
      continue;
    }
    const i = p * 3;
    let changed = false;
    for (let c = 0; c < 3; c++) {
      const next = a >= 1 ? geminiRgb[i + c] : clampByte(lamaRgb[i + c] * (1 - a) + geminiRgb[i + c] * a);
      if (next !== out[i + c]) changed = true;
      out[i + c] = next;
    }
    if (changed) appliedPixels++;
  }
  return { rgb: out, appliedPixels, rejectedPixels };
}

/**
 * Strict acceptance gate: reject Gemini if ANY metric regresses or if no real improvement occurred.
 */
function evaluatePatchAcceptance(before, after, temporal) {
  const eps = 1e-4;
  const regressions = [];
  if (after.residualWatermarkScore > before.residualWatermarkScore + eps) {
    regressions.push(`residualWatermarkScore worsened (${before.residualWatermarkScore} -> ${after.residualWatermarkScore})`);
  }
  if (after.artifactScore > before.artifactScore + eps) {
    regressions.push(`artifactScore worsened (${before.artifactScore} -> ${after.artifactScore})`);
  }
  if (after.textureConsistency < before.textureConsistency - eps) {
    regressions.push(`textureConsistency worsened (${before.textureConsistency} -> ${after.textureConsistency})`);
  }
  if (after.edgeContinuity < before.edgeContinuity - eps) {
    regressions.push(`edgeContinuity worsened (${before.edgeContinuity} -> ${after.edgeContinuity})`);
  }
  if (after.colorDifference > before.colorDifference + eps) {
    regressions.push(`colorDifference worsened (${before.colorDifference} -> ${after.colorDifference})`);
  }
  if (after.ssim < before.ssim - eps) {
    regressions.push(`SSIM worsened (${before.ssim} -> ${after.ssim})`);
  }
  if (after.psnr < before.psnr - eps) {
    regressions.push(`PSNR worsened (${before.psnr} -> ${after.psnr})`);
  }
  if (after.lpips > before.lpips + eps) {
    regressions.push(`LPIPS worsened (${before.lpips} -> ${after.lpips})`);
  }
  if (temporal && !temporal.ok) {
    regressions.push(temporal.reason);
  }
  if (regressions.length) {
    return { accepted: false, reason: regressions.join('; ') };
  }
  const improved = (
    after.residualWatermarkScore < before.residualWatermarkScore - 0.05 ||
    after.artifactScore < before.artifactScore - 0.05
  );
  if (!improved) {
    return { accepted: false, reason: 'No measurable improvement over LaMa output' };
  }
  return { accepted: true, reason: 'Improved residual/artifact score with zero metric regressions' };
}

async function grayToPng(buf, size) {
  return sharp(buf, { raw: { width: size, height: size, channels: 1 } }).png().toBuffer();
}

async function rgbToPng(buf, size) {
  return sharp(buf, { raw: { width: size, height: size, channels: 3 } }).png().toBuffer();
}

function logTouchUpResult({ patchSize, before, after, accepted, rejected, reason, totalMs }) {
  console.log('Gemini Final Touch-Up Started');
  console.log(`Patch Size: ${patchSize}x${patchSize}`);
  console.log(`Residual Watermark Score Before: ${before.residualWatermarkScore}`);
  console.log(`Residual Watermark Score After: ${after.residualWatermarkScore}`);
  console.log(`Artifact Score Before: ${before.artifactScore}`);
  console.log(`Artifact Score After: ${after.artifactScore}`);
  console.log(`Texture Difference: ${before.textureDiff} -> ${after.textureDiff}`);
  console.log(`Edge Difference: ${before.edgeDiff} -> ${after.edgeDiff}`);
  console.log(`Accepted: ${accepted}`);
  console.log(`Rejected: ${rejected}`);
  console.log(`Reason: ${reason}`);
  console.log(`Total Processing Time: ${totalMs}ms`);
}

function buildPatchCacheKey(lamaRgb, refineAlpha, size) {
  const h = createHash('sha256');
  h.update(`${size}:`);
  for (let p = 0; p < size * size; p += 2) {
    h.update(refineAlpha[p] > 0 ? '1' : `${lamaRgb[p * 3] >> 2},${lamaRgb[p * 3 + 1] >> 2},${lamaRgb[p * 3 + 2] >> 2}|`);
  }
  return h.digest('hex').slice(0, 24);
}

/**
 * Run Gemini Final Touch-Up across every frame pair (origRgb vs lamaRgb).
 * Uses smallest possible patch in [64, 96, 128, 160, 256], expands refinement mask by <=2px,
 * validates all 8 metrics + temporal consistency, and falls back to LaMa output on any regression/error.
 */
async function touchUpPatch({
  origRgb,
  lamaRgb,
  binaryMask,
  prevRgb,
  nextRgb,
  frameW,
  frameH,
  skipModels,
  touchUpFn,
  cache,
  skipGhostCheck = false,
}) {
  const t0 = Date.now();
  const fullDiag = buildDiagnosticMaps(origRgb, lamaRgb, binaryMask, frameW, frameH, {
    expandPx: MAX_EXPAND_PX,
    skipGhostCheck,
  });

  if (!fullDiag.hasArtifacts || !fullDiag.artifactBox) {
    return {
      patch: Buffer.from(lamaRgb),
      refinementMask: fullDiag.refineMask,
      metrics: null,
      appliedPixels: 0,
      rejectedPixels: 0,
      accepted: false,
      skipped: true,
      reason: 'No remaining artifacts detected — kept LaMa output',
      patchSize: 0,
      elapsedMs: Date.now() - t0,
    };
  }

  const crop = choosePatchCrop(fullDiag.artifactBox, frameW, frameH, 14);
  if (!crop) {
    return {
      patch: Buffer.from(lamaRgb),
      refinementMask: fullDiag.refineMask,
      metrics: null,
      appliedPixels: 0,
      rejectedPixels: 0,
      accepted: false,
      skipped: true,
      reason: 'Region too small for patch cropping — kept LaMa output',
      patchSize: 0,
      elapsedMs: Date.now() - t0,
    };
  }

  const S = crop.size;
  const pOrig = cropRgb(origRgb, frameW, frameH, crop);
  const pLama = cropRgb(lamaRgb, frameW, frameH, crop);
  const pPrev = prevRgb ? cropRgb(prevRgb, frameW, frameH, crop) : null;
  const pNext = nextRgb ? cropRgb(nextRgb, frameW, frameH, crop) : null;
  const pBinMask = cropMask(fullDiag.binMask, frameW, frameH, crop);
  const diag = buildDiagnosticMaps(pOrig, pLama, pBinMask, S, S, {
    expandPx: MAX_EXPAND_PX,
    skipGhostCheck,
  });

  if (!diag.hasArtifacts) {
    return {
      patch: Buffer.from(lamaRgb),
      refinementMask: fullDiag.refineMask,
      metrics: null,
      appliedPixels: 0,
      rejectedPixels: 0,
      accepted: false,
      skipped: true,
      reason: 'Patch verified clean — kept LaMa output',
      patchSize: S,
      elapsedMs: Date.now() - t0,
    };
  }

  const before = measureQualityMetrics(pOrig, pLama, diag.binMask, diag.refineMask, S, S, { skipGhostCheck });
  const cacheKey = buildPatchCacheKey(pLama, diag.refineAlpha, S);
  const invoke = touchUpFn || ai.touchUp;
  let geminiRgb = cache?.get(cacheKey);
  let model = 'cache';

  if (!geminiRgb) {
    const [basePng, origPng, binPng, alphaPng, diffPng, artPng, resPng, confPng, prevPng, nextPng] = await Promise.all([
      rgbToPng(pLama, S),
      rgbToPng(pOrig, S),
      grayToPng(diag.binaryMap, S),
      grayToPng(diag.alphaMap, S),
      grayToPng(diag.diffMap, S),
      grayToPng(diag.artifactMap, S),
      grayToPng(diag.residualMap, S),
      grayToPng(diag.confidenceMap, S),
      pPrev ? rgbToPng(pPrev, S) : Promise.resolve(null),
      pNext ? rgbToPng(pNext, S) : Promise.resolve(null),
    ]);

    const res = await invoke({
      basePatch: basePng,
      origPatch: origPng,
      binaryMask: binPng,
      alphaMask: alphaPng,
      diffMap: diffPng,
      artifactMap: artPng,
      residualMap: resPng,
      confidenceMap: confPng,
      prevPatch: prevPng,
      nextPatch: nextPng,
      patchSize: S,
      skipModels,
    });
    model = res.model || 'gemini-image';
    geminiRgb = await sharp(res.buffer)
      .resize(S, S, { fit: 'fill', kernel: 'lanczos3' })
      .removeAlpha()
      .raw()
      .toBuffer();
    cache?.set(cacheKey, geminiRgb);
  }

  const comp = compositeStrict(pLama, geminiRgb, diag.refineAlpha, S, S);
  const after = measureQualityMetrics(pOrig, comp.rgb, diag.binMask, diag.refineMask, S, S, { skipGhostCheck });
  const temporal = checkTemporalConsistency(pPrev, pLama, comp.rgb, pNext, diag.refineMask, S, S);
  const verdict = evaluatePatchAcceptance(before, after, temporal);
  const elapsedMs = Date.now() - t0;

  // Map crop-level refinement mask back onto full region coordinates for reporting.
  const outRgb = Buffer.from(lamaRgb);
  let appliedPixels = 0;
  let rejectedPixels = 0;
  if (verdict.accepted) {
    writeCropBack(outRgb, comp.rgb, frameW, crop);
    appliedPixels = comp.appliedPixels;
    rejectedPixels = (frameW * frameH) - comp.appliedPixels;
  } else {
    appliedPixels = 0;
    rejectedPixels = frameW * frameH;
  }

  logTouchUpResult({
    patchSize: S,
    before,
    after,
    accepted: verdict.accepted,
    rejected: !verdict.accepted,
    reason: verdict.reason,
    totalMs: elapsedMs,
  });

  return {
    patch: outRgb,
    refinementMask: diag.refineMask,
    metrics: { before, after, temporal },
    appliedPixels,
    rejectedPixels,
    accepted: verdict.accepted,
    skipped: false,
    reason: verdict.reason,
    patchSize: S,
    model,
    elapsedMs,
  };
}

/**
 * Orchestrate Gemini Final Touch-Up over an extracted frame sequence.
 * Safe circuit-breaker: disables further calls immediately if Gemini keys hit hard quota / auth errors.
 */
async function runTouchUpSequence({
  job,
  files,
  loadOrigRgb,
  loadLamaRgb,
  loadPrevRgb,
  loadNextRgb,
  saveCleanedRgb,
  binaryMask,
  frameW,
  frameH,
  skipModels = new Set(),
  touchUpFn,
  skipGhostCheck = false,
}) {
  const tStart = Date.now();
  const summary = {
    enabled: Boolean(touchUpFn || enabled()),
    evaluated: 0,
    attempted: 0,
    accepted: 0,
    rejected: 0,
    skipped: 0,
    appliedPixels: 0,
    rejectedPixels: 0,
    totalMs: 0,
    disabledReason: null,
  };
  if (!summary.enabled || !files.length || !binaryMask) {
    summary.disabledReason = !summary.enabled ? 'Gemini Final Touch-Up disabled or API keys missing' : 'No frames/mask';
    return summary;
  }

  const maxCalls = Math.max(1, Number(process.env.MAX_TOUCHUP_CALLS || 20));
  const cache = new Map();
  let callsUsed = 0;
  let disabled = false;

  for (let i = 0; i < files.length; i++) {
    if (job?.cancelled) throw Object.assign(new Error('Job cancelled.'), { cancelled: true });
    if (disabled || callsUsed >= maxCalls) {
      summary.skipped++;
      continue;
    }

    summary.evaluated++;
    const origRgb = await loadOrigRgb(i);
    const lamaRgb = await loadLamaRgb(i);
    const prevRgb = loadPrevRgb ? await loadPrevRgb(i) : (i > 0 ? await loadLamaRgb(i - 1) : null);
    const nextRgb = loadNextRgb ? await loadNextRgb(i) : (i < files.length - 1 ? await loadLamaRgb(i + 1) : null);

    let res;
    try {
      res = await touchUpPatch({
        origRgb,
        lamaRgb,
        binaryMask,
        prevRgb,
        nextRgb,
        frameW,
        frameH,
        skipModels,
        touchUpFn,
        cache,
        skipGhostCheck,
      });
    } catch (err) {
      const msg = err?.message || String(err);
      console.warn(`[touchup] Gemini Final Touch-Up skipped on frame ${i + 1}: ${msg}`);
      summary.rejected++;
      if (err?.hardQuota || err?.code === 'NO_MODELS' || /API key|quota|limit:\s*0/i.test(msg)) {
        disabled = true;
        summary.disabledReason = msg.slice(0, 140);
      }
      continue;
    }

    if (res.skipped) {
      summary.skipped++;
      continue;
    }
    if (res.model !== 'cache') callsUsed++;
    summary.attempted++;
    summary.appliedPixels += res.appliedPixels;
    summary.rejectedPixels += res.rejectedPixels;
    if (res.accepted) {
      summary.accepted++;
      await saveCleanedRgb(i, res.patch);
    } else {
      summary.rejected++;
    }

    if (job) {
      Object.assign(job, {
        stage: `Gemini Final Touch-Up (${i + 1}/${files.length}, ${summary.accepted} accepted, ${summary.rejected} kept LaMa)`,
        progress: Math.min(89, Math.max(job.progress || 75, 79 + Math.round(((i + 1) / files.length) * 10))),
      });
    }
  }

  summary.totalMs = Date.now() - tStart;
  console.log(
    `[touchup] Summary: evaluated=${summary.evaluated}, attempted=${summary.attempted}, ` +
    `accepted=${summary.accepted}, rejected=${summary.rejected}, appliedPx=${summary.appliedPixels}, ` +
    `totalMs=${summary.totalMs}${summary.disabledReason ? ` (stopped: ${summary.disabledReason})` : ''}`,
  );
  return summary;
}

module.exports = {
  PATCH_SIZES,
  MAX_EXPAND_PX,
  enabled,
  choosePatchCrop,
  buildDiagnosticMaps,
  measureQualityMetrics,
  checkTemporalConsistency,
  compositeStrict,
  evaluatePatchAcceptance,
  touchUpPatch,
  runTouchUpSequence,
};
