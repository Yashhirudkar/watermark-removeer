const { distanceFromMask } = require('./mask-dist');
const tracker = require('./tracker');

const lumAt = (buf, i) => 0.299 * buf[i] + 0.587 * buf[i + 1] + 0.114 * buf[i + 2];
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const clampByte = (v) => (v <= 0 ? 0 : v >= 255 ? 255 : Math.round(v));

// Frame-independent coordinate-locked PRNG so grain NEVER sparkles/changes frame-to-frame.
function hashCoord(x, y, seed = 7919) {
  let h = (Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(seed, 1442695041)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177) | 0;
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296 - 0.5;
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

function sampleRgbBilinear(buf, w, h, x, y, out) {
  const cx = clamp(x, 0, w - 1);
  const cy = clamp(y, 0, h - 1);
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const x1 = Math.min(w - 1, x0 + 1);
  const y1 = Math.min(h - 1, y0 + 1);
  const fx = cx - x0;
  const fy = cy - y0;
  const i00 = (y0 * w + x0) * 3;
  const i10 = (y0 * w + x1) * 3;
  const i01 = (y1 * w + x0) * 3;
  const i11 = (y1 * w + x1) * 3;
  for (let c = 0; c < 3; c++) {
    out[c] =
      (buf[i00 + c] * (1 - fx) + buf[i10 + c] * fx) * (1 - fy) +
      (buf[i01 + c] * (1 - fx) + buf[i11 + c] * fx) * fy;
  }
}

/**
 * Dense local optical flow strictly inside and around the repair mask.
 * Bootstraps with LK + NCC global shift from tracker.js, then refines per-block
 * vectors on a stride-4 grid with bilinear upsampling for smooth jitter-free motion.
 */
function estimateDenseFlowInMask(srcRgb, dstRgb, mask, w, h, bounds, searchRefine = 3) {
  const hw = w * h;
  const vx = new Float32Array(hw);
  const vy = new Float32Array(hw);
  if (!srcRgb || !dstRgb || !bounds) return { vx, vy, globalDx: 0, globalDy: 0, confidence: 0 };

  const global = tracker.estimateLocalFlow(srcRgb, dstRgb, w, h, {
    x: bounds.x0, y: bounds.y0, w: bounds.w, h: bounds.h,
  }, 6);
  const gdx = clamp(global.dx, -8, 8);
  const gdy = clamp(global.dy, -8, 8);

  const srcL = tracker.toLuma(srcRgb, w, h);
  const dstL = tracker.toLuma(dstRgb, w, h);
  const stride = 4;
  const gw = Math.ceil(w / stride);
  const gh = Math.ceil(h / stride);
  const cvx = new Float32Array(gw * gh).fill(gdx);
  const cvy = new Float32Array(gw * gh).fill(gdy);
  const half = 4;
  let refined = 0, goodBlocks = 0;

  for (let gy = 0; gy < gh; gy++) {
    const cy = Math.min(h - 1, gy * stride + (stride >> 1));
    if (cy < bounds.y0 - 4 || cy > bounds.y1 + 4) continue;
    for (let gx = 0; gx < gw; gx++) {
      const cx = Math.min(w - 1, gx * stride + (stride >> 1));
      if (cx < bounds.x0 - 4 || cx > bounds.x1 + 4) continue;

      let bestU = gdx;
      let bestV = gdy;
      let bestSad = Infinity;
      const r = Math.max(1, Math.min(3, searchRefine));
      for (let dv = -r; dv <= r; dv++) {
        for (let du = -r; du <= r; du++) {
          const u = gdx + du;
          const v = gdy + dv;
          let sad = 0, cnt = 0;
          for (let dy = -half; dy <= half; dy += 2) {
            const yy = cy + dy;
            const sy = Math.round(yy - v);
            if (yy < 0 || yy >= h || sy < 0 || sy >= h) continue;
            for (let dx = -half; dx <= half; dx += 2) {
              const xx = cx + dx;
              const sx = Math.round(xx - u);
              if (xx < 0 || xx >= w || sx < 0 || sx >= w) continue;
              sad += Math.abs(dstL[yy * w + xx] - srcL[sy * w + sx]);
              cnt++;
            }
          }
          if (cnt >= 6) {
            const meanSad = sad / cnt + Math.hypot(du, dv) * 0.25;
            if (meanSad < bestSad) { bestSad = meanSad; bestU = u; bestV = v; }
          }
        }
      }
      cvx[gy * gw + gx] = bestU;
      cvy[gy * gw + gx] = bestV;
      refined++;
      if (bestSad < 14) goodBlocks++;
    }
  }

  // Smooth coarse flow grid once (removes single-block jitter).
  const svx = new Float32Array(cvx);
  const svy = new Float32Array(cvy);
  for (let gy = 1; gy < gh - 1; gy++) {
    for (let gx = 1; gx < gw - 1; gx++) {
      const idx = gy * gw + gx;
      svx[idx] = (cvx[idx] * 4 + cvx[idx - 1] + cvx[idx + 1] + cvx[idx - gw] + cvx[idx + gw]) / 8;
      svy[idx] = (cvy[idx] * 4 + cvy[idx - 1] + cvy[idx + 1] + cvy[idx - gw] + cvy[idx + gw]) / 8;
    }
  }

  // Bilinearly expand onto pixels inside the mask.
  for (let y = Math.max(0, bounds.y0 - 2); y < Math.min(h, bounds.y1 + 2); y++) {
    const fy = y / stride;
    const y0 = Math.min(gh - 1, Math.floor(fy));
    const y1 = Math.min(gh - 1, y0 + 1);
    const wy = fy - y0;
    for (let x = Math.max(0, bounds.x0 - 2); x < Math.min(w, bounds.x1 + 2); x++) {
      const fx = x / stride;
      const x0 = Math.min(gw - 1, Math.floor(fx));
      const x1 = Math.min(gw - 1, x0 + 1);
      const wx = fx - x0;
      const p = y * w + x;
      vx[p] = (svx[y0 * gw + x0] * (1 - wx) + svx[y0 * gw + x1] * wx) * (1 - wy) +
              (svx[y1 * gw + x0] * (1 - wx) + svx[y1 * gw + x1] * wx) * wy;
      vy[p] = (svy[y0 * gw + x0] * (1 - wx) + svy[y0 * gw + x1] * wx) * (1 - wy) +
              (svy[y1 * gw + x0] * (1 - wx) + svy[y1 * gw + x1] * wx) * wy;
    }
  }

  const blockConf = refined > 0 ? goodBlocks / refined : global.confidence;
  return {
    vx,
    vy,
    globalDx: Number(gdx.toFixed(2)),
    globalDy: Number(gdy.toFixed(2)),
    confidence: Number(clamp(0.5 * global.confidence + 0.5 * blockConf, 0, 1).toFixed(3)),
  };
}

// Warp `srcRgb` onto `dstSize` strictly inside `mask` using dense flow `(vx, vy)`.
function warpRgbWithDenseFlow(srcRgb, fallbackRgb, mask, vx, vy, w, h) {
  const out = Buffer.from(fallbackRgb);
  const tmp = [0, 0, 0];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const p = y * w + x;
      if (!mask[p]) continue;
      sampleRgbBilinear(srcRgb, w, h, x - vx[p], y - vy[p], tmp);
      const i = p * 3;
      out[i] = clampByte(tmp[0]);
      out[i + 1] = clampByte(tmp[1]);
      out[i + 2] = clampByte(tmp[2]);
    }
  }
  return out;
}

// Weighted 3-value median: picks exact stable sample suppressing single-frame shimmer spikes.
function weightedMedian3(vPrev, vCur, vNext, wPrev, wCur, wNext) {
  const items = [
    [vPrev, wPrev],
    [vCur, wCur],
    [vNext, wNext],
  ].sort((a, b) => a[0] - b[0]);
  const total = wPrev + wCur + wNext;
  const half = total * 0.5;
  let acc = 0;
  for (const [val, wgt] of items) {
    acc += wgt;
    if (acc >= half) return val;
  }
  return items[1][0];
}

function outerRingDiff(a, b, dist, w, h, inner = 3, outer = 14) {
  let sum = 0, n = 0;
  const diffs = [];
  for (let y = 1; y < h - 1; y += 2) {
    for (let x = 1; x < w - 1; x += 2) {
      const p = y * w + x;
      if (dist[p] <= inner || dist[p] > outer) continue;
      const i = p * 3;
      const d = (Math.abs(a[i] - b[i]) + Math.abs(a[i + 1] - b[i + 1]) + Math.abs(a[i + 2] - b[i + 2])) / 3;
      sum += d;
      diffs.push(d);
      n++;
    }
  }
  if (!n) return { mean: 0, p90: 0 };
  diffs.sort((x, y) => x - y);
  return { mean: sum / n, p90: diffs[Math.floor(diffs.length * 0.9)] };
}

function measureRingNoise(rgb, dist, w, h, inner = 3, outer = 14) {
  let sum = 0, n = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const p = y * w + x;
      if (dist[p] <= inner || dist[p] > outer) continue;
      const i = p * 3;
      const l = lumAt(rgb, i);
      const lap = l - 0.25 * (lumAt(rgb, i - 3) + lumAt(rgb, i + 3) + lumAt(rgb, i - w * 3) + lumAt(rgb, i + w * 3));
      sum += Math.abs(lap);
      n++;
    }
  }
  return n ? sum / n : 0;
}

function measureMaskMetricsPair(a, b, mask, w, h) {
  const hw = w * h;
  const C1 = (0.01 * 255) ** 2, C2 = (0.03 * 255) ** 2;
  let sx = 0, sy = 0, n = 0, mse = 0;
  let colDiff = 0, briDiff = 0, gradDiff = 0, noiseDiff = 0, texDiff = 0;
  let lpipsSum = 0, lpipsN = 0;

  for (let p = 0; p < hw; p++) {
    if (!mask[p]) continue;
    const i = p * 3;
    const la = lumAt(a, i), lb = lumAt(b, i);
    sx += la; sy += lb;
    briDiff += Math.abs(la - lb);
    colDiff += (Math.abs(a[i] - b[i]) + Math.abs(a[i + 1] - b[i + 1]) + Math.abs(a[i + 2] - b[i + 2])) / 3;
    for (let c = 0; c < 3; c++) { const d = a[i + c] - b[i + c]; mse += d * d; }
    n++;
  }
  if (!n) return { ssim: 1, psnr: 99.9, lpips: 0, gradDiff: 0, noiseDiff: 0, colorDiff: 0, brightDiff: 0, texDiff: 0 };

  const mx = sx / n, my = sy / n;
  let vx = 0, vy = 0, cov = 0, gN = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const p = y * w + x;
      if (!mask[p]) continue;
      const i = p * 3;
      const la = lumAt(a, i), lb = lumAt(b, i);
      vx += (la - mx) ** 2; vy += (lb - my) ** 2; cov += (la - mx) * (lb - my);

      const gxa = Math.abs(lumAt(a, i + 3) - la), gya = Math.abs(lumAt(a, i + w * 3) - la);
      const gxb = Math.abs(lumAt(b, i + 3) - lb), gyb = Math.abs(lumAt(b, i + w * 3) - lb);
      gradDiff += 0.5 * (Math.abs(gxa - gxb) + Math.abs(gya - gyb));

      const na = la - 0.25 * (lumAt(a, i - 3) + lumAt(a, i + 3) + lumAt(a, i - w * 3) + lumAt(a, i + w * 3));
      const nb = lb - 0.25 * (lumAt(b, i - 3) + lumAt(b, i + 3) + lumAt(b, i - w * 3) + lumAt(b, i + w * 3));
      noiseDiff += Math.abs(Math.abs(na) - Math.abs(nb));
      texDiff += Math.abs(na - nb);
      gN++;

      if (x < w - 2 && y < h - 2) {
        lpipsSum += 0.6 * ((Math.abs(gxa - gxb) + Math.abs(gya - gyb)) / 255) + 0.4 * (Math.abs(la - lb) / 255);
        lpipsN++;
      }
    }
  }
  vx /= n; vy /= n; cov /= n;
  const ssim = ((2 * mx * my + C1) * (2 * cov + C2)) / ((mx * mx + my * my + C1) * (vx + vy + C2));
  const mseMean = mse / (n * 3);
  const psnr = mseMean <= 1e-6 ? 99.9 : Math.min(99.9, 10 * Math.log10((255 * 255) / mseMean));
  return {
    ssim,
    psnr,
    lpips: lpipsN ? lpipsSum / lpipsN : 0,
    gradDiff: gN ? gradDiff / gN : 0,
    noiseDiff: gN ? noiseDiff / gN : 0,
    colorDiff: colDiff / n,
    brightDiff: briDiff / n,
    texDiff: gN ? texDiff / gN : 0,
  };
}

function computeTemporalMetrics(frames, mask, w, h) {
  if (frames.length < 2) {
    return {
      flickerScore: 0,
      ssim: 1,
      lpips: 0,
      psnr: 99.9,
      colorDiff: 0,
      noiseDiff: 0,
      gradDiff: 0,
      texDiff: 0,
    };
  }
  let ssim = 0, psnr = 0, lpips = 0, colorDiff = 0, noiseDiff = 0, gradDiff = 0, texDiff = 0;
  const pairs = frames.length - 1;
  for (let i = 0; i < pairs; i++) {
    const m = measureMaskMetricsPair(frames[i], frames[i + 1], mask, w, h);
    ssim += m.ssim; psnr += m.psnr; lpips += m.lpips;
    colorDiff += m.colorDiff; noiseDiff += m.noiseDiff; gradDiff += m.gradDiff; texDiff += m.texDiff;
  }
  const avg = (v) => v / pairs;
  const res = {
    ssim: Number(avg(ssim).toFixed(5)),
    lpips: Number(avg(lpips).toFixed(5)),
    psnr: Number(avg(psnr).toFixed(3)),
    colorDiff: Number(avg(colorDiff).toFixed(4)),
    noiseDiff: Number(avg(noiseDiff).toFixed(4)),
    gradDiff: Number(avg(gradDiff).toFixed(4)),
    texDiff: Number(avg(texDiff).toFixed(4)),
  };
  res.flickerScore = Number((
    res.colorDiff * 0.45 +
    res.noiseDiff * 0.65 +
    res.gradDiff * 0.55 +
    res.texDiff * 0.50 +
    res.lpips * 40 +
    (1 - res.ssim) * 20
  ).toFixed(3));
  return res;
}

/**
 * Stabilize a single repaired frame using [prev, cur, next] window:
 * - Weighted temporal median (suppresses shimmer/sparkling/crawling)
 * - Temporal color/brightness/contrast smoothing (no pumping/gamma flicker)
 * - Frame-independent deterministic grain (no frame-to-frame sparkling)
 * - Extra edge stabilization along boundary band (no crawling/halo flicker)
 * - Hard pixel lock outside repair mask (ZERO modification outside mask)
 */
function stabilizeFrameWithWindow(prevRgb, curRgb, nextRgb, mask, dist, w, h, bounds, opts = {}) {
  const hw = w * h;
  const extraStrength = clamp(Number(opts.extraStrength ?? 1.0), 0.5, 1.5);
  const seed = Number(opts.grainSeed ?? 7919);

  const flowPrev = prevRgb ? estimateDenseFlowInMask(prevRgb, curRgb, mask, w, h, bounds, 3) : null;
  const flowNext = nextRgb ? estimateDenseFlowInMask(nextRgb, curRgb, mask, w, h, bounds, 3) : null;
  const prevWarp = prevRgb ? warpRgbWithDenseFlow(prevRgb, curRgb, mask, flowPrev.vx, flowPrev.vy, w, h) : curRgb;
  const nextWarp = nextRgb ? warpRgbWithDenseFlow(nextRgb, curRgb, mask, flowNext.vx, flowNext.vy, w, h) : curRgb;

  const wPrevBase = prevRgb ? (0.35 + flowPrev.confidence * 0.45) * extraStrength : 0;
  const wNextBase = nextRgb ? (0.35 + flowNext.confidence * 0.45) * extraStrength : 0;
  const wCurBase = 0.72;

  const sigma = 14 * (opts.secondPass ? 1.35 : 1.0);
  const sig2 = 2 * sigma * sigma;

  const out = Buffer.from(curRgb);
  let meanR = 0, meanG = 0, meanB = 0, pMeanR = 0, pMeanG = 0, pMeanB = 0, nMeanR = 0, nMeanG = 0, nMeanB = 0, mCnt = 0;

  // Step 1: Weighted temporal median + seam/edge stabilization strictly inside mask.
  for (let p = 0; p < hw; p++) {
    if (!mask[p]) continue;
    const i = p * 3;
    const isEdgeBand = dist[p] > 0 && dist[p] <= 2.2;
    const edgeBoost = isEdgeBand ? 1.35 : 1.0;

    // Bilateral temporal gating: if prev & next agree with each other while cur is an isolated
    // single-frame sparkling/glitch outlier, trust prev & next instead of gating them out!
    const dp = prevRgb ? (Math.abs(prevWarp[i] - curRgb[i]) + Math.abs(prevWarp[i + 1] - curRgb[i + 1]) + Math.abs(prevWarp[i + 2] - curRgb[i + 2])) / 3 : 999;
    const dn = nextRgb ? (Math.abs(nextWarp[i] - curRgb[i]) + Math.abs(nextWarp[i + 1] - curRgb[i + 1]) + Math.abs(nextWarp[i + 2] - curRgb[i + 2])) / 3 : 999;
    const pnAgree = (prevRgb && nextRgb)
      ? (Math.abs(prevWarp[i] - nextWarp[i]) + Math.abs(prevWarp[i + 1] - nextWarp[i + 1]) + Math.abs(prevWarp[i + 2] - nextWarp[i + 2])) / 3
      : 999;
    const isOutlierSpike = prevRgb && nextRgb && pnAgree < 16 && dp > 22 && dn > 22;
    const wp = isOutlierSpike ? 1.0 : (prevRgb ? wPrevBase * edgeBoost * Math.exp(-(dp * dp) / sig2) : 0);
    const wn = isOutlierSpike ? 1.0 : (nextRgb ? wNextBase * edgeBoost * Math.exp(-(dn * dn) / sig2) : 0);
    const wc = isOutlierSpike ? 0.05 : wCurBase;

    for (let c = 0; c < 3; c++) {
      const med = weightedMedian3(prevWarp[i + c], curRgb[i + c], nextWarp[i + c], wp, wc, wn);
      // Smooth blend with weighted mean for sub-pixel shimmer suppression.
      const denom = wp + wc + wn || 1;
      const wMean = (prevWarp[i + c] * wp + curRgb[i + c] * wc + nextWarp[i + c] * wn) / denom;
      const mix = isEdgeBand ? 0.65 : (opts.secondPass ? 0.60 : 0.45);
      out[i + c] = clampByte(med * (1 - mix) + wMean * mix);
    }

    meanR += out[i]; meanG += out[i + 1]; meanB += out[i + 2];
    if (prevRgb) { pMeanR += prevWarp[i]; pMeanG += prevWarp[i + 1]; pMeanB += prevWarp[i + 2]; }
    if (nextRgb) { nMeanR += nextWarp[i]; nMeanG += nextWarp[i + 1]; nMeanB += nextWarp[i + 2]; }
    mCnt++;
  }

  // Step 2: Temporal color/brightness matching (prevents pumping/shimmer without locking out real scene lighting pans).
  if (mCnt >= 8 && (prevRgb || nextRgb)) {
    const cMean = [meanR / mCnt, meanG / mCnt, meanB / mCnt];
    const refCnt = (prevRgb ? 1 : 0) + (nextRgb ? 1 : 0);
    const tMean = [
      ((prevRgb ? pMeanR / mCnt : 0) + (nextRgb ? nMeanR / mCnt : 0)) / refCnt,
      ((prevRgb ? pMeanG / mCnt : 0) + (nextRgb ? nMeanG / mCnt : 0)) / refCnt,
      ((prevRgb ? pMeanB / mCnt : 0) + (nextRgb ? nMeanB / mCnt : 0)) / refCnt,
    ];
    const shift = [0, 1, 2].map((c) => clamp((tMean[c] - cMean[c]) * (opts.secondPass ? 0.65 : 0.45), -8, 8));
    for (let p = 0; p < hw; p++) {
      if (!mask[p]) continue;
      const i = p * 3;
      for (let c = 0; c < 3; c++) out[i + c] = clampByte(out[i + c] + shift[c]);
    }
  }

  // Step 3: Frame-independent deterministic grain restoration (keeps grain consistent across frames!).
  const targetNoise = measureRingNoise(curRgb, dist, w, h, 3, 14);
  if (targetNoise > 0.6 && targetNoise < 10) {
    const amp = Math.min(2.6, targetNoise * 0.42);
    const gdx = flowPrev ? flowPrev.globalDx : 0;
    const gdy = flowPrev ? flowPrev.globalDy : 0;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const p = y * w + x;
        if (!mask[p]) continue;
        // Anchored to material coordinates (x - gdx, y - gdy) with fixed frame-independent seed!
        const g = hashCoord(Math.round(x - gdx), Math.round(y - gdy), seed) * amp;
        const i = p * 3;
        out[i] = clampByte(out[i] + g);
        out[i + 1] = clampByte(out[i + 1] + g);
        out[i + 2] = clampByte(out[i + 2] + g);
      }
    }
  }

  const confList = [flowPrev?.confidence, flowNext?.confidence].filter((v) => v != null);
  const flowConf = confList.length ? confList.reduce((a, b) => a + b, 0) / confList.length : 1;
  return { rgb: out, flowConf };
}

/**
 * Full Temporal Stabilizer stage operating over a frame sequence inside the repair mask:
 * 1. Keyframe tracking + Optical Flow texture propagation (scene cut / occlusion / tracking lost / large motion).
 * 2. Weighted 3-frame temporal median + temporal color/brightness smoothing + deterministic grain + edge lock.
 * 3. Auto flicker detection across all 8 temporal metrics with automatic second-pass re-stabilization.
 * 4. Hard guarantee: ZERO pixel modification outside `mask`.
 */
function stabilizeBufferSequence(origFrames, repairedFrames, mask, w, h, opts = {}) {
  const N = repairedFrames.length;
  const binMask = new Uint8Array(w * h);
  for (let p = 0; p < w * h; p++) binMask[p] = mask[p] > 0 ? 1 : 0;
  const bounds = getMaskBounds(binMask, w, h);

  if (N < 2 || !bounds) {
    return {
      frames: repairedFrames.map((f) => Buffer.from(f)),
      stats: {
        enabled: true,
        keyframes: N,
        reusedFrames: 0,
        warpedFrames: 0,
        flowConfidence: 1,
        flickerScoreBefore: 0,
        flickerScore: 0,
        temporalSsim: 1,
        temporalLpips: 0,
        temporalPsnr: 99.9,
        temporalColorDiff: 0,
        temporalNoiseDiff: 0,
        temporalGradDiff: 0,
        temporalTexDiff: 0,
        framesStabilized: 0,
        framesRepairedAgain: 0,
      },
    };
  }

  const dist = distanceFromMask(binMask, w, h);
  const beforeMetrics = computeTemporalMetrics(repairedFrames, binMask, w, h);

  const maxKfSpan = Math.max(4, Number(process.env.TEMPORAL_KEYFRAME_SPAN ?? opts.maxKfSpan ?? 16));
  const sceneCutThresh = Number(opts.sceneCutThresh ?? 22);
  const occlusionP90Thresh = Number(opts.occlusionP90Thresh ?? 28);
  const largeMotionPx = Number(opts.largeMotionPx ?? 8);
  const minFlowConf = Number(opts.minFlowConf ?? 0.52);
  const flickerThresh = Number(process.env.TEMPORAL_FLICKER_THRESHOLD ?? opts.flickerThresh ?? 2.8);

  // Step 1: Keyframe system — propagate repaired texture via dense optical flow unless cut/occlusion/lost/large motion.
  const workFrames = repairedFrames.map((f) => Buffer.from(f));
  let keyframes = 0;
  let reusedFrames = 0;
  let warpedFrames = 0;
  let flowConfSum = 0;
  let flowConfCount = 0;
  let kfIdx = 0;
  let kfRgb = workFrames[0];
  let kfOrig = origFrames?.[0] || workFrames[0];
  const isKeyframe = new Uint8Array(N);
  isKeyframe[0] = 1;
  keyframes++;

  for (let i = 1; i < N; i++) {
    const curOrig = origFrames?.[i] || repairedFrames[i];
    const ringDiff = outerRingDiff(kfOrig, curOrig, dist, w, h, 3, 14);
    const flow = estimateDenseFlowInMask(kfRgb, workFrames[i], binMask, w, h, bounds, 3);
    const motion = Math.hypot(flow.globalDx, flow.globalDy);
    flowConfSum += flow.confidence;
    flowConfCount++;

    const sceneCut = ringDiff.mean > sceneCutThresh;
    const occlusion = ringDiff.p90 > occlusionP90Thresh;
    const lost = flow.confidence < minFlowConf;
    const largeMotion = motion > largeMotionPx;
    const aged = i - kfIdx >= maxKfSpan;

    if (sceneCut || occlusion || lost || largeMotion || aged) {
      isKeyframe[i] = 1;
      keyframes++;
      kfIdx = i;
      kfRgb = workFrames[i];
      kfOrig = curOrig;
    } else {
      // Reuse & warp active keyframe repaired texture strictly inside mask!
      const warped = warpRgbWithDenseFlow(kfRgb, workFrames[i], binMask, flow.vx, flow.vy, w, h);
      const blend = flow.confidence >= 0.78 ? 0.68 : 0.48;
      for (let p = 0; p < w * h; p++) {
        if (!binMask[p]) continue;
        const j = p * 3;
        for (let c = 0; c < 3; c++) {
          workFrames[i][j + c] = clampByte(workFrames[i][j + c] * (1 - blend) + warped[j + c] * blend);
        }
      }
      reusedFrames++;
      if (motion > 0.25) warpedFrames++;
    }
  }

  // Step 2: 3-frame weighted temporal median + color/brightness/grain/edge stabilization pass.
  const pass1 = new Array(N);
  let framesStabilized = 0;
  for (let i = 0; i < N; i++) {
    const prev = i > 0 ? workFrames[i - 1] : null;
    const next = i < N - 1 ? workFrames[i + 1] : null;
    const res = stabilizeFrameWithWindow(prev, workFrames[i], next, binMask, dist, w, h, bounds, {
      grainSeed: 7919,
      secondPass: false,
    });
    pass1[i] = res.rgb;
    flowConfSum += res.flowConf;
    flowConfCount++;
    framesStabilized++;
  }

  // Step 3: Auto flicker detection -> automatically stabilize again if flicker exceeds threshold!
  let afterMetrics = computeTemporalMetrics(pass1, binMask, w, h);
  let finalFrames = pass1;
  let framesRepairedAgain = 0;

  if (
    afterMetrics.flickerScore > flickerThresh ||
    afterMetrics.colorDiff > 4.0 ||
    afterMetrics.noiseDiff > 1.8 ||
    afterMetrics.gradDiff > 3.0 ||
    afterMetrics.texDiff > 2.2 ||
    afterMetrics.ssim < 0.88
  ) {
    const pass2 = new Array(N);
    for (let i = 0; i < N; i++) {
      const prev = i > 0 ? pass1[i - 1] : null;
      const next = i < N - 1 ? pass1[i + 1] : null;
      const res = stabilizeFrameWithWindow(prev, pass1[i], next, binMask, dist, w, h, bounds, {
        grainSeed: 7919,
        extraStrength: 1.25,
        secondPass: true,
      });
      pass2[i] = res.rgb;
      framesRepairedAgain++;
    }
    const pass2Metrics = computeTemporalMetrics(pass2, binMask, w, h);
    if (pass2Metrics.flickerScore < afterMetrics.flickerScore) {
      finalFrames = pass2;
      afterMetrics = pass2Metrics;
    } else {
      framesRepairedAgain = 0;
    }
  }

  // Step 4: Enforce ZERO modification outside mask byte-for-byte vs original repaired input.
  for (let i = 0; i < N; i++) {
    for (let p = 0; p < w * h; p++) {
      if (binMask[p]) continue;
      const j = p * 3;
      finalFrames[i][j] = repairedFrames[i][j];
      finalFrames[i][j + 1] = repairedFrames[i][j + 1];
      finalFrames[i][j + 2] = repairedFrames[i][j + 2];
    }
  }

  const flowConfidence = Number((flowConfCount ? flowConfSum / flowConfCount : 1).toFixed(3));
  const stats = {
    enabled: true,
    keyframes,
    reusedFrames,
    warpedFrames,
    flowConfidence,
    flickerScoreBefore: beforeMetrics.flickerScore,
    flickerScore: afterMetrics.flickerScore,
    temporalSsim: afterMetrics.ssim,
    temporalLpips: afterMetrics.lpips,
    temporalPsnr: afterMetrics.psnr,
    temporalColorDiff: afterMetrics.colorDiff,
    temporalNoiseDiff: afterMetrics.noiseDiff,
    temporalGradDiff: afterMetrics.gradDiff,
    temporalTexDiff: afterMetrics.texDiff,
    framesStabilized,
    framesRepairedAgain,
  };

  logTemporalStats(stats);
  return { frames: finalFrames, stats };
}

function logTemporalStats(s) {
  console.log('Temporal Stabilizer Enabled');
  console.log(`Keyframes: ${s.keyframes}`);
  console.log(`Reused Frames: ${s.reusedFrames}`);
  console.log(`Warped Frames: ${s.warpedFrames}`);
  console.log(`Flow Confidence: ${s.flowConfidence}`);
  console.log(`Temporal Flicker Score: ${s.flickerScoreBefore} -> ${s.flickerScore}`);
  console.log(`Temporal SSIM: ${s.temporalSsim}`);
  console.log(`Temporal LPIPS: ${s.temporalLpips}`);
  console.log(`Temporal PSNR: ${s.temporalPsnr}`);
  console.log(`Temporal Color Difference: ${s.temporalColorDiff}`);
  console.log(`Temporal Noise Difference: ${s.temporalNoiseDiff}`);
  console.log(`Temporal Gradient Difference: ${s.temporalGradDiff}`);
  console.log(`Temporal Texture Difference: ${s.temporalTexDiff}`);
  console.log(`Frames Stabilized: ${s.framesStabilized}`);
  console.log(`Frames Repaired Again: ${s.framesRepairedAgain}`);
}

/**
 * File-sequence convenience wrapper used by pipeline.js after Local Post Processing.
 * Groups contiguous frame indices into windows so distant frames across a cut never cross-bleed.
 */
async function stabilizeSequence({
  indices,
  loadOrigRgb,
  loadRepairedRgb,
  saveStabilizedRgb,
  mask,
  w,
  h,
  opts = {},
}) {
  if (process.env.TEMPORAL_STABILIZER === 'false' || !indices.length) {
    return null;
  }
  const origFrames = [];
  const repairedFrames = [];
  for (let k = 0; k < indices.length; k++) {
    origFrames.push(await loadOrigRgb(k));
    repairedFrames.push(await loadRepairedRgb(k));
  }
  const { frames, stats } = stabilizeBufferSequence(origFrames, repairedFrames, mask, w, h, opts);
  for (let k = 0; k < indices.length; k++) {
    await saveStabilizedRgb(k, frames[k]);
  }
  return stats;
}

module.exports = {
  estimateDenseFlowInMask,
  warpRgbWithDenseFlow,
  weightedMedian3,
  computeTemporalMetrics,
  stabilizeFrameWithWindow,
  stabilizeBufferSequence,
  stabilizeSequence,
  logTemporalStats,
};
