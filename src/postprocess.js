const { distanceFromMask } = require('./mask-dist');
const { verifyFrameQuality } = require('./verify');
const texture = require('./texture');

const lumAt = (buf, i) => 0.299 * buf[i] + 0.587 * buf[i + 1] + 0.114 * buf[i + 2];
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const clampByte = (v) => (v <= 0 ? 0 : v >= 255 ? 255 : Math.round(v));

// --- Color space transforms: RGB <-> CIE LAB (D65) and RGB <-> HSV ---

function srgbToLinear(c) {
  const v = c / 255;
  return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
}
function linearToSrgb(v) {
  const c = clamp(v, 0, 1);
  return 255 * (c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055);
}
function labF(t) {
  return t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116;
}
function labFInv(t) {
  return t > 0.206897 ? t * t * t : (t - 16 / 116) / 7.787;
}
function rgbToLab(r, g, b) {
  const rl = srgbToLinear(r), gl = srgbToLinear(g), bl = srgbToLinear(b);
  const x = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / 0.95047;
  const y = 0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl;
  const z = (0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl) / 1.08883;
  const fx = labF(x), fy = labF(y), fz = labF(z);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}
function labToRgb(L, a, b) {
  const fy = (L + 16) / 116;
  const fx = fy + a / 500;
  const fz = fy - b / 200;
  const x = 0.95047 * labFInv(fx);
  const y = labFInv(fy);
  const z = 1.08883 * labFInv(fz);
  const rl = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z;
  const gl = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z;
  const bl = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z;
  return [linearToSrgb(rl), linearToSrgb(gl), linearToSrgb(bl)];
}
function rgbToHsv(r, g, b) {
  const rn = r / 255, gn = g / 255, bn = b / 255;
  const max = Math.max(rn, gn, bn), min = Math.min(rn, gn, bn), d = max - min;
  let h = 0;
  if (d > 1e-6) {
    if (max === rn) h = ((gn - bn) / d + (gn < bn ? 6 : 0)) / 6;
    else if (max === gn) h = ((bn - rn) / d + 2) / 6;
    else h = ((rn - gn) / d + 4) / 6;
  }
  return [h, max > 1e-6 ? d / max : 0, max];
}
function hsvToRgb(h, s, v) {
  const hh = ((h % 1) + 1) % 1;
  const i = Math.floor(hh * 6);
  const f = hh * 6 - i;
  const p = v * (1 - s);
  const q = v * (1 - f * s);
  const t = v * (1 - (1 - f) * s);
  let r, g, b;
  switch (i % 6) {
    case 0: r = v; g = t; b = p; break;
    case 1: r = q; g = v; b = p; break;
    case 2: r = p; g = v; b = t; break;
    case 3: r = p; g = q; b = v; break;
    case 4: r = t; g = p; b = v; break;
    default: r = v; g = p; b = q; break;
  }
  return [r * 255, g * 255, b * 255];
}

// --- Multi-band Gaussian / Laplacian Pyramid Helpers ---

function gaussianBlurFloat(src, w, h, channels) {
  // Fast separable 5-tap binomial kernel [1, 4, 6, 4, 1] / 16.
  const tmp = new Float32Array(w * h * channels);
  const dst = new Float32Array(w * h * channels);
  const k = [1, 4, 6, 4, 1];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      for (let c = 0; c < channels; c++) {
        let sum = 0;
        for (let t = -2; t <= 2; t++) {
          const xx = clamp(x + t, 0, w - 1);
          sum += src[(y * w + xx) * channels + c] * k[t + 2];
        }
        tmp[(y * w + x) * channels + c] = sum / 16;
      }
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      for (let c = 0; c < channels; c++) {
        let sum = 0;
        for (let t = -2; t <= 2; t++) {
          const yy = clamp(y + t, 0, h - 1);
          sum += tmp[(yy * w + x) * channels + c] * k[t + 2];
        }
        dst[(y * w + x) * channels + c] = sum / 16;
      }
    }
  }
  return dst;
}

function downsample2x(src, w, h, channels) {
  const nw = Math.max(1, (w + 1) >> 1);
  const nh = Math.max(1, (h + 1) >> 1);
  const dst = new Float32Array(nw * nh * channels);
  for (let y = 0; y < nh; y++) {
    const sy = Math.min(h - 1, y * 2);
    for (let x = 0; x < nw; x++) {
      const sx = Math.min(w - 1, x * 2);
      const si = (sy * w + sx) * channels;
      const di = (y * nw + x) * channels;
      for (let c = 0; c < channels; c++) dst[di + c] = src[si + c];
    }
  }
  return { data: dst, w: nw, h: nh };
}

function upsampleTo(src, sw, sh, dw, dh, channels) {
  const dst = new Float32Array(dw * dh * channels);
  const rx = sw > 1 ? (sw - 1) / Math.max(1, dw - 1) : 0;
  const ry = sh > 1 ? (sh - 1) / Math.max(1, dh - 1) : 0;
  for (let y = 0; y < dh; y++) {
    const fy = y * ry;
    const y0 = Math.floor(fy);
    const y1 = Math.min(sh - 1, y0 + 1);
    const wy = fy - y0;
    for (let x = 0; x < dw; x++) {
      const fx = x * rx;
      const x0 = Math.floor(fx);
      const x1 = Math.min(sw - 1, x0 + 1);
      const wx = fx - x0;
      for (let c = 0; c < channels; c++) {
        const v00 = src[(y0 * sw + x0) * channels + c];
        const v10 = src[(y0 * sw + x1) * channels + c];
        const v01 = src[(y1 * sw + x0) * channels + c];
        const v11 = src[(y1 * sw + x1) * channels + c];
        dst[(y * dw + x) * channels + c] = (v00 * (1 - wx) + v10 * wx) * (1 - wy) + (v01 * (1 - wx) + v11 * wx) * wy;
      }
    }
  }
  return dst;
}

function buildGaussianPyramid(src, w, h, channels, levels = 4) {
  const pyr = [{ data: src, w, h }];
  for (let l = 1; l < levels; l++) {
    const prev = pyr[l - 1];
    if (prev.w <= 4 || prev.h <= 4) break;
    const blurred = gaussianBlurFloat(prev.data, prev.w, prev.h, channels);
    pyr.push(downsample2x(blurred, prev.w, prev.h, channels));
  }
  return pyr;
}

function buildLaplacianPyramid(gPyr, channels) {
  const lPyr = [];
  for (let l = 0; l < gPyr.length - 1; l++) {
    const cur = gPyr[l];
    const next = gPyr[l + 1];
    const up = upsampleTo(next.data, next.w, next.h, cur.w, cur.h, channels);
    const lap = new Float32Array(cur.w * cur.h * channels);
    for (let i = 0; i < lap.length; i++) lap[i] = cur.data[i] - up[i];
    lPyr.push({ data: lap, w: cur.w, h: cur.h });
  }
  lPyr.push({ data: new Float32Array(gPyr[gPyr.length - 1].data), w: gPyr[gPyr.length - 1].w, h: gPyr[gPyr.length - 1].h });
  return lPyr;
}

function laplacianPyramidBlend(aRgb, bRgb, maskAlpha, w, h, levels = 4) {
  const ga = buildGaussianPyramid(aRgb, w, h, 3, levels);
  const gb = buildGaussianPyramid(bRgb, w, h, 3, levels);
  const gm = buildGaussianPyramid(maskAlpha, w, h, 1, ga.length);
  const la = buildLaplacianPyramid(ga, 3);
  const lb = buildLaplacianPyramid(gb, 3);
  const nLevels = Math.min(la.length, lb.length, gm.length);

  // Use full pyramid blend on low-frequency bands (smooth lighting continuity) and preserve HF detail.
  const blended = [];
  for (let l = 0; l < nLevels; l++) {
    const lw = la[l].w, lh = la[l].h;
    const out = new Float32Array(lw * lh * 3);
    const bandGain = l === nLevels - 1 ? 1.0 : 0.55 + (l / Math.max(1, nLevels - 1)) * 0.45;
    for (let p = 0; p < lw * lh; p++) {
      const m = clamp(gm[l].data[p] * bandGain, 0, 1);
      const inv = 1 - m;
      const i = p * 3;
      out[i] = la[l].data[i] * inv + lb[l].data[i] * m;
      out[i + 1] = la[l].data[i + 1] * inv + lb[l].data[i + 1] * m;
      out[i + 2] = la[l].data[i + 2] * inv + lb[l].data[i + 2] * m;
    }
    blended.push({ data: out, w: lw, h: lh });
  }

  let cur = blended[nLevels - 1].data;
  for (let l = nLevels - 2; l >= 0; l--) {
    const target = blended[l];
    const up = upsampleTo(cur, blended[l + 1].w, blended[l + 1].h, target.w, target.h, 3);
    const next = new Float32Array(target.w * target.h * 3);
    for (let i = 0; i < next.length; i++) next[i] = up[i] + target.data[i];
    cur = next;
  }
  return cur;
}

// --- Statistics, Texture Estimation, Color/Contrast/Grain Helpers ---

function getMaskBounds(mask, w, h, pad = 0) {
  let x0 = w, y0 = h, x1 = -1, y1 = -1, count = 0;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      if (mask[row + x]) {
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
    w: x1 - x0 + 1,
    h: y1 - y0 + 1,
    count,
  };
}

function makeRng(seed = 1337) {
  let t = seed >>> 0;
  return () => {
    t += 0x6d2b79f5;
    let r = Math.imul(t ^ (t >>> 15), 1 | t);
    r ^= r + Math.imul(r ^ (r >>> 7), 61 | r);
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296 - 0.5;
  };
}

function meanStd(arr) {
  if (!arr.length) return { mean: 0, std: 1 };
  let s = 0;
  for (const v of arr) s += v;
  const mean = s / arr.length;
  let v = 0;
  for (const x of arr) v += (x - mean) ** 2;
  return { mean, std: Math.sqrt(v / arr.length) };
}

function collectChannelStats(rgb, maskOrDist, w, h, pred) {
  const r = [], g = [], b = [], lums = [], grads = [], noise = [];
  const L = [], A = [], B = [], S = [], V = [];
  const ringPixels = [];
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const p = y * w + x;
      if (!pred(p, maskOrDist[p])) continue;
      const i = p * 3;
      const rv = rgb[i], gv = rgb[i + 1], bv = rgb[i + 2];
      r.push(rv); g.push(gv); b.push(bv);
      const lum = lumAt(rgb, i);
      lums.push(lum);
      const grad = (
        Math.abs(rv - rgb[i + 3]) + Math.abs(gv - rgb[i + 4]) + Math.abs(bv - rgb[i + 5]) +
        Math.abs(rv - rgb[i + w * 3]) + Math.abs(gv - rgb[i + w * 3 + 1]) + Math.abs(bv - rgb[i + w * 3 + 2])
      ) / 6;
      grads.push(grad);
      const lap = lum - 0.25 * (lumAt(rgb, i - 3) + lumAt(rgb, i + 3) + lumAt(rgb, i - w * 3) + lumAt(rgb, i + w * 3));
      noise.push(Math.abs(lap));
      const [lv, av, bvv] = rgbToLab(rv, gv, bv);
      L.push(lv); A.push(av); B.push(bvv);
      const [, sv, vv] = rgbToHsv(rv, gv, bv);
      S.push(sv); V.push(vv);
      if (grad < 18) ringPixels.push({ x, y, hp: [
        rv - 0.25 * (rgb[i - 3] + rgb[i + 3] + rgb[i - w * 3] + rgb[i + w * 3]),
        gv - 0.25 * (rgb[i - 2] + rgb[i + 4] + rgb[i - w * 3 + 1] + rgb[i + w * 3 + 1]),
        bv - 0.25 * (rgb[i - 1] + rgb[i + 5] + rgb[i - w * 3 + 2] + rgb[i + w * 3 + 2]),
      ] });
    }
  }
  const lumSorted = lums.slice().sort((a, bVal) => a - bVal);
  return {
    count: lums.length,
    rgb: [meanStd(r), meanStd(g), meanStd(b)],
    lab: [meanStd(L), meanStd(A), meanStd(B)],
    hsv: { s: meanStd(S), v: meanStd(V) },
    lum: meanStd(lums),
    medLum: lumSorted.length ? lumSorted[lumSorted.length >> 1] : 128,
    grad: meanStd(grads).mean,
    noise: meanStd(noise).mean,
    texExemplars: ringPixels,
  };
}

function buildHarmonicRef(rgb, maskBin, w, h, maxIters = 56) {
  const hw = w * h;
  const bg = new Float32Array(hw * 3);
  const inside = [];
  let sr = 0, sg = 0, sb = 0, cnt = 0;
  for (let p = 0; p < hw; p++) {
    const i = p * 3;
    if (!maskBin[p]) {
      bg[i] = rgb[i]; bg[i + 1] = rgb[i + 1]; bg[i + 2] = rgb[i + 2];
      sr += rgb[i]; sg += rgb[i + 1]; sb += rgb[i + 2]; cnt++;
    }
  }
  const mr = cnt ? sr / cnt : 128, mg = cnt ? sg / cnt : 128, mb = cnt ? sb / cnt : 128;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const p = y * w + x;
      if (!maskBin[p]) continue;
      const i = p * 3;
      bg[i] = mr; bg[i + 1] = mg; bg[i + 2] = mb;
      inside.push(p);
    }
  }
  for (let it = 0; it < maxIters; it++) {
    for (const p of inside) {
      const i = p * 3;
      for (let c = 0; c < 3; c++) {
        bg[i + c] = 0.25 * (bg[i - 3 + c] + bg[i + 3 + c] + bg[i - w * 3 + c] + bg[i + w * 3 + c]);
      }
    }
  }
  return bg;
}

function ssimMasked(a, b, mask, hw) {
  const C1 = (0.01 * 255) ** 2, C2 = (0.03 * 255) ** 2;
  let sx = 0, sy = 0, n = 0;
  for (let p = 0; p < hw; p++) {
    if (!mask[p]) continue;
    sx += lumAt(a, p * 3); sy += lumAt(b, p * 3); n++;
  }
  if (n < 4) return 1;
  const mx = sx / n, my = sy / n;
  let vx = 0, vy = 0, cov = 0;
  for (let p = 0; p < hw; p++) {
    if (!mask[p]) continue;
    const x = lumAt(a, p * 3) - mx;
    const y = lumAt(b, p * 3) - my;
    vx += x * x; vy += y * y; cov += x * y;
  }
  vx /= n; vy /= n; cov /= n;
  return ((2 * mx * my + C1) * (2 * cov + C2)) / ((mx * mx + my * my + C1) * (vx + vy + C2));
}

function psnrMasked(a, b, mask, hw) {
  let mse = 0, n = 0;
  for (let p = 0; p < hw; p++) {
    if (!mask[p]) continue;
    const i = p * 3;
    for (let c = 0; c < 3; c++) {
      const d = a[i + c] - b[i + c];
      mse += d * d;
      n++;
    }
  }
  if (!n) return 99.9;
  mse /= n;
  return mse <= 1e-6 ? 99.9 : Math.min(99.9, 10 * Math.log10((255 * 255) / mse));
}

function lpipsProxyMasked(a, b, mask, w, h) {
  let sum = 0, n = 0;
  for (const step of [1, 2, 4]) {
    let gErr = 0, cErr = 0, cnt = 0;
    for (let y = step; y < h - step; y += step) {
      for (let x = step; x < w - step; x += step) {
        const p = y * w + x;
        if (!mask[p]) continue;
        const i = p * 3, ir = (y * w + x + step) * 3, id = ((y + step) * w + x) * 3;
        gErr += (Math.abs(Math.abs(lumAt(a, ir) - lumAt(a, i)) - Math.abs(lumAt(b, ir) - lumAt(b, i))) +
                 Math.abs(Math.abs(lumAt(a, id) - lumAt(a, i)) - Math.abs(lumAt(b, id) - lumAt(b, i)))) / 255;
        cErr += (Math.abs(a[i] - b[i]) + Math.abs(a[i + 1] - b[i + 1]) + Math.abs(a[i + 2] - b[i + 2])) / (3 * 255);
        cnt++;
      }
    }
    if (cnt) { sum += 0.6 * (gErr / cnt) + 0.4 * (cErr / cnt); n++; }
  }
  return n ? sum / n : 0;
}

/**
 * Full 12-metric quality verification covering all restoration & Smart Unblend acceptance gates:
 * SSIM, PSNR, LPIPS (proxy), Residual Watermark Score, Artifact Score,
 * Edge Continuity, Edge Difference, Texture Consistency, Texture Difference,
 * Gradient Difference, Color Difference, Brightness Difference, Noise Difference, Visual Patch Score.
 */
function measureAllMetrics(origRgb, candRgb, binMask, refinedMask, w, h, opts = {}) {
  const hw = w * h;
  const dist = opts.dist || distanceFromMask(binMask, w, h);
  const bgField = opts.bgField || buildHarmonicRef(origRgb, binMask, w, h, 48);
  const q = verifyFrameQuality(origRgb, candRgb, dist, w, h, {
    expandPx: opts.expandPx ?? 3,
    modelRadius: opts.modelRadius ?? 6,
    skipGhostCheck: Boolean(opts.skipGhostCheck),
  });

  const ringInner = opts.expandPx ?? 3;
  const ring = collectChannelStats(candRgb, dist, w, h, (_, d) => d > ringInner && d <= ringInner + 10);
  const core = collectChannelStats(candRgb, binMask, w, h, (_, m) => m > 0);

  let origDot = 0, outDot = 0, origNorm = 0, coreN = 0;
  let coreTexSum = 0, ringTexSum = 0, coreTexN = 0, ringTexN = 0;
  let seamGradSum = 0, seamGradN = 0;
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
        Math.abs(candRgb[i] - candRgb[i + 3]) + Math.abs(candRgb[i + 1] - candRgb[i + 4]) + Math.abs(candRgb[i + 2] - candRgb[i + 5]) +
        Math.abs(candRgb[i] - candRgb[i + w * 3]) + Math.abs(candRgb[i + 1] - candRgb[i + w * 3 + 1]) + Math.abs(candRgb[i + 2] - candRgb[i + w * 3 + 2])
      ) / 6;
      if (binMask[p]) {
        for (let c = 0; c < 3; c++) {
          const od = origRgb[i + c] - bgField[i + c];
          const pd = candRgb[i + c] - bgField[i + c];
          origDot += od * od;
          outDot += od * pd;
          origNorm += Math.abs(od);
          coreN++;
        }
        coreTexSum += tex; coreTexN++;
      } else if (d > 2 && d <= 12) {
        ringTexSum += tex; ringTexN++;
      }
      if (d > 0 && d <= 3.5) {
        seamGradSum += g; seamGradN++;
      }
    }
  }

  const origContrast = coreN ? origNorm / coreN : 0;
  const ghostRatio = origDot > 1e-3 ? Math.max(0, outDot / origDot) : 0;
  const residualWatermarkScore = origContrast * ghostRatio;
  const coreTex = coreTexN ? coreTexSum / coreTexN : 0;
  const ringTex = ringTexN ? ringTexSum / ringTexN : coreTex;
  const textureDifference = Math.abs(coreTex - ringTex);
  const textureConsistency = 1 / (1 + textureDifference / 10);
  const gradientDifference = Math.abs(core.grad - ring.grad);
  const seamGrad = seamGradN ? seamGradSum / seamGradN : ring.grad;
  const edgeDifference = Math.abs(seamGrad - ring.grad);
  const edgeContinuity = 1 / (1 + edgeDifference / 10);

  const colorDifference = Math.sqrt(
    (core.rgb[0].mean - ring.rgb[0].mean) ** 2 +
    (core.rgb[1].mean - ring.rgb[1].mean) ** 2 +
    (core.rgb[2].mean - ring.rgb[2].mean) ** 2,
  ) / Math.sqrt(3);
  const brightnessDifference = Math.abs(core.lum.mean - ring.lum.mean);
  const noiseDifference = Math.abs(core.noise - ring.noise);

  const refBuf = Buffer.allocUnsafe(hw * 3);
  for (let i = 0; i < hw * 3; i++) refBuf[i] = clampByte(bgField[i]);
  const ssim = ssimMasked(candRgb, refBuf, refinedMask, hw);
  const psnr = psnrMasked(candRgb, refBuf, refinedMask, hw);
  const lpips = lpipsProxyMasked(candRgb, refBuf, refinedMask, w, h);

  // Normalized Visual Patch Score (0..1, higher is more invisible).
  const visPenalty =
    residualWatermarkScore / 18 +
    textureDifference / 10 +
    gradientDifference / 14 +
    edgeDifference / 14 +
    noiseDifference / 6 +
    colorDifference / 20 +
    brightnessDifference / 18;
  const visualPatchScore = clamp(1 - visPenalty / 4.2, 0, 1);

  return {
    ssim: Number(ssim.toFixed(5)),
    psnr: Number(psnr.toFixed(3)),
    lpips: Number(lpips.toFixed(5)),
    lpipsType: 'multi-scale-gradient-color-proxy',
    residualWatermarkScore: Number(residualWatermarkScore.toFixed(4)),
    artifactScore: Number(q.score.toFixed(4)),
    edgeContinuity: Number(edgeContinuity.toFixed(4)),
    edgeDifference: Number(edgeDifference.toFixed(4)),
    textureConsistency: Number(textureConsistency.toFixed(4)),
    textureDifference: Number(textureDifference.toFixed(4)),
    gradientDifference: Number(gradientDifference.toFixed(4)),
    colorDifference: Number(colorDifference.toFixed(4)),
    brightnessDifference: Number(brightnessDifference.toFixed(4)),
    noiseDifference: Number(noiseDifference.toFixed(4)),
    visualPatchScore: Number(visualPatchScore.toFixed(4)),
  };
}

function penaltyScore(m) {
  return (
    m.artifactScore * 1.4 +
    m.residualWatermarkScore * 1.3 +
    m.textureDifference * 1.2 +
    m.gradientDifference * 0.9 +
    m.edgeDifference * 0.9 +
    m.noiseDifference * 0.7 +
    m.colorDifference * 0.65 +
    m.brightnessDifference * 0.5 +
    m.lpips * 28 -
    m.ssim * 6 -
    Math.min(60, m.psnr) * 0.1
  );
}

const DEFAULT_THRESHOLDS = {
  textureDifference: 2.5,
  gradientDifference: 3.5,
  edgeDifference: 3.0,
  noiseDifference: 1.5,
  colorDifference: 5.0,
  brightnessDifference: 4.5,
};

function exceedsBlendThreshold(m, thr = DEFAULT_THRESHOLDS) {
  const failing = [];
  if (m.textureDifference > thr.textureDifference) failing.push(`textureDiff=${m.textureDifference}`);
  if (m.gradientDifference > thr.gradientDifference) failing.push(`gradDiff=${m.gradientDifference}`);
  if (m.edgeDifference > thr.edgeDifference) failing.push(`edgeDiff=${m.edgeDifference}`);
  if (m.noiseDifference > thr.noiseDifference) failing.push(`noiseDiff=${m.noiseDifference}`);
  if (m.colorDifference > thr.colorDifference) failing.push(`colorDiff=${m.colorDifference}`);
  if (m.brightnessDifference > thr.brightnessDifference) failing.push(`brightDiff=${m.brightnessDifference}`);
  if (m.residualWatermarkScore > 6.5) failing.push(`residual=${m.residualWatermarkScore}`);
  if (m.artifactScore > 8.0) failing.push(`artifact=${m.artifactScore}`);
  if (m.visualPatchScore < 0.72) failing.push(`visualScore=${m.visualPatchScore}`);
  return failing;
}

/**
 * Single pass of the invisible-restoration blending pipeline:
 * Poisson -> Multi-Band Laplacian Pyramid -> RGB/LAB/HSV Color Transfer ->
 * Brightness/Contrast -> Texture Synthesis from surrounding ring -> Grain/Noise Match ->
 * Edge Continuity -> Halo/Seam/8x8 Block Removal -> HF Preservation -> Hard Mask Lock.
 */
function runSingleBlendPass(origRgb, baseRgb, binMask, refinedMask, alpha, dist, insideList, w, h, expandPx, strength, seed, analysis = null) {
  const hw = w * h;
  const ring = collectChannelStats(baseRgb, dist, w, h, (_, d) => d > expandPx && d <= expandPx + 10);

  // Exemplar-based directional PatchMatch texture synthesis for denim/fabric/wood/repeated textures.
  let synthRgb = baseRgb;
  let patchMatchInfo = null;
  if (analysis?.isRepeatedTexture || analysis?.fabricMode) {
    patchMatchInfo = texture.patchMatchSynthesize(baseRgb, binMask, w, h, analysis, {
      expandPx,
      strength: clamp(strength * (analysis.fabricMode ? 0.95 : 0.78), 0.35, 1.0),
      iters: analysis.fabricMode ? 4 : 3,
      seed,
    });
    if (patchMatchInfo.applied) synthRgb = patchMatchInfo.rgb;
  }

  const baseFloat = new Float32Array(hw * 3);
  for (let i = 0; i < hw * 3; i++) baseFloat[i] = synthRgb[i];

  const edgeDampAt = (p) => {
    const i = p * 3;
    const g = (
      Math.abs(baseRgb[i + 3] - baseRgb[i - 3]) + Math.abs(baseRgb[i + 4] - baseRgb[i - 2]) + Math.abs(baseRgb[i + 5] - baseRgb[i - 1]) +
      Math.abs(baseRgb[i + w * 3] - baseRgb[i - w * 3]) + Math.abs(baseRgb[i + w * 3 + 1] - baseRgb[i - w * 3 + 1]) + Math.abs(baseRgb[i + w * 3 + 2] - baseRgb[i - w * 3 + 2])
    ) / 6;
    return 1 / (1 + (g / 14) ** 2);
  };

  // Step 3: Gradient-Domain Poisson Blending (anchored strictly to untouched boundary ring).
  const poisson = new Float32Array(baseFloat);
  if (insideList.length && ring.lum.std < 45) {
    const iters = Math.min(36, Math.max(16, Math.round(24 * strength)));
    const lapTarget = new Float32Array(insideList.length * 3);
    for (let k = 0; k < insideList.length; k++) {
      const i = insideList[k] * 3;
      for (let c = 0; c < 3; c++) {
        lapTarget[k * 3 + c] = 4 * synthRgb[i + c] - (synthRgb[i - 3 + c] + synthRgb[i + 3 + c] + synthRgb[i - w * 3 + c] + synthRgb[i + w * 3 + c]);
      }
    }
    for (let it = 0; it < iters; it++) {
      for (let k = 0; k < insideList.length; k++) {
        const i = insideList[k] * 3;
        for (let c = 0; c < 3; c++) {
          const v = 0.25 * (poisson[i - 3 + c] + poisson[i + 3 + c] + poisson[i - w * 3 + c] + poisson[i + w * 3 + c] + lapTarget[k * 3 + c]);
          poisson[i + c] = clamp(v, 0, 255);
        }
      }
    }
  }

  // Step 4: Multi-Band Laplacian Pyramid Blending (preserves HF texture while matching LF illumination).
  const work = laplacianPyramidBlend(baseFloat, poisson, alpha, w, h, 4);

  // Steps 5, 6, 7: Local Color Transfer matching RGB + LAB + HSV stats, Brightness, and Contrast.
  const coreBuf = Buffer.from(Array.from(work, clampByte));
  const core = collectChannelStats(coreBuf, binMask, w, h, (_, m) => m > 0);
  if (ring.count >= 20 && core.count >= 12 && ring.lum.std < 48) {
    const smoothStr = (1 / (1 + (ring.grad / 11) ** 2)) * strength;
    const dLumMed = clamp(ring.medLum - core.medLum, -12, 12);
    const satRatio = core.hsv.s.std > 0.02 ? clamp(ring.hsv.s.std / core.hsv.s.std, 0.85, 1.15) : 1;
    const contrastRatio = core.lum.std > 2 ? clamp(ring.lum.std / core.lum.std, 0.84, 1.16) : 1;

    for (const p of insideList) {
      const i = p * 3;
      // Apply RGB/LAB/HSV transfer cleanly inside the original repair mask (alpha=1 core)
      // so already-clean outer expansion pixels never develop a double-border halo.
      const colorWgt = binMask[p] ? smoothStr * edgeDampAt(p) : smoothStr * edgeDampAt(p) * alpha[p] * 0.15;
      if (colorWgt < 0.01) continue;
      const wgt = colorWgt;

      // RGB mean/std transfer
      let nr = work[i], ng = work[i + 1], nb = work[i + 2];
      for (let c = 0; c < 3; c++) {
        const ratio = core.rgb[c].std > 2 ? clamp(ring.rgb[c].std / core.rgb[c].std, 0.86, 1.14) : 1;
        const delta = clamp(ring.rgb[c].mean - core.rgb[c].mean, -12, 12);
        const transferred = core.rgb[c].mean + (work[i + c] - core.rgb[c].mean) * ratio + delta;
        if (c === 0) nr = nr * 0.5 + transferred * 0.5;
        else if (c === 1) ng = ng * 0.5 + transferred * 0.5;
        else nb = nb * 0.5 + transferred * 0.5;
      }

      // LAB transfer (perceptual L*, a*, b* alignment)
      let [L, aLab, bLab] = rgbToLab(nr, ng, nb);
      const lRatio = core.lab[0].std > 1.5 ? clamp(ring.lab[0].std / core.lab[0].std, 0.86, 1.14) : 1;
      const aRatio = core.lab[1].std > 1 ? clamp(ring.lab[1].std / core.lab[1].std, 0.88, 1.12) : 1;
      const bRatio = core.lab[2].std > 1 ? clamp(ring.lab[2].std / core.lab[2].std, 0.88, 1.12) : 1;
      L = clamp(core.lab[0].mean + (L - core.lab[0].mean) * lRatio + clamp(ring.lab[0].mean - core.lab[0].mean, -7, 7), 0, 100);
      aLab = core.lab[1].mean + (aLab - core.lab[1].mean) * aRatio + clamp(ring.lab[1].mean - core.lab[1].mean, -6, 6);
      bLab = core.lab[2].mean + (bLab - core.lab[2].mean) * bRatio + clamp(ring.lab[2].mean - core.lab[2].mean, -6, 6);
      [nr, ng, nb] = labToRgb(L, aLab, bLab);

      // HSV saturation/value gentle balance
      let [hh, ss, vv] = rgbToHsv(nr, ng, nb);
      ss = clamp(core.hsv.s.mean + (ss - core.hsv.s.mean) * satRatio + clamp(ring.hsv.s.mean - core.hsv.s.mean, -0.05, 0.05), 0, 1);
      vv = clamp(vv + (dLumMed / 255) * 0.35 + (vv - core.hsv.v.mean) * (contrastRatio - 1) * 0.35, 0, 1);
      [nr, ng, nb] = hsvToRgb(hh, ss, vv);

      work[i] = work[i] * (1 - wgt) + nr * wgt;
      work[i + 1] = work[i + 1] * (1 - wgt) + ng * wgt;
      work[i + 2] = work[i + 2] * (1 - wgt) + nb * wgt;
    }

    // Match Black Level, Gamma, and Local CDF Histogram (critical for black denim / dark fabric).
    texture.matchLocalHistogramAndTone(work, baseRgb, binMask, dist, w, h, expandPx, strength, edgeDampAt);
  }

  // Steps 8 & 9: Estimate surrounding texture & synthesize matching HF texture from ring exemplars.
  // Skip random per-pixel HF scattering when coherent PatchMatch already reconstructed the weave/grain!
  const texNowBuf = Buffer.from(Array.from(work, clampByte));
  const coreTexNow = collectChannelStats(texNowBuf, binMask, w, h, (_, m) => m > 0);
  const hfDeficit = Math.max(0, ring.noise - coreTexNow.noise);
  if (!patchMatchInfo?.applied && hfDeficit > 0.2 && ring.texExemplars.length >= 16) {
    const texScale = clamp((hfDeficit / Math.max(0.5, ring.noise)) * 1.15 * strength, 0.15, 1.1);
    const rng = makeRng(seed + 101);
    for (const p of insideList) {
      const i = p * 3;
      const ex = ring.texExemplars[Math.floor((rng() + 0.5) * ring.texExemplars.length) % ring.texExemplars.length];
      const gate = alpha[p] * edgeDampAt(p) * texScale;
      work[i] += ex.hp[0] * gate;
      work[i + 1] += ex.hp[1] * gate;
      work[i + 2] += ex.hp[2] * gate;
    }
  }

  // Steps 10 & 11: Restore natural film grain & match local noise sigma.
  const grainBuf = Buffer.from(Array.from(work, clampByte));
  const coreGrain = collectChannelStats(grainBuf, binMask, w, h, (_, m) => m > 0);
  const noiseGap = Math.max(0, ring.noise - coreGrain.noise);
  if (noiseGap > 0.18 && ring.noise < 14) {
    const rng = makeRng(seed * 733 + 19);
    const amp = Math.min(4.0, noiseGap * 1.75 * strength);
    for (const p of insideList) {
      const i = p * 3;
      const g = rng() * amp * alpha[p] * edgeDampAt(p);
      work[i] += g; work[i + 1] += g; work[i + 2] += g;
    }
  }

  // Steps 12, 13, 14: Preserve edges, smoothly repair seam continuity (peaking at alpha=0.5 with zero cliff),
  // and recover any micro-detail lost to blending (never smooth!).
  const snap = new Float32Array(work);
  const s2 = 2 * 11 * 11;
  const offs = [-3, 3, -w * 3, w * 3];
  for (const p of insideList) {
    const a = alpha[p];
    const i = p * 3;
    const seamWgt = 4 * a * (1 - a) * (1 - edgeDampAt(p) * 0.35);
    if (seamWgt > 0.04) {
      const r0 = snap[i], g0 = snap[i + 1], b0 = snap[i + 2];
      let sr = r0 * 0.45, sg = g0 * 0.45, sb = b0 * 0.45, sw = 0.45;
      for (const off of offs) {
        const j = i + off;
        const dr = snap[j] - r0, dg = snap[j + 1] - g0, db = snap[j + 2] - b0;
        const wgt = Math.exp(-((dr * dr + dg * dg + db * db) / 3) / s2);
        sr += snap[j] * wgt; sg += snap[j + 1] * wgt; sb += snap[j + 2] * wgt; sw += wgt;
      }
      work[i] = r0 * (1 - seamWgt) + (sr / sw) * seamWgt;
      work[i + 1] = g0 * (1 - seamWgt) + (sg / sw) * seamWgt;
      work[i + 2] = b0 * (1 - seamWgt) + (sb / sw) * seamWgt;
    }
    if (binMask[p] && coreGrain.noise < ring.noise * 0.95) {
      const amt = Math.min(0.45, 0.22 * strength);
      for (let c = 0; c < 3; c++) {
        const blur = 0.25 * (snap[i - 3 + c] + snap[i + 3 + c] + snap[i - w * 3 + c] + snap[i + w * 3 + c]);
        const hi = clamp(snap[i + c] - blur, -6, 6);
        work[i + c] += hi * amt;
      }
    }
  }

  // Steps 15 & 16: Halo & seam removal (2nd-order 8-neighbor outlier clamp).
  const nb = [-w - 1, -w, -w + 1, -1, 1, w - 1, w, w + 1];
  const arr = new Float32Array(8);
  for (const p of insideList) {
    const i = p * 3;
    for (let c = 0; c < 3; c++) {
      for (let k = 0; k < 8; k++) arr[k] = work[(p + nb[k]) * 3 + c];
      arr.sort();
      work[i + c] = clamp(work[i + c], arr[1] - 2, arr[6] + 2);
    }
  }

  // Step 17: 8x8 compression block artifact removal strictly along block boundaries inside mask.
  for (const p of insideList) {
    const y = (p / w) | 0;
    const x = p - y * w;
    if (x < 2 || y < 2 || x >= w - 2 || y >= h - 2) continue;
    const i = p * 3;
    if (x % 8 === 0) {
      for (let c = 0; c < 3; c++) {
        const stepB = Math.abs(work[i + c] - work[i - 3 + c]);
        const stepI = 0.5 * (Math.abs(work[i + 3 + c] - work[i + c]) + Math.abs(work[i - 3 + c] - work[i - 6 + c]));
        if (stepB > 3 && stepB > stepI * 1.9) {
          const avg = 0.5 * (work[i + c] + work[i - 3 + c]);
          work[i + c] = work[i + c] * 0.65 + avg * 0.35;
          work[i - 3 + c] = work[i - 3 + c] * 0.65 + avg * 0.35;
        }
      }
    }
    if (y % 8 === 0) {
      for (let c = 0; c < 3; c++) {
        const stepB = Math.abs(work[i + c] - work[i - w * 3 + c]);
        const stepI = 0.5 * (Math.abs(work[i + w * 3 + c] - work[i + c]) + Math.abs(work[i - w * 3 + c] - work[i - w * 6 + c]));
        if (stepB > 3 && stepB > stepI * 1.9) {
          const avg = 0.5 * (work[i + c] + work[i - w * 3 + c]);
          work[i + c] = work[i + c] * 0.65 + avg * 0.35;
          work[i - w * 3 + c] = work[i - w * 3 + c] * 0.65 + avg * 0.35;
        }
      }
    }
  }

  // Final hard mask lock: every pixel outside refinedMask stays byte-for-byte identical to baseRgb.
  const outRgb = Buffer.from(baseRgb);
  for (let p = 0; p < hw; p++) {
    const a = alpha[p];
    if (a <= 0) continue;
    const i = p * 3;
    const inv = 1 - a;
    for (let c = 0; c < 3; c++) {
      outRgb[i + c] = a >= 1 ? clampByte(work[i + c]) : clampByte(baseRgb[i + c] * inv + work[i + c] * a);
    }
  }
  return outRgb;
}

function makeRingRng(seed = 2027) {
  let t = seed >>> 0;
  return () => {
    t += 0x6d2b79f5;
    let r = Math.imul(t ^ (t >>> 15), 1 | t);
    r ^= r + Math.imul(r ^ (r >>> 7), 61 | r);
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296 - 0.5;
  };
}

function bandStats(rgb, dist, w, h, pred) {
  let sr = 0, sg = 0, sb = 0, sl = 0, noiseSum = 0, n = 0;
  const lums = [];
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const p = y * w + x;
      if (!pred(p, dist[p])) continue;
      const i = p * 3;
      const l = lumAt(rgb, i);
      sr += rgb[i]; sg += rgb[i + 1]; sb += rgb[i + 2];
      sl += l;
      lums.push(l);
      const lap = l - 0.25 * (lumAt(rgb, i - 3) + lumAt(rgb, i + 3) + lumAt(rgb, i - w * 3) + lumAt(rgb, i + w * 3));
      noiseSum += Math.abs(lap);
      n++;
    }
  }
  lums.sort((a, b) => a - b);
  return {
    count: n,
    meanRgb: n ? [sr / n, sg / n, sb / n] : [128, 128, 128],
    meanLum: n ? sl / n : 128,
    medLum: n ? lums[lums.length >> 1] : 128,
    noise: n ? noiseSum / n : 0,
  };
}

function logPostprocessStats(s) {
  console.log(`Repair Core Pixels: ${s.repairCorePixels}`);
  console.log(`Seam Ring Pixels: ${s.seamRingPixels}`);
  console.log(`Outside Pixels: ${s.outsidePixels}`);
  console.log(`Core Modified Pixels: ${s.coreModifiedPixels}`);
  console.log(`Ring Modified Pixels: ${s.ringModifiedPixels}`);
  console.log(`Texture Difference Before: ${s.textureDiffBefore}`);
  console.log(`Texture Difference After: ${s.textureDiffAfter}`);
  console.log(`Gradient Difference: ${s.gradientDifference}`);
  console.log(`Noise Difference: ${s.noiseDifference}`);
  console.log(`Visual Patch Score: ${s.visualPatchScore}`);
  console.log(`Postprocess Accepted: ${s.accepted}`);
  console.log(`Postprocess Reverted: ${s.reverted}`);
}

/**
 * 3-Zone Seam-Ring-Only Local Post-Processing:
 *   ZONE 1 — Repair Core (binMask === 1): 100% untouched original LaMa output (ZERO changes).
 *   ZONE 2 — Seam Ring (0 < dist <= 2..4 px adaptive): Poisson blending, cosine feather,
 *            gradient matching, color matching, brightness matching, noise matching,
 *            and edge continuity repair ONLY inside this thin ring.
 *   ZONE 3 — Outside Mask (dist > ringWidth): ZERO pixel modification.
 *
 * Automatically discards post-processing and restores raw LaMa output if ANY of
 * Texture Difference, Gradient Difference, Noise Difference, Edge Difference,
 * or Visual Patch Score becomes worse.
 */
function localPostProcess(origRgb, baseRgb, rawMask, w, h, opts = {}) {
  const hw = w * h;
  const binMask = new Uint8Array(hw);
  let repairCorePixels = 0;
  for (let p = 0; p < hw; p++) {
    if (rawMask[p] > 0) {
      binMask[p] = 1;
      repairCorePixels++;
    }
  }
  const bounds = getMaskBounds(binMask, w, h, 0);
  if (!bounds) {
    return {
      rgb: Buffer.from(baseRgb),
      refinedMask: binMask,
      alpha: new Float32Array(hw),
      expandPx: 0,
      iterations: 0,
      converged: true,
      accepted: false,
      reverted: false,
      reason: 'empty-mask',
      before: null,
      after: null,
      zoneStats: {
        repairCorePixels: 0,
        seamRingPixels: 0,
        outsidePixels: hw,
        coreModifiedPixels: 0,
        ringModifiedPixels: 0,
      },
    };
  }

  // Adaptive thin Seam Ring width: strictly 2-4 pixels.
  const minDim = Math.min(bounds.w, bounds.h);
  const ringWidth = opts.ringWidth !== undefined
    ? clamp(Math.round(opts.ringWidth), 2, 4)
    : opts.expandPx !== undefined
      ? clamp(Math.round(opts.expandPx), 2, 4)
      : clamp(Math.round(minDim * 0.05) + 1, 2, 4);

  const dist = distanceFromMask(binMask, w, h);
  const refinedMask = new Uint8Array(hw);
  const seamMask = new Uint8Array(hw);
  const alpha = new Float32Array(hw);
  const seamPixels = [];
  let seamRingPixels = 0;
  let outsidePixels = 0;

  for (let p = 0; p < hw; p++) {
    const d = dist[p];
    if (binMask[p]) {
      // ZONE 1: Repair Core — protected, untouched.
      refinedMask[p] = 1;
      alpha[p] = 0;
    } else if (d > 0 && d <= ringWidth) {
      // ZONE 2: Seam Ring (2-4 px).
      refinedMask[p] = 1;
      seamMask[p] = 1;
      // Smooth cosine feather falling cleanly from 1 near core border to 0 at outer Zone 3 edge.
      alpha[p] = 0.5 * (1 + Math.cos(Math.PI * Math.min(1, d / (ringWidth + 0.5))));
      seamRingPixels++;
      const y = (p / w) | 0;
      const x = p - y * w;
      if (x > 0 && y > 0 && x < w - 1 && y < h - 1) seamPixels.push(p);
    } else {
      // ZONE 3: Outside Mask — zero changes.
      outsidePixels++;
    }
  }

  const bgField = buildHarmonicRef(origRgb, refinedMask, w, h, 48);
  const before = measureAllMetrics(origRgb, baseRgb, binMask, refinedMask, w, h, {
    dist,
    bgField,
    expandPx: ringWidth,
    skipGhostCheck: opts.skipGhostCheck,
  });

  // Working copy initialized strictly from raw LaMa output (`baseRgb`).
  const work = new Float32Array(hw * 3);
  for (let i = 0; i < hw * 3; i++) work[i] = baseRgb[i];

  // Edge damping preserves sharp contours / folds / denim stitching / flower petal edges inside the ring.
  const edgeDampAt = (p) => {
    const i = p * 3;
    const g = (
      Math.abs(baseRgb[i + 3] - baseRgb[i - 3]) + Math.abs(baseRgb[i + 4] - baseRgb[i - 2]) + Math.abs(baseRgb[i + 5] - baseRgb[i - 1]) +
      Math.abs(baseRgb[i + w * 3] - baseRgb[i - w * 3]) + Math.abs(baseRgb[i + w * 3 + 1] - baseRgb[i - w * 3 + 1]) + Math.abs(baseRgb[i + w * 3 + 2] - baseRgb[i - w * 3 + 2])
    ) / 6;
    return 1 / (1 + (g / 14) ** 2);
  };

  // Measure immediate Zone 1 inner border (just inside core) and Zone 3 outer border (just outside ring).
  const innerBorder = bandStats(baseRgb, dist, w, h, (p) => {
    if (!binMask[p]) return false;
    return !binMask[p - 1] || !binMask[p + 1] || !binMask[p - w] || !binMask[p + w];
  });
  const outerBorder = bandStats(baseRgb, dist, w, h, (_, d) => d > ringWidth && d <= ringWidth + 4);
  const ringBefore = bandStats(baseRgb, dist, w, h, (p) => seamMask[p] === 1);

  if (seamPixels.length) {
    // 1. Poisson Blending (strictly inside Zone 2; Zone 1 core border & Zone 3 outer border stay fixed!).
    const poisson = new Float32Array(work);
    const iters = 32;
    for (let it = 0; it < iters; it++) {
      for (const p of seamPixels) {
        const i = p * 3;
        for (let c = 0; c < 3; c++) {
          poisson[i + c] = 0.25 * (
            poisson[i - 3 + c] + poisson[i + 3 + c] +
            poisson[i - w * 3 + c] + poisson[i + w * 3 + c]
          );
        }
      }
    }

    // 2. Gradient matching + Poisson blend strictly inside Zone 2 (smooth cosine bell peaking inside ring).
    for (const p of seamPixels) {
      const i = p * 3;
      const t = dist[p] / ringWidth; // 0..1 across seam ring
      // Smooth sine arch vanishes at Zone 1 (0) and Zone 3 (1), eliminating border cliffs.
      const ringArch = Math.sin(Math.PI * clamp(t, 0, 1));
      const mix = clamp(0.75 * ringArch * edgeDampAt(p) + 0.25 * alpha[p] * edgeDampAt(p), 0, 0.92);
      for (let c = 0; c < 3; c++) {
        const target = poisson[i + c];
        work[i + c] = baseRgb[i + c] * (1 - mix) + target * mix;
      }
    }

    // 3. Color & Brightness Matching strictly inside Zone 2 toward midpoint of inner & outer borders.
    if (innerBorder.count >= 6 && outerBorder.count >= 6) {
      const targetRgb = [0, 1, 2].map((c) => 0.5 * (innerBorder.meanRgb[c] + outerBorder.meanRgb[c]));
      const targetLum = 0.5 * (innerBorder.medLum + outerBorder.medLum);
      const dRgb = [0, 1, 2].map((c) => clamp(targetRgb[c] - ringBefore.meanRgb[c], -6, 6));
      const dLum = clamp(targetLum - ringBefore.medLum, -6, 6);
      for (const p of seamPixels) {
        const i = p * 3;
        const t = dist[p] / ringWidth;
        const wgt = Math.sin(Math.PI * clamp(t, 0, 1)) * edgeDampAt(p) * 0.6;
        for (let c = 0; c < 3; c++) {
          work[i + c] += (dRgb[c] * 0.65 + dLum * 0.35) * wgt;
        }
      }
    }

    // 4. Edge Continuity repair strictly inside Zone 2 (ultra-light bilateral filter only on seam ring).
    const snap = new Float32Array(work);
    const s2 = 2 * 10 * 10;
    const offs = [-3, 3, -w * 3, w * 3];
    for (const p of seamPixels) {
      const i = p * 3;
      const t = dist[p] / ringWidth;
      const wRing = Math.sin(Math.PI * clamp(t, 0, 1)) * 0.55;
      if (wRing < 0.05) continue;
      const r0 = snap[i], g0 = snap[i + 1], b0 = snap[i + 2];
      let sr = r0 * 0.5, sg = g0 * 0.5, sb = b0 * 0.5, sw = 0.5;
      for (const off of offs) {
        const j = i + off;
        const dr = snap[j] - r0, dg = snap[j + 1] - g0, db = snap[j + 2] - b0;
        const wgt = Math.exp(-((dr * dr + dg * dg + db * db) / 3) / s2);
        sr += snap[j] * wgt; sg += snap[j + 1] * wgt; sb += snap[j + 2] * wgt; sw += wgt;
      }
      work[i] = r0 * (1 - wRing) + (sr / sw) * wRing;
      work[i + 1] = g0 * (1 - wRing) + (sg / sw) * wRing;
      work[i + 2] = b0 * (1 - wRing) + (sb / sw) * wRing;
    }

    // 5. Noise Matching strictly inside Zone 2 (restore grain only if ring became smoother than neighbors).
    const targetNoise = Math.max(innerBorder.noise, outerBorder.noise);
    const ringAfterBuf = Buffer.from(baseRgb);
    for (const p of seamPixels) {
      const i = p * 3;
      ringAfterBuf[i] = clampByte(work[i]);
      ringAfterBuf[i + 1] = clampByte(work[i + 1]);
      ringAfterBuf[i + 2] = clampByte(work[i + 2]);
    }
    const ringNow = bandStats(ringAfterBuf, dist, w, h, (p) => seamMask[p] === 1);
    const noiseGap = Math.max(0, targetNoise - ringNow.noise);
    if (noiseGap > 0.15 && targetNoise < 14) {
      const rng = makeRingRng((opts.frameIndex || 0) * 977 + 29);
      const amp = Math.min(3.0, noiseGap * 1.6);
      for (const p of seamPixels) {
        const i = p * 3;
        const t = dist[p] / ringWidth;
        const g = rng() * amp * Math.sin(Math.PI * clamp(t, 0, 1)) * edgeDampAt(p);
        work[i] += g; work[i + 1] += g; work[i + 2] += g;
      }
    }
  }

  // Final strict 3-zone assembly:
  //   ZONE 1 (Repair Core): byte-for-byte `baseRgb` (raw LaMa output)
  //   ZONE 2 (Seam Ring):   cosine-feathered blended seam pixels
  //   ZONE 3 (Outside):     byte-for-byte `baseRgb` (untouched original)
  const outRgb = Buffer.from(baseRgb);
  let ringModifiedPixels = 0;
  for (const p of seamPixels) {
    const i = p * 3;
    let changed = false;
    for (let c = 0; c < 3; c++) {
      const v = clampByte(work[i + c]);
      if (v !== outRgb[i + c]) changed = true;
      outRgb[i + c] = v;
    }
    if (changed) ringModifiedPixels++;
  }

  // Safety verification: Repair Core must have EXACTLY 0 modified pixels.
  let coreModifiedPixels = 0;
  for (let p = 0; p < hw; p++) {
    if (!binMask[p]) continue;
    const i = p * 3;
    if (outRgb[i] !== baseRgb[i] || outRgb[i + 1] !== baseRgb[i + 1] || outRgb[i + 2] !== baseRgb[i + 2]) {
      coreModifiedPixels++;
    }
  }

  // Auto Quality Check: compare ALL 5 required metrics before vs after.
  // If ANY metric becomes worse than before post-processing, discard and keep raw LaMa output!
  const after = measureAllMetrics(origRgb, outRgb, binMask, refinedMask, w, h, {
    dist,
    bgField,
    expandPx: ringWidth,
    skipGhostCheck: opts.skipGhostCheck,
  });
  const eps = 1e-4;
  const regressions = [];
  if (after.textureDifference > before.textureDifference + eps) regressions.push('texture');
  if (after.gradientDifference > before.gradientDifference + eps) regressions.push('gradient');
  if (after.noiseDifference > before.noiseDifference + eps) regressions.push('noise');
  if (after.edgeDifference > before.edgeDifference + eps) regressions.push('edge');
  if (after.visualPatchScore < before.visualPatchScore - eps) regressions.push('visualPatchScore');

  const reverted = regressions.length > 0 || coreModifiedPixels > 0;
  const accepted = !reverted;
  const finalRgb = reverted ? Buffer.from(baseRgb) : outRgb;
  const finalAfter = reverted ? before : after;
  const finalRingMod = reverted ? 0 : ringModifiedPixels;

  const zoneStats = {
    repairCorePixels,
    seamRingPixels,
    outsidePixels,
    coreModifiedPixels,
    ringModifiedPixels: finalRingMod,
    textureDiffBefore: before.textureDifference,
    textureDiffAfter: finalAfter.textureDifference,
    gradientDifference: finalAfter.gradientDifference,
    noiseDifference: finalAfter.noiseDifference,
    visualPatchScore: finalAfter.visualPatchScore,
    accepted,
    reverted,
  };
  if (!opts.silent) logPostprocessStats(zoneStats);

  return {
    rgb: finalRgb,
    refinedMask,
    alpha,
    expandPx: ringWidth,
    iterations: 1,
    converged: accepted,
    accepted,
    reverted,
    reason: reverted ? `reverted(${regressions.join(',') || 'core-lock'})` : 'seam-ring-blended',
    before,
    after: finalAfter,
    zoneStats,
  };
}

module.exports = {
  rgbToLab,
  labToRgb,
  rgbToHsv,
  hsvToRgb,
  laplacianPyramidBlend,
  localPostProcess,
  measureAllMetrics,
  penaltyScore,
  DEFAULT_THRESHOLDS,
};
