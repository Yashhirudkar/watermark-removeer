const fs = require('fs/promises');
const path = require('path');
const sharp = require('sharp');
const video = require('./video');

function harmonicBg(rgb, w, h, iters = 140) {
  const bg = new Float32Array(w * h * 3);
  for (let i = 0; i < rgb.length; i++) bg[i] = rgb[i];
  for (let y = 1; y < h - 1; y++) {
    const ty = y / (h - 1);
    for (let x = 1; x < w - 1; x++) {
      const tx = x / (w - 1);
      const i = (y * w + x) * 3;
      for (let c = 0; c < 3; c++) {
        bg[i + c] = 0.5 * (
          (1 - tx) * rgb[y * w * 3 + c] + tx * rgb[(y * w + w - 1) * 3 + c] +
          (1 - ty) * rgb[x * 3 + c] + ty * rgb[((h - 1) * w + x) * 3 + c]
        );
      }
    }
  }
  for (let it = 0; it < iters; it++) {
    for (let y = 1; y < h - 1; y++) {
      const row = y * w;
      for (let x = 1; x < w - 1; x++) {
        const i = (row + x) * 3;
        for (let c = 0; c < 3; c++) {
          bg[i + c] = 0.25 * (bg[i - 3 + c] + bg[i + 3 + c] + bg[i - w * 3 + c] + bg[i + w * 3 + c]);
        }
      }
    }
  }
  return bg;
}

function borderRoughness(rgb, w, h) {
  let sum = 0, n = 0;
  for (let x = 1; x < w; x++) {
    for (const y of [0, 1, h - 2, h - 1]) {
      const i = (y * w + x) * 3, j = (y * w + x - 1) * 3;
      sum += Math.abs(rgb[i] - rgb[j]) + Math.abs(rgb[i + 1] - rgb[j + 1]) + Math.abs(rgb[i + 2] - rgb[j + 2]);
      n++;
    }
  }
  for (let y = 1; y < h; y++) {
    for (const x of [0, 1, w - 2, w - 1]) {
      const i = (y * w + x) * 3, j = ((y - 1) * w + x) * 3;
      sum += Math.abs(rgb[i] - rgb[j]) + Math.abs(rgb[i + 1] - rgb[j + 1]) + Math.abs(rgb[i + 2] - rgb[j + 2]);
      n++;
    }
  }
  return sum / n;
}

function quantile(sorted, q) {
  return sorted[Math.min(sorted.length - 1, Math.max(0, Math.floor(sorted.length * q)))];
}

function unblendRegion(box, W, H, pad = 10) {
  let x = Math.max(0, Math.floor(box.x - pad)) & ~1;
  let y = Math.max(0, Math.floor(box.y - pad)) & ~1;
  let r = Math.min(W, Math.ceil(box.x + box.w + pad));
  let b = Math.min(H, Math.ceil(box.y + box.h + pad));
  let w = (r - x + 1) & ~1;
  let h = (b - y + 1) & ~1;
  if (x + w > W) w = (W - x) & ~1;
  if (y + h > H) h = (H - y) & ~1;
  if (w < 12 || h < 12) throw new Error('Selected area is too small for unblending.');
  return { x, y, w, h };
}

function buildDilatedIndices(maskBin, w, h, radius) {
  const indices = [];
  for (let y = 2; y < h - 2; y++) {
    for (let x = 2; x < w - 2; x++) {
      let near = false;
      for (let dy = -radius; dy <= radius && !near; dy++) {
        const yy = Math.max(0, Math.min(h - 1, y + dy));
        for (let dx = -radius; dx <= radius; dx++) {
          const xx = Math.max(0, Math.min(w - 1, x + dx));
          if (maskBin[yy * w + xx]) { near = true; break; }
        }
      }
      if (near) indices.push(y * w + x);
    }
  }
  return indices;
}

function buildSeamIndices(maskBin, w, h, radius = 2) {
  if (radius <= 0) return [];
  const indices = [];
  for (let y = 1; y < h - 1; y++) {
    const y0 = Math.max(0, y - radius);
    const y1 = Math.min(h - 1, y + radius);
    for (let x = 1; x < w - 1; x++) {
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(w - 1, x + radius);
      let hasIn = false, hasOut = false;
      for (let yy = y0; yy <= y1 && !(hasIn && hasOut); yy++) {
        const row = yy * w;
        for (let xx = x0; xx <= x1; xx++) {
          if (maskBin[row + xx]) hasIn = true; else hasOut = true;
          if (hasIn && hasOut) break;
        }
      }
      if (hasIn && hasOut) indices.push(y * w + x);
    }
  }
  return indices;
}

function detectPolarity(frames, bgs, w, h) {
  let pos = 0, neg = 0;
  for (let f = 0; f < frames.length; f++) {
    const rgb = frames[f], bg = bgs[f];
    for (let y = 2; y < h - 2; y++) {
      for (let x = 2; x < w - 2; x++) {
        const i = (y * w + x) * 3;
        const diff = (rgb[i] - bg[i]) + (rgb[i + 1] - bg[i + 1]) + (rgb[i + 2] - bg[i + 2]);
        if (diff > 36) pos += diff;
        else if (diff < -36) neg += -diff;
      }
    }
  }
  return pos >= neg ? 255 : 0;
}

function medianAlphaMap(frames, bgs, w, h, logoVal) {
  const N = frames.length;
  const hw = w * h;
  const out = new Float32Array(hw);
  const scratch = new Float32Array(N);
  for (let p = 0; p < hw; p++) {
    const i = p * 3;
    let valid = 0;
    for (let f = 0; f < N; f++) {
      const rgb = frames[f], bg = bgs[f];
      let num = 0, den = 0;
      for (let c = 0; c < 3; c++) {
        const span = logoVal - bg[i + c];
        num += (rgb[i + c] - bg[i + c]) * span;
        den += span * span;
      }
      if (den > 180) scratch[valid++] = num / den;
    }
    if (!valid) continue;
    const sl = scratch.subarray(0, valid);
    sl.sort();
    const m = sl[valid >> 1];
    out[p] = m < 0.012 ? 0 : m > 0.92 ? 0.92 : m;
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (x < 2 || y < 2 || x >= w - 2 || y >= h - 2) out[y * w + x] = 0;
    }
  }
  return out;
}

function computeModel(sampleFrames, w, h, opts = {}) {
  const hw = w * h;
  const scored = sampleFrames.map((rgb) => ({ rgb, rough: borderRoughness(rgb, w, h) }));
  scored.sort((a, b) => a.rough - b.rough);
  const cutoff = Math.max(3.5, scored[0].rough * 2.5);
  const smooth = scored.filter((s) => s.rough <= cutoff);
  const useFrames = (smooth.length >= 6 ? smooth.slice(0, 32) : scored.slice(0, Math.min(32, scored.length))).map((s) => s.rgb);
  const iters = Math.min(140, Math.max(50, Math.max(w, h)));
  const useBgs = useFrames.map((rgb) => harmonicBg(rgb, w, h, iters));

  const logoVal = detectPolarity(useFrames, useBgs, w, h);
  const medA = medianAlphaMap(useFrames, useBgs, w, h, logoVal);

  const maskBin = new Uint8Array(hw);
  let maskCount = 0;
  for (let p = 0; p < hw; p++) {
    if (medA[p] >= 0.08) { maskBin[p] = 1; maskCount++; }
  }
  const coverage = maskCount / hw;
  if (coverage < 0.015 || coverage > 0.90) {
    return { ok: false, reason: `mask coverage ${(coverage * 100).toFixed(1)}% outside translucent logo range` };
  }

  const active = [];
  for (let p = 0; p < hw; p++) if (maskBin[p]) active.push(medA[p]);
  active.sort((a, b) => a - b);
  const medOpacity = quantile(active, 0.5);
  if (medOpacity < 0.06 || medOpacity > 0.85) {
    return { ok: false, reason: `estimated opacity ${medOpacity.toFixed(2)} not translucent` };
  }

  const alpha = new Float32Array(hw);
  const offset = new Float32Array(hw);
  let regPixels = 0;
  const minSpread = useFrames.length >= 6 ? 500 : Infinity;

  for (let p = 0; p < hw; p++) {
    const fallbackA = medA[p];
    if (fallbackA <= 0) continue;
    let sx = 0, sy = 0, sxx = 0, sxy = 0, n = 0;
    if (Number.isFinite(minSpread)) {
      for (let f = 0; f < useFrames.length; f++) {
        const rgb = useFrames[f], bg = useBgs[f];
        const i = p * 3;
        for (let c = 0; c < 3; c++) {
          const x = bg[i + c], y = rgb[i + c];
          sx += x; sy += y; sxx += x * x; sxy += x * y; n++;
        }
      }
      const mx = sx / n, my = sy / n;
      const denom = sxx - n * mx * mx;
      if (denom >= minSpread) {
        const slope = (sxy - n * mx * my) / denom;
        const intercept = my - slope * mx;
        const a = 1 - slope;
        const validPolarity = logoVal === 255 ? intercept > 0 : intercept < 0;
        if (slope > 0.15 && slope < 0.99 && a >= 0.01 && a <= 0.88 && validPolarity) {
          alpha[p] = a;
          offset[p] = intercept;
          regPixels++;
          continue;
        }
      }
    }
    alpha[p] = fallbackA;
    offset[p] = fallbackA * logoVal;
  }

  const pairs = [];
  const dirs = [[-1, 0], [1, 0], [0, -1], [0, 1]];
  for (let y = 3; y < h - 3; y++) {
    for (let x = 3; x < w - 3; x++) {
      const p = y * w + x;
      if (!maskBin[p]) continue;
      for (const [dx, dy] of dirs) {
        const q = (y + dy) * w + (x + dx);
        if (maskBin[q]) continue;
        const pIn = (y - 2 * dy) * w + (x - 2 * dx);
        const qOut = (y + 3 * dy) * w + (x + 3 * dx);
        if (maskBin[pIn] && !maskBin[qOut]) pairs.push([pIn, qOut]);
      }
    }
  }
  if (!pairs.length) return { ok: false, reason: 'no logo boundary found' };

  const evalEnergy = (useModel) => {
    let sum = 0, cnt = 0;
    for (const rgb of useFrames) {
      for (const [p, q] of pairs) {
        const ap = useModel ? alpha[p] : 0, bp = useModel ? offset[p] : 0;
        const aq = useModel ? alpha[q] : 0, bq = useModel ? offset[q] : 0;
        const ip = 1 - ap, iq = 1 - aq;
        for (let c = 0; c < 3; c++) {
          const vp = (rgb[p * 3 + c] - bp) / ip;
          const vq = (rgb[q * 3 + c] - bq) / iq;
          const d = vp - vq;
          sum += d * d;
          cnt++;
        }
      }
    }
    return sum / cnt;
  };
  const origEnergy = evalEnergy(false);
  const newEnergy = evalEnergy(true);
  const reduction = origEnergy > 1 ? 1 - newEnergy / origEnergy : 0;
  if (reduction < 0.40) {
    return { ok: false, reason: `not a clean translucent logo (edge reduction ${(reduction * 100).toFixed(0)}%)`, reduction };
  }

  const seamRadius = opts.seamRadius !== undefined ? opts.seamRadius : Number(process.env.SEAM_HEAL_PX ?? 2);
  const seamSigma = opts.seamSigma !== undefined ? opts.seamSigma : Number(process.env.SEAM_SIGMA ?? 13);
  const bgMatchMax = opts.bgMatchMax !== undefined ? opts.bgMatchMax : Number(process.env.BG_MATCH_MAX ?? 16);
  const seamIndices = buildSeamIndices(maskBin, w, h, Math.max(0, Math.min(4, Math.round(seamRadius))));
  const optIndices = buildDilatedIndices(maskBin, w, h, 3);
  const maskInside = [];
  for (let p = 0; p < hw; p++) if (maskBin[p]) maskInside.push(p);
  const kind = regPixels >= maskCount * 0.4 ? 'affine' : 'median';
  const finalOp = [];
  for (let p = 0; p < hw; p++) if (maskBin[p] && alpha[p] > 0) finalOp.push(alpha[p]);
  finalOp.sort((a, b) => a - b);
  const opacity = finalOp.length ? quantile(finalOp, 0.5) : medOpacity;

  return { ok: true, alpha, offset, maskBin, maskInside, optIndices, seamIndices, seamSigma, bgMatchMax, logoVal, opacity, reduction, kind };
}

function trainIrlsInverse(frames, initModel, w, h, epochs = 48) {
  const hw = w * h;
  const s = new Float32Array(hw * 3);
  const t = new Float32Array(hw * 3);
  const sPrior = new Float32Array(hw);
  const tPrior = new Float32Array(hw);
  for (let p = 0; p < hw; p++) {
    const a = initModel.alpha[p], b = initModel.offset[p];
    const sc = a > 0 ? 1 / (1 - a) : 1;
    const tr = a > 0 ? -b / (1 - a) : 0;
    sPrior[p] = sc;
    tPrior[p] = tr;
    for (let c = 0; c < 3; c++) { s[p * 3 + c] = sc; t[p * 3 + c] = tr; }
  }
  if (epochs <= 0 || frames.length < 16 || !initModel.optIndices.length) return { s, t, trained: false };

  const red = [], black = [];
  for (const p of initModel.optIndices) {
    const y = (p / w) | 0, x = p - y * w;
    ((x + y) & 1 ? black : red).push(p);
  }

  const lr = 0.45;
  const regS = 0.8;
  const regT = 0.8 / (160 * 160);
  for (let ep = 0; ep < epochs; ep++) {
    for (const group of [red, black]) {
      for (const p of group) {
        const i = p * 3;
        const sp = sPrior[p], tp = tPrior[p];
        for (let c = 0; c < 3; c++) {
          let sxx = regS, sx = 0, sxy = 0, sy = 0, sw = regT + 1e-2;
          for (let k = 0; k < frames.length; k++) {
            const raw = frames[k];
            const x = raw[i + c];
            const ul = s[i - 3 + c] * raw[i - 3 + c] + t[i - 3 + c];
            const ur = s[i + 3 + c] * raw[i + 3 + c] + t[i + 3 + c];
            const uu = s[i - w * 3 + c] * raw[i - w * 3 + c] + t[i - w * 3 + c];
            const ud = s[i + w * 3 + c] * raw[i + w * 3 + c] + t[i + w * 3 + c];
            const edge = Math.abs(ul - ur) + Math.abs(uu - ud);
            if (edge > 32) continue;
            const y = 0.25 * (ul + ur + uu + ud);
            const r = Math.abs(y - (s[i + c] * x + t[i + c]));
            const wgt = (r <= 1.8 ? 1 : 1.8 / r) / (1 + (edge / 10) ** 2);
            sxx += wgt * x * x; sx += wgt * x; sxy += wgt * x * y; sy += wgt * y; sw += wgt;
          }
          const b1 = sxy + regS * sp;
          const b2 = sy + regT * tp;
          const det = sxx * sw - sx * sx;
          if (Math.abs(det) > 1e-6) {
            let sn = (b1 * sw - b2 * sx) / det;
            let tn = (sxx * b2 - sx * b1) / det;
            sn = Math.max(0.94, Math.min(2.1, sn));
            tn = Math.max(-200, Math.min(200, tn));
            s[i + c] = s[i + c] * (1 - lr) + sn * lr;
            t[i + c] = t[i + c] * (1 - lr) + tn * lr;
          }
        }
      }
    }
  }
  return { s, t, trained: true };
}

function unblendRawToFloat(rgb, alpha, offset, w, h, trained = null) {
  const hw = w * h;
  const f = new Float32Array(hw * 3);
  if (trained) {
    const { s, t } = trained;
    for (let i = 0; i < hw * 3; i++) {
      const v = s[i] * rgb[i] + t[i];
      f[i] = v <= 0 ? 0 : v >= 255 ? 255 : v;
    }
  } else {
    for (let p = 0; p < hw; p++) {
      const a = alpha[p];
      const i = p * 3;
      if (a <= 0) {
        f[i] = rgb[i]; f[i + 1] = rgb[i + 1]; f[i + 2] = rgb[i + 2];
      } else {
        const inv = 1 - a;
        const b = offset[p];
        for (let c = 0; c < 3; c++) {
          const v = (rgb[i + c] - b) / inv;
          f[i + c] = v <= 0 ? 0 : v >= 255 ? 255 : v;
        }
      }
    }
  }
  return f;
}

function boxBlurRgb(src, w, h, r = 3) {
  const tmp = new Float32Array(w * h * 3);
  const dst = new Float32Array(w * h * 3);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const x0 = Math.max(0, x - r), x1 = Math.min(w - 1, x + r);
      const cnt = x1 - x0 + 1;
      let sr = 0, sg = 0, sb = 0;
      for (let xx = x0; xx <= x1; xx++) {
        const j = (row + xx) * 3;
        sr += src[j]; sg += src[j + 1]; sb += src[j + 2];
      }
      const i = (row + x) * 3;
      tmp[i] = sr / cnt; tmp[i + 1] = sg / cnt; tmp[i + 2] = sb / cnt;
    }
  }
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - r), y1 = Math.min(h - 1, y + r);
    const cnt = y1 - y0 + 1;
    for (let x = 0; x < w; x++) {
      let sr = 0, sg = 0, sb = 0;
      for (let yy = y0; yy <= y1; yy++) {
        const j = (yy * w + x) * 3;
        sr += tmp[j]; sg += tmp[j + 1]; sb += tmp[j + 2];
      }
      const i = (y * w + x) * 3;
      dst[i] = sr / cnt; dst[i + 1] = sg / cnt; dst[i + 2] = sb / cnt;
    }
  }
  return dst;
}

// 2nd-order 8-neighbor clamp: removes isolated 1px tip/rim spikes while keeping every straight/curved edge razor sharp.
function despeckle(f, indices, w) {
  if (!indices?.length) return;
  const nb = [-w - 1, -w, -w + 1, -1, 1, w - 1, w, w + 1];
  const arr = new Float32Array(8);
  for (const p of indices) {
    const i = p * 3;
    for (let c = 0; c < 3; c++) {
      for (let k = 0; k < 8; k++) arr[k] = f[(p + nb[k]) * 3 + c];
      arr.sort();
      const lo = arr[1] - 2, hi = arr[6] + 2;
      if (f[i + c] < lo) f[i + c] = lo;
      else if (f[i + c] > hi) f[i + c] = hi;
    }
  }
}

function temporalDenoise(cur, neighbors, indices, sigma = 8) {
  if (!neighbors?.length || !indices?.length) return new Float32Array(cur);
  const f = new Float32Array(cur);
  const sig2 = 2 * sigma * sigma;
  for (const p of indices) {
    const i = p * 3;
    const r0 = cur[i], g0 = cur[i + 1], b0 = cur[i + 2];
    let sr = r0, sg = g0, sb = b0, sw = 1.0;
    for (const { buf, weight } of neighbors) {
      const dr = buf[i] - r0, dg = buf[i + 1] - g0, db = buf[i + 2] - b0;
      const wgt = weight * Math.exp(-((dr * dr + dg * dg + db * db) / 3) / sig2);
      sr += buf[i] * wgt; sg += buf[i + 1] * wgt; sb += buf[i + 2] * wgt; sw += wgt;
    }
    f[i] = sr / sw; f[i + 1] = sg / sw; f[i + 2] = sb / sw;
  }
  return f;
}

function matchBgColor(f, raw, maskBin, maskInside, w, h, maxShift = 16) {
  if (maxShift <= 0 || !maskInside?.length) return;
  const bg = new Float32Array(f);
  for (let it = 0; it < 120; it++) {
    for (const p of maskInside) {
      const i = p * 3;
      for (let c = 0; c < 3; c++) {
        bg[i + c] = 0.25 * (bg[i - 3 + c] + bg[i + 3 + c] + bg[i - w * 3 + c] + bg[i + w * 3 + c]);
      }
    }
  }
  const fBlur = boxBlurRgb(f, w, h, 3);
  const bgBlur = boxBlurRgb(bg, w, h, 3);

  const dr = [], dg = [], db = [];
  for (const p of maskInside) {
    const i = p * 3;
    dr.push(bg[i] - f[i]); dg.push(bg[i + 1] - f[i + 1]); db.push(bg[i + 2] - f[i + 2]);
  }
  const med = [dr, dg, db].map((arr) => {
    arr.sort((a, b) => a - b);
    return Math.max(-maxShift, Math.min(maxShift, arr[arr.length >> 1]));
  });

  const rough = borderRoughness(raw, w, h);
  const strength = 1 / (1 + (rough / 4.5) ** 2);

  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const p = y * w + x;
      let cov = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) cov += maskBin[(y + dy) * w + (x + dx)];
      if (!cov) continue;
      cov /= 9;
      const i = p * 3;
      for (let c = 0; c < 3; c++) {
        const localDelta = Math.max(-maxShift, Math.min(maxShift, bgBlur[i + c] - fBlur[i + c]));
        const corr = (med[c] * (1 - strength) * 0.5 + localDelta * strength) * cov;
        const v = f[i + c] + corr;
        f[i + c] = v <= 0 ? 0 : v >= 255 ? 255 : v;
      }
    }
  }
}

function polishUnblended(fBase, raw, est, w, h, tempNeighbors = []) {
  const f = tempNeighbors.length ? temporalDenoise(fBase, tempNeighbors, est.optIndices, 8) : new Float32Array(fBase);
  despeckle(f, est.optIndices, w);

  if (est.seamIndices?.length) {
    const s2 = 2 * est.seamSigma * est.seamSigma;
    const offsets = [-3, 3, -w * 3, w * 3];
    for (let it = 0; it < 30; it++) {
      for (const p of est.seamIndices) {
        const i = p * 3;
        const r0 = f[i], g0 = f[i + 1], b0 = f[i + 2];
        let sr = r0 * 0.15, sg = g0 * 0.15, sb = b0 * 0.15, sw = 0.15;
        for (const off of offsets) {
          const j = i + off;
          const dr = f[j] - r0, dg = f[j + 1] - g0, db = f[j + 2] - b0;
          const wgt = Math.exp(-((dr * dr + dg * dg + db * db) / 3) / s2);
          sr += f[j] * wgt; sg += f[j + 1] * wgt; sb += f[j + 2] * wgt; sw += wgt;
        }
        f[i] = sr / sw; f[i + 1] = sg / sw; f[i + 2] = sb / sw;
      }
    }
  }

  if (est.bgMatchMax > 0) {
    matchBgColor(f, raw, est.maskBin, est.maskInside, w, h, est.bgMatchMax);
  }

  const hw = w * h;
  const out = Buffer.allocUnsafe(hw * 3);
  for (let i = 0; i < hw * 3; i++) {
    const v = f[i];
    out[i] = v <= 0 ? 0 : v >= 255 ? 255 : Math.round(v);
  }
  return out;
}

function unblendFrame(rgb, alpha, offset, w, h, seamIndices = [], seamSigma = 13, bgOpts = null, trained = null) {
  const f = unblendRawToFloat(rgb, alpha, offset, w, h, trained);
  return polishUnblended(f, rgb, {
    optIndices: bgOpts?.optIndices || [],
    seamIndices,
    seamSigma,
    maskBin: bgOpts?.maskBin,
    maskInside: bgOpts?.maskInside,
    bgMatchMax: bgOpts?.maxShift || 0,
  }, w, h);
}

async function run(job, opts = {}) {
  const { input, dir, meta, box } = job;
  const r = unblendRegion(box, meta.width, meta.height, 10);
  const frames = path.join(dir, 'frames'), patches = path.join(dir, 'patches');
  try {
    for (const d of [frames, patches]) {
      await fs.rm(d, { recursive: true, force: true });
      await fs.mkdir(d);
    }
    Object.assign(job, {
      method: 'unblend',
      model: 'reverse-alpha-unblend',
      note: null,
      stage: 'Analyzing watermark transparency...',
      progress: 3,
      calls: 0,
      cost: 0,
    });
    await video.extractRect(input, meta, r, frames);
    const files = (await fs.readdir(frames)).sort();
    if (!files.length) throw new Error('No frames extracted.');

    const maxSamples = Math.min(files.length, 60);
    const samples = [];
    for (let i = 0; i < maxSamples; i++) {
      const idx = maxSamples === 1 ? 0 : Math.round((i * (files.length - 1)) / (maxSamples - 1));
      samples.push(await sharp(path.join(frames, files[idx])).removeAlpha().raw().toBuffer());
    }

    const est = computeModel(samples, r.w, r.h);
    if (!est.ok) {
      throw Object.assign(new Error(`Smart Unblend skipped: ${est.reason}`), { notTranslucent: true });
    }

    const epochs = Number(process.env.IRLS_EPOCHS ?? 48);
    let trained = null;
    if (epochs > 0 && files.length >= 16) {
      job.stage = 'Training exact per-pixel watermark map...';
      const maxTrain = Math.min(files.length, Number(process.env.IRLS_FRAMES ?? 360));
      const trainFrames = [];
      for (let i = 0; i < maxTrain; i++) {
        const idx = Math.round((i * (files.length - 1)) / (maxTrain - 1));
        trainFrames.push(await sharp(path.join(frames, files[idx])).removeAlpha().raw().toBuffer());
      }
      const resTrain = trainIrlsInverse(trainFrames, est, r.w, r.h, epochs);
      if (resTrain.trained) trained = resTrain;
    }

    const info = { raw: { width: r.w, height: r.h, channels: 3 } };
    const pct = Math.round(est.reduction * 100);
    const tone = est.logoVal === 255 ? 'light' : 'dark';
    const modeTag = trained ? `${tone} trained` : `${tone} ${est.kind}`;
    const note = opts.requireAuto
      ? `Smart Unblend (${modeTag}, α=${est.opacity.toFixed(2)}, ${pct}% edge removed, $0)`
      : `${modeTag}, α=${est.opacity.toFixed(2)}, ${pct}% edge removed`;

    // Sliding 5-frame ring buffer for motion-safe temporal bilateral polish with bounded memory
    const cache = new Map();
    const loadFrame = async (idx) => {
      if (idx < 0 || idx >= files.length) return null;
      if (!cache.has(idx)) {
        const raw = await sharp(path.join(frames, files[idx])).removeAlpha().raw().toBuffer();
        const flt = unblendRawToFloat(raw, est.alpha, est.offset, r.w, r.h, trained);
        cache.set(idx, { raw, flt });
      }
      return cache.get(idx);
    };

    for (let i = 0; i < files.length; i++) {
      if (job.cancelled) throw Object.assign(new Error('Job cancelled.'), { cancelled: true });
      const cur = await loadFrame(i);
      const neighbors = [];
      for (const dt of [-2, -1, 1, 2]) {
        const nb = await loadFrame(i + dt);
        if (nb) neighbors.push({ buf: nb.flt, weight: Math.abs(dt) === 1 ? 0.65 : 0.30 });
      }
      const cleaned = polishUnblended(cur.flt, cur.raw, est, r.w, r.h, neighbors);
      cache.delete(i - 2);
      await sharp(cleaned, info).png().toFile(path.join(patches, files[i]));
      if (i % 10 === 0 || i === files.length - 1) {
        Object.assign(job, {
          stage: `Unblending frame ${i + 1} of ${files.length} (FREE · ${pct}% edge removed)`,
          progress: 10 + Math.round(((i + 1) / files.length) * 70),
        });
      }
    }

    job.note = note;
    job.stage = 'Building video';
    await video.merge(input, meta, r, patches, path.join(dir, 'output.mp4'), (p) => {
      job.progress = 80 + Math.round(p * 19);
    });
    return { opacity: est.opacity, reduction: est.reduction, kind: trained ? 'trained' : est.kind, logoVal: est.logoVal };
  } finally {
    await Promise.all([frames, patches].map((d) => fs.rm(d, { recursive: true, force: true })));
  }
}

module.exports = { run, computeModel, trainIrlsInverse, unblendFrame, unblendRegion };
