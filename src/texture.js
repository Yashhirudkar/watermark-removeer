const { distanceFromMask } = require('./mask-dist');

const lumAt = (buf, i) => 0.299 * buf[i] + 0.587 * buf[i + 1] + 0.114 * buf[i + 2];
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

function makeRng(seed = 2026) {
  let t = seed >>> 0;
  return () => {
    t += 0x6d2b79f5;
    let r = Math.imul(t ^ (t >>> 15), 1 | t);
    r ^= r + Math.imul(r ^ (r >>> 7), 61 | r);
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
}

function boxBlur3Float(rgb, w, h) {
  const out = new Float32Array(w * h * 3);
  for (let y = 0; y < h; y++) {
    const ya = Math.max(0, y - 1);
    const yb = Math.min(h - 1, y + 1);
    for (let x = 0; x < w; x++) {
      const xa = Math.max(0, x - 1);
      const xb = Math.min(w - 1, x + 1);
      let sr = 0, sg = 0, sb = 0, n = 0;
      for (let yy = ya; yy <= yb; yy++) {
        for (let xx = xa; xx <= xb; xx++) {
          const i = (yy * w + xx) * 3;
          sr += rgb[i]; sg += rgb[i + 1]; sb += rgb[i + 2];
          n++;
        }
      }
      const oi = (y * w + x) * 3;
      out[oi] = sr / n; out[oi + 1] = sg / n; out[oi + 2] = sb / n;
    }
  }
  return out;
}

/**
 * Analyze the untouched surrounding clean ring around `binMask` to estimate:
 * - Texture orientation & coherence (2D structure tensor)
 * - Dominant weave/texture direction (vertical / horizontal / diagonal / isotropic)
 * - Texture frequency (zero-crossing rate along dominant & orthogonal axes)
 * - Local gradients (gx, gy, anisotropy)
 * - Lighting direction (luminance plane slope)
 * - Local grain, sensor noise sigma, and 8x8 compression artifact energy
 * - Fabric / Denim / Repeated-Texture mode classification
 */
function analyzeTextureRegion(rgb, binMask, expandPx, w, h) {
  const dist = distanceFromMask(binMask, w, h);
  const inner = Math.max(1, expandPx);
  const outer = inner + 18;

  let jxx = 0, jyy = 0, jxy = 0;
  let gxSum = 0, gySum = 0, gradSum = 0;
  let lumSum = 0, satSum = 0, noiseSum = 0;
  let blockDiffSum = 0, blockN = 0, nonBlockDiffSum = 0, nonBlockN = 0;
  let xSum = 0, ySum = 0, xxSum = 0, yySum = 0, xySum = 0, xlSum = 0, ylSum = 0;
  let n = 0;

  const ringCoords = [];
  for (let y = 2; y < h - 2; y++) {
    for (let x = 2; x < w - 2; x++) {
      const p = y * w + x;
      const d = dist[p];
      if (d <= inner || d > outer) continue;
      const i = p * 3;
      const l = lumAt(rgb, i);
      const gx = 0.5 * (lumAt(rgb, i + 3) - lumAt(rgb, i - 3));
      const gy = 0.5 * (lumAt(rgb, i + w * 3) - lumAt(rgb, i - w * 3));
      const agx = Math.abs(gx), agy = Math.abs(gy);
      const g = 0.5 * (agx + agy);

      jxx += gx * gx; jyy += gy * gy; jxy += gx * gy;
      gxSum += agx; gySum += agy; gradSum += g;
      lumSum += l;
      const mx = Math.max(rgb[i], rgb[i + 1], rgb[i + 2]);
      const mn = Math.min(rgb[i], rgb[i + 1], rgb[i + 2]);
      satSum += mx - mn;

      const lap = l - 0.25 * (lumAt(rgb, i - 3) + lumAt(rgb, i + 3) + lumAt(rgb, i - w * 3) + lumAt(rgb, i + w * 3));
      noiseSum += Math.abs(lap);

      // Measure 8x8 DCT compression blockiness along ring boundaries.
      const hStep = Math.abs(l - lumAt(rgb, i - 3));
      const vStep = Math.abs(l - lumAt(rgb, i - w * 3));
      if (x % 8 === 0 || y % 8 === 0) { blockDiffSum += 0.5 * (hStep + vStep); blockN++; }
      else { nonBlockDiffSum += 0.5 * (hStep + vStep); nonBlockN++; }

      xSum += x; ySum += y; xxSum += x * x; yySum += y * y; xySum += x * y;
      xlSum += x * l; ylSum += y * l;
      ringCoords.push({ x, y, l, g });
      n++;
    }
  }

  if (n < 16) {
    return {
      orientation: 0,
      coherence: 0,
      weaveDirection: 'isotropic',
      textureFrequency: 0,
      gxMean: 0,
      gyMean: 0,
      gradMean: 0,
      lightingDir: { lx: 0, ly: 0, angle: 0 },
      meanLum: 128,
      meanSat: 0,
      grainSigma: 0,
      compressionRatio: 1,
      fabricMode: false,
      isRepeatedTexture: false,
      ringCoords: [],
      dist,
    };
  }

  // Eigenvalues & dominant orientation of 2D structure tensor.
  const mxx = jxx / n, myy = jyy / n, mxy = jxy / n;
  const trace = mxx + myy;
  const disc = Math.sqrt(Math.max(0, (mxx - myy) ** 2 + 4 * mxy * mxy));
  const l1 = 0.5 * (trace + disc);
  const l2 = 0.5 * (trace - disc);
  const coherence = l1 + l2 > 1e-4 ? clamp((l1 - l2) / (l1 + l2), 0, 1) : 0;
  // Gradient angle; texture lines / weave run perpendicular (+pi/2).
  const gradAngle = 0.5 * Math.atan2(2 * mxy, mxx - myy);
  const orientation = gradAngle + Math.PI * 0.5;
  const cosDeg = Math.abs(Math.cos(orientation));
  const sinDeg = Math.abs(Math.sin(orientation));
  const weaveDirection = coherence < 0.18
    ? 'isotropic'
    : cosDeg > 0.80
      ? 'horizontal'
      : sinDeg > 0.80
        ? 'vertical'
        : 'diagonal';

  const meanLum = lumSum / n;
  const meanSat = satSum / n;
  const gxMean = gxSum / n;
  const gyMean = gySum / n;
  const gradMean = gradSum / n;
  const grainSigma = noiseSum / n;
  const blockMean = blockN ? blockDiffSum / blockN : 0;
  const nonBlockMean = nonBlockN ? nonBlockDiffSum / nonBlockN : 0;
  const compressionRatio = nonBlockMean > 0.5 ? blockMean / nonBlockMean : 1;

  // Estimate dominant texture frequency via residual sign-change rate across the ring.
  let crossings = 0, pairs = 0;
  for (let y = 2; y < h - 2; y++) {
    let prevSign = 0;
    for (let x = 2; x < w - 2; x++) {
      const p = y * w + x;
      if (dist[p] <= inner || dist[p] > outer) { prevSign = 0; continue; }
      const i = p * 3;
      const hp = lumAt(rgb, i) - 0.5 * (lumAt(rgb, i - 3) + lumAt(rgb, i + 3));
      const s = hp > 0.6 ? 1 : hp < -0.6 ? -1 : 0;
      if (s !== 0) {
        if (prevSign !== 0 && s !== prevSign) crossings++;
        prevSign = s;
        pairs++;
      }
    }
  }
  const textureFrequency = pairs > 0 ? crossings / pairs : 0;

  // Least-squares luminance plane fit for lighting direction.
  const mx = xSum / n, my = ySum / n, ml = meanLum;
  const sxx = xxSum - n * mx * mx, syy = yySum - n * my * my;
  const lx = sxx > 1e-3 ? (xlSum - n * mx * ml) / sxx : 0;
  const ly = syy > 1e-3 ? (ylSum - n * my * ml) / syy : 0;

  // Auto-detect Denim / Jeans / Dark Fabric / Leather mode.
  const isDarkNeutral = meanLum < 82 && meanSat < 58;
  const hasFabricWeave = coherence >= 0.22 && (textureFrequency >= 0.14 || grainSigma >= 1.1) && meanSat < 75;
  const fabricMode = isDarkNeutral || hasFabricWeave || (meanLum < 52 && grainSigma >= 0.5);
  // Auto-detect any repeated/structured texture (wood grain, hair, leaves, cotton, bricks, denim).
  const isRepeatedTexture = fabricMode || coherence >= 0.20 || textureFrequency >= 0.16 || grainSigma >= 1.3;

  return {
    orientation,
    coherence: Number(coherence.toFixed(3)),
    weaveDirection,
    textureFrequency: Number(textureFrequency.toFixed(3)),
    gxMean: Number(gxMean.toFixed(3)),
    gyMean: Number(gyMean.toFixed(3)),
    gradMean: Number(gradMean.toFixed(3)),
    lightingDir: { lx: Number(lx.toFixed(4)), ly: Number(ly.toFixed(4)), angle: Number(Math.atan2(ly, lx).toFixed(3)) },
    meanLum: Number(meanLum.toFixed(2)),
    meanSat: Number(meanSat.toFixed(2)),
    grainSigma: Number(grainSigma.toFixed(3)),
    compressionRatio: Number(compressionRatio.toFixed(3)),
    fabricMode,
    isRepeatedTexture,
    ringCoords,
    dist,
  };
}

/**
 * Exemplar-Based Directional PatchMatch Texture Synthesis:
 * Reconstructs missing crisp high-frequency texture (denim weave, vertical threads, wood grain,
 * cotton, leather, hair, leaves) using neighboring clean pixels — NEVER averages or blurs texture,
 * and penalizes repeated exemplar usage to prevent visible tiling.
 */
function patchMatchSynthesize(baseRgb, binMask, w, h, analysis, opts = {}) {
  const hw = w * h;
  const expandPx = opts.expandPx ?? 3;
  const dist = analysis?.dist || distanceFromMask(binMask, w, h);
  const patchRad = analysis?.fabricMode ? 3 : 2; // 7x7 patch for denim/fabric weave, 5x5 otherwise
  const pSize = patchRad * 2 + 1;
  const pad = patchRad + 1;
  const rng = makeRng(opts.seed ?? 4099);

  // Collect valid clean exemplar patch centers strictly outside the expanded watermark mask.
  const validSources = [];
  const validFlag = new Uint8Array(hw);
  const maxRing = expandPx + (analysis?.fabricMode ? 26 : 22);
  for (let y = pad; y < h - pad; y++) {
    for (let x = pad; x < w - pad; x++) {
      const p = y * w + x;
      if (dist[p] <= expandPx + pad || dist[p] > maxRing) continue;
      // Ensure every pixel inside the exemplar patch is strictly clean (outside mask).
      let ok = true;
      for (let dy = -patchRad; dy <= patchRad && ok; dy++) {
        const row = (y + dy) * w;
        for (let dx = -patchRad; dx <= patchRad; dx++) {
          if (dist[row + x + dx] <= expandPx) { ok = false; break; }
        }
      }
      if (!ok) continue;
      validFlag[p] = 1;
      validSources.push(p);
    }
  }
  if (validSources.length < 12) {
    return { rgb: Buffer.from(baseRgb), applied: false, reason: 'insufficient-clean-exemplars', usedSources: 0 };
  }

  // Separate crisp high-frequency texture from smooth base lighting (never blur the output!).
  const baseFloat = new Float32Array(hw * 3);
  for (let i = 0; i < hw * 3; i++) baseFloat[i] = baseRgb[i];
  const lowpass = boxBlur3Float(baseFloat, w, h);
  const hf = new Float32Array(hw * 3);
  for (let i = 0; i < hw * 3; i++) hf[i] = baseFloat[i] - lowpass[i];

  // Collect target pixels inside the mask (sorted along dominant texture axis for directional propagation).
  const targets = [];
  const isTarget = new Uint8Array(hw);
  for (let y = pad; y < h - pad; y++) {
    for (let x = pad; x < w - pad; x++) {
      const p = y * w + x;
      if (binMask[p]) {
        isTarget[p] = 1;
        targets.push(p);
      }
    }
  }
  if (!targets.length) {
    return { rgb: Buffer.from(baseRgb), applied: false, reason: 'no-target-pixels', usedSources: 0 };
  }

  const cosT = Math.cos(analysis.orientation || 0);
  const sinT = Math.sin(analysis.orientation || 0);

  // Measure target core HF energy vs surrounding ring HF energy to identify smoothed areas needing synthesis.
  let coreHfSum = 0;
  for (const p of targets) {
    const i = p * 3;
    coreHfSum += (Math.abs(hf[i]) + Math.abs(hf[i + 1]) + Math.abs(hf[i + 2])) / 3;
  }
  const coreHf = coreHfSum / targets.length;
  let ringHfSum = 0;
  for (const sp of validSources) {
    const i = sp * 3;
    ringHfSum += (Math.abs(hf[i]) + Math.abs(hf[i + 1]) + Math.abs(hf[i + 2])) / 3;
  }
  const ringHf = ringHfSum / validSources.length;

  // Fast PatchMatch NNF arrays mapping target pixel p -> clean source pixel index.
  const nnfX = new Int16Array(hw);
  const nnfY = new Int16Array(hw);
  const nnfCost = new Float32Array(hw);
  const useCount = new Uint16Array(hw);

  // Coherent block-based PatchMatch shift propagation: initializes contiguous patches shifted along
  // the dominant weave direction so vertical/horizontal denim threads continue uninterrupted across the hole.
  const bSize = analysis.fabricMode ? 12 : 10;
  const maxShift = Math.max(patchRad + 6, Math.min(28, maxRing));
  const useBlockCount = new Map();
  // Build candidate whole-block offsets strictly outside the expanded mask.
  const findBestOffsetForTarget = (tx, ty) => {
    let bestOx = 0, bestOy = 0, bestScore = Infinity;
    // Try coherent shifts along and perpendicular to dominant weave direction first.
    const dirs = [];
    for (let distPx = patchRad + 4; distPx <= maxShift; distPx += 2) {
      for (const sgn of [-1, 1]) {
        const dx = Math.round(cosT * distPx * sgn);
        const dy = Math.round(sinT * distPx * sgn);
        dirs.push([dx, dy]);
        dirs.push([dy, -dx]);
      }
    }
    for (let k = 0; k < dirs.length; k++) {
      const [ox, oy] = dirs[k];
      const sx = tx + ox, sy = ty + oy;
      if (sx < pad || sy < pad || sx >= w - pad || sy >= h - pad) continue;
      if (!validFlag[sy * w + sx]) continue;
      const key = `${ox},${oy}`;
      const lumDiff = Math.abs(lumAt(lowpass, (ty * w + tx) * 3) - lumAt(lowpass, (sy * w + sx) * 3));
      const repPen = (useBlockCount.get(key) || 0) * 1.2;
      const cross = Math.abs(ox * sinT - oy * cosT);
      const dirPen = analysis.coherence >= 0.2 ? cross * 0.12 : 0;
      const score = lumDiff * 1.6 + dirPen + repPen;
      if (score < bestScore) { bestScore = score; bestOx = ox; bestOy = oy; }
    }
    if (bestScore === Infinity) {
      const fb = validSources[Math.floor(rng() * validSources.length)];
      const fy = (fb / w) | 0;
      return { ox: (fb - fy * w) - tx, oy: fy - ty };
    }
    const key = `${bestOx},${bestOy}`;
    useBlockCount.set(key, (useBlockCount.get(key) || 0) + 1);
    return { ox: bestOx, oy: bestOy };
  };

  // Seed each target tile coherently using the best contiguous directional shift offset.
  const tileOffsets = new Map();
  for (const p of targets) {
    const ty = (p / w) | 0;
    const tx = p - ty * w;
    const tKey = `${Math.floor(tx / bSize)},${Math.floor(ty / bSize)}`;
    let off = tileOffsets.get(tKey);
    if (!off) {
      off = findBestOffsetForTarget(tx, ty);
      tileOffsets.set(tKey, off);
    }
    let sx = tx + off.ox;
    let sy = ty + off.oy;
    if (sx < pad || sy < pad || sx >= w - pad || sy >= h - pad || !validFlag[sy * w + sx]) {
      const alt = validSources[Math.floor(rng() * validSources.length)];
      sy = (alt / w) | 0;
      sx = alt - sy * w;
    }
    nnfX[p] = sx;
    nnfY[p] = sy;
    nnfCost[p] = 0;
  }

  // Measure coherent neighbor match cost on low-frequency lighting + already-written HF texture.
  const synthHf = new Float32Array(hw * 3);
  for (let i = 0; i < hw * 3; i++) synthHf[i] = hf[i];

  const patchCost = (tx, ty, sx, sy) => {
    if (sx < pad || sy < pad || sx >= w - pad || sy >= h - pad) return Infinity;
    const sp = sy * w + sx;
    if (!validFlag[sp]) return Infinity;
    let err = 0;
    let cnt = 0;
    for (let dy = -patchRad; dy <= patchRad; dy += 2) {
      for (let dx = -patchRad; dx <= patchRad; dx += 2) {
        const tp = (ty + dy) * w + (tx + dx);
        const ti = tp * 3;
        const si = ((sy + dy) * w + (sx + dx)) * 3;
        const dl0 = lowpass[ti] - lowpass[si];
        const dl1 = lowpass[ti + 1] - lowpass[si + 1];
        const dl2 = lowpass[ti + 2] - lowpass[si + 2];
        err += (dl0 * dl0 + dl1 * dl1 + dl2 * dl2) * 0.25;
        // Enforce phase continuity with clean boundary pixels AND already-synthesized neighbors.
        if (!isTarget[tp] || dy < 0 || (dy === 0 && dx < 0)) {
          const dh0 = synthHf[ti] - hf[si];
          const dh1 = synthHf[ti + 1] - hf[si + 1];
          const dh2 = synthHf[ti + 2] - hf[si + 2];
          err += (dh0 * dh0 + dh1 * dh1 + dh2 * dh2) * 1.4;
        }
        cnt++;
      }
    }
    const base = cnt ? err / cnt : Infinity;
    const alignCross = Math.abs((sx - tx) * sinT - (sy - ty) * cosT);
    const dirPen = analysis.coherence >= 0.2 ? alignCross * 0.15 : 0;
    return base + dirPen + useCount[sp] * 0.08;
  };

  // Iterative PatchMatch propagation + random search (alternating scan order).
  // Updates synthHf immediately so contiguous twill/weave/wood threads lock cleanly in phase.
  const iters = Math.max(2, Math.min(4, Number(opts.iters ?? 3)));
  for (let it = 0; it < iters; it++) {
    const rev = (it & 1) === 1;
    const step = rev ? -1 : 1;
    for (let idx = rev ? targets.length - 1 : 0; rev ? idx >= 0 : idx < targets.length; idx += step) {
      const p = targets[idx];
      const ty = (p / w) | 0;
      const tx = p - ty * w;
      let bx = nnfX[p], by = nnfY[p];
      let bc = patchCost(tx, ty, bx, by);

      // Spatial propagation along horizontal & vertical neighbors (keeps threads continuous!).
      for (const [ox, oy] of [[-step, 0], [0, -step]]) {
        const nx = tx + ox, ny = ty + oy;
        if (nx < pad || ny < pad || nx >= w - pad || ny >= h - pad) continue;
        const np = ny * w + nx;
        if (!isTarget[np]) continue;
        const cx = nnfX[np] - ox;
        const cy = nnfY[np] - oy;
        const c = patchCost(tx, ty, cx, cy);
        if (c < bc) { bc = c; bx = cx; by = cy; }
      }

      // Local refinement search (keeps phase coherent while breaking exact periodic repeats).
      let radius = Math.max(4, Math.min(12, Math.round(maxRing * 0.4)));
      while (radius >= 2) {
        const rx = bx + Math.round((rng() * 2 - 1) * radius);
        const ry = by + Math.round((rng() * 2 - 1) * radius);
        const c = patchCost(tx, ty, rx, ry);
        if (c < bc * 0.90) { bc = c; bx = rx; by = ry; }
        radius >>= 1;
      }

      nnfX[p] = bx;
      nnfY[p] = by;
      nnfCost[p] = bc;
      const sp = by * w + bx;
      useCount[sp]++;
      synthHf[p * 3] = hf[sp * 3];
      synthHf[p * 3 + 1] = hf[sp * 3 + 1];
      synthHf[p * 3 + 2] = hf[sp * 3 + 2];
    }
  }

  // For periodic/coherent textures (denim twill, woven fabric, wood grain), find the optimal
  // phase-locked shift vector (ox, oy) minimizing HF + LF mismatch along the mask boundary seam!
  let globalBestShift = null;
  if (analysis.coherence >= 0.25) {
    const borderPts = [];
    for (const p of targets) {
      const ty = (p / w) | 0;
      const tx = p - ty * w;
      if (dist[p] <= 1.5 || !isTarget[p - 1] || !isTarget[p + 1] || !isTarget[p - w] || !isTarget[p + w]) {
        // Record nearby clean outer neighbor offset just outside expandPx for phase matching.
        const stepOut = Math.max(2, expandPx + 1);
        for (const [ndx, ndy] of [[-stepOut, 0], [stepOut, 0], [0, -stepOut], [0, stepOut]]) {
          const cx = tx + ndx, cy = ty + ndy;
          if (cx >= 2 && cy >= 2 && cx < w - 2 && cy < h - 2 && !isTarget[cy * w + cx] && dist[cy * w + cx] > expandPx) {
            borderPts.push([cx, cy]);
          }
        }
      }
    }
    const maxS = Math.min(64, Math.max(maxRing + 18, Math.round(Math.max(w, h) * 0.45)));
    let minErr = Infinity;
    const midP = targets[targets.length >> 1];
    const mty = (midP / w) | 0, mtx = midP - mty * w;
    for (let oy = -maxS; oy <= maxS; oy += 1) {
      for (let ox = -maxS; ox <= maxS; ox += 1) {
        if (Math.hypot(ox, oy) < 8) continue;
        const msy = mty + oy, msx = mtx + ox;
        if (msx < 2 || msy < 2 || msx >= w - 2 || msy >= h - 2) continue;
        if (dist[msy * w + msx] <= expandPx) continue;
        let valid = 0, err = 0;
        const stepB = Math.max(1, Math.floor(borderPts.length / 40));
        for (let k = 0; k < borderPts.length; k += stepB) {
          const [bx, by] = borderPts[k];
          const sx = bx + ox, sy = by + oy;
          if (sx < 2 || sy < 2 || sx >= w - 2 || sy >= h - 2) continue;
          if (dist[sy * w + sx] <= expandPx) continue;
          const bi = (by * w + bx) * 3, si = (sy * w + sx) * 3;
          const d0 = hf[bi] - hf[si], d1 = hf[bi + 1] - hf[si + 1], d2 = hf[bi + 2] - hf[si + 2];
          err += d0 * d0 + d1 * d1 + d2 * d2;
          valid++;
        }
        if (valid < 6) continue;
        const alignCross = Math.abs(ox * sinT - oy * cosT);
        const meanErr = err / valid + alignCross * 0.04;
        if (meanErr < minErr) {
          minErr = meanErr;
          globalBestShift = { ox, oy };
        }
      }
    }
  }

  // Synthesize crisp missing high-frequency texture from winning PatchMatch coordinates!
  // Never averages multiple patches together (avoids blur/smoothness completely).
  const out = Buffer.from(baseRgb);
  const strength = clamp(Number(opts.strength ?? 0.85), 0.25, 1.0);
  const gain = coreHf < ringHf * 0.96
    ? clamp((ringHf - coreHf * 0.35) / Math.max(0.4, ringHf), 0.55, 1.25)
    : 0.35; // Preserve already-sharp texture while fixing flat/dead spots!

  const uniqueUsed = new Set();
  for (const p of targets) {
    const ty = (p / w) | 0;
    const tx = p - ty * w;
    let sp = nnfY[p] * w + nnfX[p];
    if (globalBestShift) {
      let gx = tx + globalBestShift.ox;
      let gy = ty + globalBestShift.oy;
      if (gx >= 2 && gy >= 2 && gx < w - 2 && gy < h - 2 && dist[gy * w + gx] > expandPx) {
        sp = gy * w + gx;
      } else {
        // Try negated shift (opposite clean side of hole) keeping exact same texture phase!
        gx = tx - globalBestShift.ox;
        gy = ty - globalBestShift.oy;
        if (gx >= 2 && gy >= 2 && gx < w - 2 && gy < h - 2 && dist[gy * w + gx] > expandPx) {
          sp = gy * w + gx;
        }
      }
    }
    const i = p * 3;
    const si = sp * 3;
    uniqueUsed.add(sp);

    // Protect strong original edges / folds / stitching / wrinkles from getting overwritten.
    const localGrad = (
      Math.abs(baseRgb[i + 3] - baseRgb[i - 3]) + Math.abs(baseRgb[i + 4] - baseRgb[i - 2]) + Math.abs(baseRgb[i + 5] - baseRgb[i - 1]) +
      Math.abs(baseRgb[i + w * 3] - baseRgb[i - w * 3]) + Math.abs(baseRgb[i + w * 3 + 1] - baseRgb[i - w * 3 + 1]) + Math.abs(baseRgb[i + w * 3 + 2] - baseRgb[i - w * 3 + 2])
    ) / 6;
    const edgePreserve = 1 / (1 + (localGrad / 20) ** 2);

    // Transfer winning crisp HF exemplar directly (no averaging!).
    // On very smooth dark fabric patches where LaMa wiped weave completely, replace more aggressively.
    const localHf = (Math.abs(hf[i]) + Math.abs(hf[i + 1]) + Math.abs(hf[i + 2])) / 3;
    const replaceWgt = localHf < ringHf * 0.65 ? strength : strength * 0.55;
    const wgt = clamp(replaceWgt * edgePreserve, 0, 1);

    for (let c = 0; c < 3; c++) {
      const targetVal = lowpass[i + c] + hf[si + c] * gain;
      const blended = baseRgb[i + c] * (1 - wgt) + targetVal * wgt;
      out[i + c] = blended <= 0 ? 0 : blended >= 255 ? 255 : Math.round(blended);
    }
  }

  return {
    rgb: out,
    applied: true,
    patchSize: pSize,
    coreHfBefore: Number(coreHf.toFixed(3)),
    ringHf: Number(ringHf.toFixed(3)),
    usedSources: uniqueUsed.size,
    totalTargets: targets.length,
    uniqueRatio: Number((uniqueUsed.size / Math.max(1, targets.length)).toFixed(3)),
  };
}

/**
 * Exact CDF Local Histogram Specification + Gamma + Black Level matching inside the mask.
 * Especially critical for black jeans / dark fabric so dark patches match true black level & contrast.
 */
function matchLocalHistogramAndTone(workFloat, baseRgb, binMask, dist, w, h, expandPx, strength, edgeDampFn) {
  const inner = Math.max(1, expandPx);
  const outer = inner + 14;
  const ringBins = [new Uint32Array(256), new Uint32Array(256), new Uint32Array(256)];
  const coreBins = [new Uint32Array(256), new Uint32Array(256), new Uint32Array(256)];
  let ringN = 0, coreN = 0;
  const ringLums = [], coreLums = [];

  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const p = y * w + x;
      const i = p * 3;
      const d = dist[p];
      if (d > inner && d <= outer) {
        for (let c = 0; c < 3; c++) ringBins[c][Math.min(255, Math.max(0, Math.round(baseRgb[i + c])))]++;
        ringLums.push(lumAt(baseRgb, i));
        ringN++;
      } else if (binMask[p]) {
        for (let c = 0; c < 3; c++) coreBins[c][Math.min(255, Math.max(0, Math.round(workFloat[i + c])))]++;
        coreLums.push(lumAt(workFloat, i));
        coreN++;
      }
    }
  }
  if (ringN < 24 || coreN < 12) return { applied: false };

  ringLums.sort((a, b) => a - b);
  coreLums.sort((a, b) => a - b);
  const ringP02 = ringLums[Math.floor(ringLums.length * 0.02)];
  const coreP02 = coreLums[Math.floor(coreLums.length * 0.02)];
  const ringMed = ringLums[ringLums.length >> 1];
  const coreMed = coreLums[coreLums.length >> 1];

  // Black level shift (clamped tightly so shadows never clip).
  const blackShift = clamp(ringP02 - coreP02, -10, 10);

  // Gamma alignment matching mid-tone response (especially effective on dark fabric/denim!).
  const rNorm = clamp((ringMed + 1) / 256, 0.02, 0.96);
  const cNorm = clamp((coreMed + 1) / 256, 0.02, 0.96);
  const gamma = clamp(Math.log(rNorm) / Math.log(cNorm), 0.84, 1.18);

  // Build exact CDF lookup table per channel mapping core histogram -> ring histogram.
  const luts = [new Uint8Array(256), new Uint8Array(256), new Uint8Array(256)];
  for (let c = 0; c < 3; c++) {
    const rCdf = new Float32Array(256);
    const cCdf = new Float32Array(256);
    let rAcc = 0, cAcc = 0;
    for (let v = 0; v < 256; v++) {
      rAcc += ringBins[c][v]; rCdf[v] = rAcc / ringN;
      cAcc += coreBins[c][v]; cCdf[v] = cAcc / coreN;
    }
    let j = 0;
    for (let v = 0; v < 256; v++) {
      while (j < 255 && rCdf[j] < cCdf[v]) j++;
      luts[c][v] = j;
    }
  }

  // Apply gently (strictly inside binMask, damped along sharp structural edges).
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const p = y * w + x;
      if (!binMask[p]) continue;
      const i = p * 3;
      const wgt = clamp(strength * 0.48 * (edgeDampFn ? edgeDampFn(p) : 1), 0, 0.75);
      if (wgt < 0.01) continue;
      for (let c = 0; c < 3; c++) {
        const v0 = clamp(workFloat[i + c], 0, 255);
        const histVal = luts[c][Math.round(v0)];
        const gamVal = clamp(255 * Math.pow(clamp((v0 + blackShift * 0.6) / 255, 0, 1), gamma), 0, 255);
        const target = histVal * 0.55 + gamVal * 0.45;
        workFloat[i + c] = v0 * (1 - wgt) + target * wgt;
      }
    }
  }
  return { applied: true, blackShift: Number(blackShift.toFixed(2)), gamma: Number(gamma.toFixed(3)) };
}

module.exports = {
  analyzeTextureRegion,
  patchMatchSynthesize,
  matchLocalHistogramAndTone,
};
