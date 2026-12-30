// Fast exact squared Euclidean distance transform (Felzenszwalb & Huttenlocher 1D squared EDT).
function edt1d(f, n, v, z, out) {
  let k = 0;
  v[0] = 0;
  z[0] = -Infinity;
  z[1] = Infinity;
  for (let q = 1; q < n; q++) {
    let s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while (s <= z[k]) {
      k--;
      s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = Infinity;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    const dx = q - v[k];
    out[q] = dx * dx + f[v[k]];
  }
}

function distanceFromMask(maskBin, w, h) {
  const INF = 1e12;
  const hw = w * h;
  const g = new Float64Array(hw);
  const maxDim = Math.max(w, h);
  const f = new Float64Array(maxDim);
  const v = new Int32Array(maxDim);
  const z = new Float64Array(maxDim + 1);
  const out = new Float64Array(maxDim);

  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) f[y] = maskBin[y * w + x] ? 0 : INF;
    edt1d(f, h, v, z, out);
    for (let y = 0; y < h; y++) g[y * w + x] = out[y];
  }
  const dist = new Float32Array(hw);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) f[x] = g[row + x];
    edt1d(f, w, v, z, out);
    for (let x = 0; x < w; x++) dist[row + x] = Math.sqrt(out[x]);
  }
  return dist;
}

module.exports = { distanceFromMask };
