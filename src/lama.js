const fs = require('fs');
const os = require('os');
const path = require('path');
const sharp = require('sharp');
const ort = require('onnxruntime-node');

const MODEL_SIZE = 512;
let sessionPromise = null;

function modelPath() {
  const configured = process.env.LAMA_MODEL_PATH || './lama_fp32.onnx';
  return path.isAbsolute(configured) ? configured : path.resolve(__dirname, '..', configured);
}

function available() {
  return fs.existsSync(modelPath());
}

async function getSession(onStatus) {
  if (!available()) {
    throw new Error(`LaMa model not found at ${modelPath()}. Place lama_fp32.onnx there or set LAMA_MODEL_PATH in .env.`);
  }
  if (!sessionPromise) {
    onStatus?.('Loading local LaMa AI model (~20s first run)...');
    const cpus = os.cpus().length;
    const threads = Math.max(1, Math.min(cpus, Number(process.env.LAMA_THREADS || 8)));
    sessionPromise = ort.InferenceSession.create(modelPath(), {
      executionProviders: ['cpu'],
      graphOptimizationLevel: 'all',
      intraOpNumThreads: threads,
    }).catch((e) => {
      sessionPromise = null;
      throw e;
    });
  }
  return sessionPromise;
}

async function inpaint(srcBuf, box, size, onStatus) {
  const session = await getSession(onStatus);
  const S = MODEL_SIZE;
  const hw = S * S;

  // Resize crop to LaMa native 512x512 RGB
  const rgb = await sharp(srcBuf)
    .resize(S, S, { fit: 'fill', kernel: 'lanczos3' })
    .removeAlpha()
    .raw()
    .toBuffer();

  const imgTensor = new Float32Array(3 * hw);
  for (let i = 0; i < hw; i++) {
    imgTensor[i] = rgb[i * 3] / 255;
    imgTensor[hw + i] = rgb[i * 3 + 1] / 255;
    imgTensor[2 * hw + i] = rgb[i * 3 + 2] / 255;
  }

  // Build padded binary mask in 512x512 space (1 = remove, 0 = keep)
  const scale = S / size;
  const pad = Math.max(4, Math.round(6 * scale));
  const x0 = Math.max(0, Math.floor(box.x * scale) - pad);
  const y0 = Math.max(0, Math.floor(box.y * scale) - pad);
  const x1 = Math.min(S, Math.ceil((box.x + box.w) * scale) + pad);
  const y1 = Math.min(S, Math.ceil((box.y + box.h) * scale) + pad);
  const maskTensor = new Float32Array(hw);
  for (let y = y0; y < y1; y++) {
    const row = y * S;
    for (let x = x0; x < x1; x++) maskTensor[row + x] = 1;
  }

  const outMap = await session.run({
    image: new ort.Tensor('float32', imgTensor, [1, 3, S, S]),
    mask: new ort.Tensor('float32', maskTensor, [1, 1, S, S]),
  });
  const outData = outMap[session.outputNames[0]].data;

  // Carve/LaMa-ONNX returns float32 CHW in [0, 255]
  const outRgb = Buffer.allocUnsafe(hw * 3);
  for (let i = 0; i < hw; i++) {
    const r = outData[i];
    const g = outData[hw + i];
    const b = outData[2 * hw + i];
    outRgb[i * 3] = r <= 0 ? 0 : r >= 255 ? 255 : Math.round(r);
    outRgb[i * 3 + 1] = g <= 0 ? 0 : g >= 255 ? 255 : Math.round(g);
    outRgb[i * 3 + 2] = b <= 0 ? 0 : b >= 255 ? 255 : Math.round(b);
  }

  return sharp(outRgb, { raw: { width: S, height: S, channels: 3 } })
    .resize(size, size, { fit: 'fill', kernel: 'lanczos3' })
    .png()
    .toBuffer();
}

module.exports = { available, modelPath, warmup: getSession, inpaint };
