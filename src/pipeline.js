const fs = require('fs/promises');
const path = require('path');
const sharp = require('sharp');
const video = require('./video');
const ai = require('./ai');
const runware = require('./runware');
const lama = require('./lama');
const unblend = require('./unblend');

// Square crop around the watermark, giving the model surrounding context.
function region(b, W, H, contextScale = 1.6) {
  const max = Math.min(W, H) & ~1;
  const size = Math.min(max, Math.max(256, Math.round(Math.max(b.w, b.h) * contextScale))) & ~1;
  if (b.w > size - 8 || b.h > size - 8) throw new Error('The selected area is too large for AI crop. Select only the watermark or use local FFmpeg delogo.');
  const at = (c, limit) => Math.max(0, Math.min(limit - size, Math.round(c - size / 2))) & ~1;
  return { size, x: at(b.x + b.w / 2, W), y: at(b.y + b.h / 2, H) };
}

// Mean pixel change around the watermark (the watermark itself is ignored).
function change(a, b, box, size) {
  let sum = 0, n = 0;
  for (let y = 0; y < size; y += 2) for (let x = 0; x < size; x += 2) {
    if (x >= box.x - 8 && x < box.x + box.w + 8 && y >= box.y - 8 && y < box.y + box.h + 8) continue;
    const i = (y * size + x) * 3;
    for (let c = 0; c < 3; c++, n++) sum += Math.abs(a[i + c] - b[i + c]);
  }
  return n ? sum / n : Infinity;
}

const makeCancelled = () => Object.assign(new Error('Job cancelled.'), { cancelled: true });
const checkCancel = (job) => { if (job.cancelled) throw makeCancelled(); };

async function makeMask(local, size) {
  const rect = `<svg width="${size}" height="${size}"><rect width="100%" height="100%" fill="black"/><rect x="${local.x - 6}" y="${local.y - 6}" width="${local.w + 12}" height="${local.h + 12}" fill="white"/></svg>`;
  return sharp(Buffer.from(rect)).blur(2).extractChannel(0).raw().toBuffer();
}

async function runDelogo(job, note) {
  const { input, dir, meta, box } = job;
  checkCancel(job);
  Object.assign(job, {
    method: 'delogo',
    model: 'ffmpeg-delogo',
    note: note || null,
    stage: 'Removing watermark locally (FFmpeg delogo)',
    progress: 5,
  });
  await video.delogo(input, meta, box, path.join(dir, 'output.mp4'), (p) => {
    job.progress = 5 + Math.round(p * 94);
  });
}

async function runFrameInpaint(job, engine, opts = {}) {
  const { input, dir, meta, box } = job;
  const frames = path.join(dir, 'frames'), patches = path.join(dir, 'patches');
  try {
    const context = engine === 'lama' ? 2.2 : engine === 'runware' ? 2.0 : 1.6;
    const r = region(box, meta.width, meta.height, context);
    const local = { x: box.x - r.x, y: box.y - r.y, w: box.w, h: box.h };
    for (const d of [frames, patches]) {
      await fs.rm(d, { recursive: true, force: true });
      await fs.mkdir(d);
    }
    Object.assign(job, {
      method: engine,
      model: engine === 'lama' ? 'lama-fp32-onnx' : null,
      note: opts.note || null,
      stage: 'Extracting frames',
      progress: 2,
      calls: 0,
      cost: 0,
    });
    await video.extract(input, meta, r, frames);
    const files = (await fs.readdir(frames)).sort();
    const mask = await makeMask(local, r.size);
    const limit = Number(process.env.MAX_AI_CALLS || 300);
    const threshold = Number(process.env.SCENE_THRESHOLD || 6);
    const skipModels = new Set();
    if (engine === 'lama') {
      await lama.warmup((msg) => { job.stage = msg; });
    }
    let key, patch, cleaned, lastModel = engine === 'lama' ? 'lama-fp32-onnx' : null;
    let totalMs = 0, timedEdits = 0;

    for (const [i, file] of files.entries()) {
      checkCancel(job);
      const src = path.join(frames, file);
      const raw = await sharp(src).removeAlpha().raw().toBuffer();
      // Unchanged background reuses the last patch, which prevents flicker and lowers cost.
      if (!key || change(raw, key, local, r.size) > threshold) {
        if (engine !== 'lama' && job.calls >= limit) {
          throw new Error(`Reached MAX_AI_CALLS (${limit}). Use a shorter clip or raise the limit.`);
        }
        job.calls++;
        const t0 = Date.now();
        let result;
        if (engine === 'lama') {
          result = await lama.inpaint(await fs.readFile(src), local, r.size, (msg) => { job.stage = msg; });
          lastModel = 'lama-fp32-onnx';
        } else if (engine === 'runware') {
          const out = await runware.inpaint(await fs.readFile(src), local, r.size, skipModels);
          result = out.buffer;
          lastModel = out.model;
          job.model = out.model;
          job.cost = Number(((job.cost || 0) + (out.cost || 0)).toFixed(6));
        } else {
          const out = await ai.inpaint(await fs.readFile(src), local, r.size, cleaned, skipModels);
          result = out.buffer;
          lastModel = out.model;
          job.model = out.model;
        }
        totalMs += Date.now() - t0;
        timedEdits++;
        const rgb = await sharp(result).resize(r.size, r.size, { fit: 'fill' }).removeAlpha().raw().toBuffer();
        const info = { raw: { width: r.size, height: r.size, channels: 3 } };
        cleaned = engine === 'gemini' ? await sharp(rgb, info).png().toBuffer() : null;
        patch = await sharp(rgb, info).joinChannel(mask, { raw: { width: r.size, height: r.size, channels: 1 } }).png().toBuffer();
        key = raw;
      }
      await fs.writeFile(path.join(patches, file), patch);
      const avgSec = timedEdits ? totalMs / timedEdits / 1000 : 0;
      const eta = engine === 'lama' && avgSec > 0 ? ` · ~${Math.ceil(((files.length - i - 1) * avgSec) / 60)}m max left` : '';
      const spend = engine === 'runware' && job.cost > 0 ? `, $${job.cost.toFixed(3)}` : '';
      const label = engine === 'lama' ? 'Local LaMa AI' : lastModel;
      Object.assign(job, {
        stage: `Cleaning frame ${i + 1} of ${files.length} (${job.calls} edits, ${label}${spend}${eta})`,
        progress: 5 + Math.round(((i + 1) / files.length) * 85),
      });
    }

    checkCancel(job);
    job.stage = 'Building video';
    await video.merge(input, meta, r, patches, path.join(dir, 'output.mp4'), (p) => { job.progress = 90 + Math.round(p * 9); });
  } finally {
    await Promise.all([frames, patches].map((d) => fs.rm(d, { recursive: true, force: true })));
  }
}

module.exports = async function process_(job) {
  const mode = job.mode || 'auto';
  const allowRunware = process.env.ALLOW_RUNWARE_FALLBACK !== 'false' && runware.configured();
  const allowLama = process.env.ALLOW_LAMA_FALLBACK !== 'false' && lama.available();
  const allowDelogo = process.env.ALLOW_DELOGO_FALLBACK !== 'false';

  if (mode === 'delogo') return runDelogo(job);
  if (mode === 'unblend') return unblend.run(job);
  if (mode === 'lama') return runFrameInpaint(job, 'lama');
  if (mode === 'runware') return runFrameInpaint(job, 'runware');
  if (mode === 'ai') return runFrameInpaint(job, 'gemini');

  // Auto mode chain: Smart Unblend (translucent logos, instant & free) -> Runware -> Gemini -> Local LaMa AI -> FFmpeg delogo
  try {
    await unblend.run(job, { requireAuto: true });
    return;
  } catch (err) {
    if (err?.cancelled) throw err;
    console.warn(`[pipeline] ${err.message}, trying AI engines...`);
  }

  const chain = [
    ...(allowRunware ? ['runware'] : []),
    ...(process.env.GEMINI_API_KEY ? ['gemini'] : []),
    ...(allowLama ? ['lama'] : []),
  ];
  const reasons = [];

  for (const engine of chain) {
    try {
      const note = reasons.length ? `${reasons.join('; ')} — used ${engine === 'lama' ? 'free local LaMa AI (ONNX)' : engine}` : null;
      await runFrameInpaint(job, engine, { note });
      return;
    } catch (err) {
      if (err?.cancelled) throw err;
      const reason = err?.hardQuota
        ? `${engine} quota/credits unavailable`
        : `${engine} failed (${err.message.slice(0, 90)})`;
      console.warn(`[pipeline] ${reason}, trying next fallback...`);
      reasons.push(reason);
    }
  }

  if (allowDelogo) {
    await runDelogo(job, `${reasons.join('; ')} — used free local FFmpeg delogo`);
    return;
  }
  throw new Error(reasons.join('; ') || 'No removal provider is configured.');
};
