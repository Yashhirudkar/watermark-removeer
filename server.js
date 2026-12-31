require('dotenv').config();
const express = require('express');
const multer = require('multer');
const sharp = require('sharp');
const path = require('path');
const fs = require('fs');
const { randomUUID } = require('crypto');
const video = require('./src/video');
const ai = require('./src/ai');
const processJob = require('./src/pipeline');
const runware = require('./src/runware');
const lama = require('./src/lama');
const touchUp = require('./src/touchup');
const { detectWatermark } = require('./src/detect');

const ROOT = path.join(__dirname, 'jobs');
fs.rmSync(ROOT, { recursive: true, force: true });
fs.mkdirSync(ROOT);
const jobs = new Map();
const app = express();
app.use(express.static(path.join(__dirname, 'public')));
app.use(express.json());

const fail = (status, message) => Object.assign(new Error(message), { status });
const wrap = (fn) => (req, res, next) => fn(req, res).catch(next);
const get = (req) => jobs.get(req.params.id) || (() => { throw fail(404, 'Job not found. Upload the video again.'); })();

const upload = multer({
  storage: multer.diskStorage({
    destination: (req, file, cb) => {
      req.id = randomUUID();
      req.dir = path.join(ROOT, req.id);
      fs.mkdir(req.dir, (e) => cb(e, req.dir));
    },
    filename: (req, file, cb) => cb(null, 'input' + path.extname(file.originalname).toLowerCase()),
  }),
  limits: { fileSize: Number(process.env.MAX_UPLOAD_MB || 500) * 1024 * 1024, files: 1 },
  fileFilter: (req, file, cb) => (/\.(mp4|mov|avi)$/i.test(file.originalname) ? cb(null, true) : cb(fail(400, 'Upload an MP4, MOV or AVI file.'))),
});

app.post('/api/upload', upload.single('video'), wrap(async (req, res) => {
  if (!req.file) throw fail(400, 'No video received.');
  try {
    const meta = await video.probe(req.file.path);
    const max = Number(process.env.MAX_SECONDS || 120);
    if (!(meta.duration <= max)) throw fail(400, `The video must be ${max} seconds or shorter.`);
    const preview = path.join(req.dir, 'preview.png');
    await video.snapshot(req.file.path, Math.min(1, meta.duration / 2), preview);
    Object.assign(meta, await sharp(preview).metadata().then(({ width, height }) => ({ width, height })));
    jobs.set(req.id, { input: req.file.path, dir: req.dir, meta, status: 'ready', progress: 0, used: Date.now() });
    res.json({ id: req.id, width: meta.width, height: meta.height });
  } catch (e) {
    fs.rmSync(req.dir, { recursive: true, force: true });
    throw e;
  }
}));

app.get('/api/jobs/:id/preview', wrap(async (req, res) => res.sendFile(path.join(get(req).dir, 'preview.png'))));

app.get('/api/jobs/:id/mask', wrap(async (req, res) => {
  const file = path.join(get(req).dir, 'detect_mask.png');
  if (!fs.existsSync(file)) throw fail(404, 'No detection mask available yet.');
  res.sendFile(file);
}));

app.post('/api/jobs/:id/detect', wrap(async (req, res) => {
  const job = get(req);
  if (job.detection && req.body?.force !== true) {
    return res.json({ ...job.detection, cached: true });
  }
  const detection = await detectWatermark(job, { jobId: req.params.id });
  if (!detection) throw fail(422, 'No watermark found. Drag a box around it instead.');
  job.detection = detection;
  job.maskCache = null;
  res.json(detection);
}));

let busy = false;
app.post('/api/jobs/:id/process', wrap(async (req, res) => {
  const job = get(req);
  if (busy) throw fail(409, 'Another video is processing. Try again when it finishes.');
  if (req.body.rights !== true) throw fail(400, 'Confirm that you have the right to edit this video.');
  const mode = ['auto', 'unblend', 'runware', 'lama', 'ai', 'delogo'].includes(req.body.mode) ? req.body.mode : 'auto';
  const { width: W, height: H } = job.meta;
  let { x, y, w, h } = req.body.box || {};
  if (![x, y, w, h].every(Number.isFinite)) throw fail(400, 'Select the watermark area first.');
  x = Math.max(0, Math.floor(x)); y = Math.max(0, Math.floor(y));
  w = Math.min(W - x, Math.ceil(w)); h = Math.min(H - y, Math.ceil(h));
  if (w < 4 || h < 4) throw fail(400, 'The selected area is too small.');
  busy = true;
  if (job.box && (Math.floor(job.box.x) !== x || Math.floor(job.box.y) !== y || Math.ceil(job.box.w) !== w || Math.ceil(job.box.h) !== h)) {
    job.maskCache = null;
  }
  Object.assign(job, { box: { x, y, w, h }, mode, method: null, model: null, note: null, verification: null, touchUp: null, cost: 0, cancelled: false, status: 'processing', error: null });
  processJob(job)
    .then(() => Object.assign(job, {
      status: 'done',
      progress: 100,
      stage: job.method === 'delogo'
        ? 'Done (local FFmpeg delogo)'
        : job.method === 'unblend'
          ? 'Done (Smart Unblend, FREE)'
          : job.method === 'lama'
            ? 'Done (local LaMa AI)'
            : `Done (${job.model || job.method}${job.cost > 0 ? `, $${job.cost.toFixed(3)}` : ''})`,
    }))
    .catch((e) => {
      if (!e.cancelled) console.error(e);
      Object.assign(job, { status: 'error', error: e.message, stage: e.cancelled ? 'Cancelled' : job.stage });
    })
    .finally(() => { busy = false; job.used = Date.now(); });
  res.status(202).json({ ok: true });
}));

app.post('/api/jobs/:id/cancel', wrap(async (req, res) => {
  const job = get(req);
  if (job.status !== 'processing') return res.json({ ok: false });
  job.cancelled = true;
  res.json({ ok: true });
}));

app.get('/api/jobs/:id', wrap(async (req, res) => {
  const { status, stage, progress, error, method, model, note, cost, touchUp: touchUpSummary } = get(req);
  res.json({ status, stage, progress, error, method, model, note, cost, touchUp: touchUpSummary || null });
}));

app.get('/api/jobs/:id/download', wrap(async (req, res) => {
  const job = get(req);
  if (job.status !== 'done') throw fail(409, 'The video is not ready yet.');
  res.download(path.join(job.dir, 'output.mp4'), 'cleaned.mp4');
}));

app.use((err, req, res, next) => {
  console.error(err.message);
  const status = err instanceof multer.MulterError ? 400 : err.status || 500;
  if (req.file === undefined && req.dir) fs.rmSync(req.dir, { recursive: true, force: true });
  res.status(status).json({ error: err.message });
});

setInterval(() => {
  for (const [id, job] of jobs) {
    if (job.status !== 'processing' && Date.now() - job.used > 3600e3) {
      fs.rmSync(job.dir, { recursive: true, force: true });
      jobs.delete(id);
    }
  }
}, 600e3).unref();

const port = process.env.PORT || 3000;
const server = app.listen(port, process.env.HOST || '127.0.0.1', () => {
  const [primaryDetect, ...fallbackDetect] = ai.detectModels();
  const deprecated = ai.deprecatedModelList();
  console.log(`Open http://localhost:${port}`);
  console.log(`Using default Gemini model: ${primaryDetect || 'none available'}`);
  console.log('Fallback models:');
  if (fallbackDetect.length) {
    fallbackDetect.forEach((m, idx) => console.log(`  ${idx + 1}. ${m}`));
  } else {
    console.log('  (none)');
  }
  if (deprecated.detect.length) {
    console.log(`Skipped deprecated detect models: ${deprecated.detect.join(', ')}`);
  }
  const fallbacks = [
    'gemini-detect (cached)',
    'corner+multiscale+temporal-mask',
    'static-tracking',
    'smart-unblend (if translucent)',
    'quality-verify',
    ...(process.env.ALLOW_LAMA_FALLBACK !== 'false' && lama.available() ? ['lama-fp32-onnx (keyframes+optical-flow)'] : []),
    'local-postprocess (14-stage)',
    'final-verify',
    ...(touchUp.enabled() ? ['gemini-final-touchup (optional)'] : []),
  ];
  console.log(`Auto pipeline: ${fallbacks.join(' -> ')}`);
  console.log(`Runware API: ${runware.available() ? 'READY (manual mode)' : `SKIPPED (${runware.disabledReason()})`}`);
  console.log(`Gemini API: ${ai.configured() ? `READY (${ai.keyCount()} key${ai.keyCount() === 1 ? '' : 's'}, model caching & fallback enabled)` : 'not configured'}`);
  console.log(`Local LaMa ONNX: ${lama.available() ? 'READY (' + lama.modelPath() + ')' : 'not found'}`);
});
server.requestTimeout = 0;
