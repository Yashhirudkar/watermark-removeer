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

app.post('/api/jobs/:id/detect', wrap(async (req, res) => {
  const job = get(req);
  const shots = [];
  for (const [i, at] of [0.1, 0.5, 0.85].entries()) {
    const file = path.join(job.dir, `d${i}.png`);
    await video.snapshot(job.input, job.meta.duration * at, file);
    shots.push(await fs.promises.readFile(file));
  }
  const { box: b, model } = await ai.detect(shots);
  if (!b) throw fail(422, 'No watermark found. Drag a box around it instead.');
  const { width: W, height: H } = job.meta;
  res.json({ x: (b[1] / 1000) * W, y: (b[0] / 1000) * H, w: ((b[3] - b[1]) / 1000) * W, h: ((b[2] - b[0]) / 1000) * H, model });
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
  Object.assign(job, { box: { x, y, w, h }, mode, method: null, model: null, note: null, cost: 0, cancelled: false, status: 'processing', error: null });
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
  const { status, stage, progress, error, method, model, note, cost } = get(req);
  res.json({ status, stage, progress, error, method, model, note, cost });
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
  console.log(`Open http://localhost:${port}`);
  console.log(`Detect models: ${ai.detectModels().join(' -> ')}`);
  const fallbacks = [
    'smart-unblend',
    ...(process.env.ALLOW_RUNWARE_FALLBACK !== 'false' && runware.configured() ? runware.models().map((m) => `runware:${m}`) : []),
    ...ai.imageModels().map((m) => `gemini:${m}`),
    ...(process.env.ALLOW_LAMA_FALLBACK !== 'false' && lama.available() ? ['lama-fp32-onnx'] : []),
    ...(process.env.ALLOW_DELOGO_FALLBACK !== 'false' ? ['ffmpeg-delogo'] : []),
  ];
  console.log(`Auto chain: ${fallbacks.join(' -> ')}`);
  console.log(`Runware API: ${runware.configured() ? 'READY (' + runware.models().join(' -> ') + ')' : 'not configured'}`);
  console.log(`Local LaMa ONNX: ${lama.available() ? 'READY (' + lama.modelPath() + ')' : 'not found'}`);
});
server.requestTimeout = 0;
