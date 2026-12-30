const https = require('https');
const { randomUUID } = require('crypto');
const sharp = require('sharp');

const DEFAULT_FALLBACKS = [
  'bfl:flux@erase',
  'google:gemini-nano-banana@3',
  'google:nano-banana@2.1',
];

const NET_COOLDOWN_MS = 5 * 60 * 1000;
let permanentlyDisabled = false;
let disabledReasonText = null;
let cooldownUntil = 0;

const configured = () => Boolean((process.env.RUNWARE_API_KEY || '').trim());
const available = () => configured() && !permanentlyDisabled && Date.now() >= cooldownUntil;
const disabledReason = () => {
  if (!configured()) return 'RUNWARE_API_KEY not configured';
  if (permanentlyDisabled) return disabledReasonText || 'unavailable';
  if (Date.now() < cooldownUntil) return disabledReasonText || 'temporarily unavailable after network failure';
  return null;
};
const resetAvailability = () => {
  permanentlyDisabled = false;
  disabledReasonText = null;
  cooldownUntil = 0;
};

function models() {
  const primary = (process.env.RUNWARE_MODEL || 'runware:300@1').trim();
  const extra = process.env.RUNWARE_FALLBACK_MODELS !== undefined
    ? process.env.RUNWARE_FALLBACK_MODELS.split(',')
    : DEFAULT_FALLBACKS;
  return [...new Set([primary, ...extra].map((s) => s.trim()).filter(Boolean))];
}

// Force IPv4: Node/undici fetch can hit IPv6 connect timeouts to api.runware.ai on Windows.
function postJson(url, token, payload, timeoutMs = 90_000) {
  return new Promise((resolve, reject) => {
    const body = JSON.stringify(payload);
    const u = new URL(url);
    const req = https.request({
      hostname: u.hostname,
      port: 443,
      path: u.pathname,
      method: 'POST',
      family: 4,
      timeout: timeoutMs,
      headers: {
        Authorization: `Bearer ${token}`,
        'Content-Type': 'application/json',
        'Content-Length': Buffer.byteLength(body),
      },
    }, (res) => {
      let data = '';
      res.on('data', (c) => (data += c));
      res.on('end', () => resolve({ status: res.statusCode, text: data }));
    });
    req.on('timeout', () => req.destroy(new Error(`Runware request timed out after ${timeoutMs}ms`)));
    req.on('error', reject);
    req.write(body);
    req.end();
  });
}

function downloadBuffer(url, timeoutMs = 45_000) {
  return new Promise((resolve, reject) => {
    const u = new URL(url);
    const req = https.get({ hostname: u.hostname, path: u.pathname + u.search, family: 4, timeout: timeoutMs }, (res) => {
      if (res.statusCode >= 300 && res.statusCode < 400 && res.headers.location) {
        res.resume();
        return downloadBuffer(res.headers.location, timeoutMs).then(resolve, reject);
      }
      if (res.statusCode !== 200) {
        res.resume();
        return reject(new Error(`Failed to download Runware image (HTTP ${res.statusCode})`));
      }
      const chunks = [];
      res.on('data', (c) => chunks.push(c));
      res.on('end', () => resolve(Buffer.concat(chunks)));
    });
    req.on('timeout', () => req.destroy(new Error(`Runware image download timed out after ${timeoutMs}ms`)));
    req.on('error', reject);
  });
}

function buildTask(model, imgUri, maskUri, box, size) {
  const base = {
    taskType: 'imageInference',
    taskUUID: randomUUID(),
    model,
    outputFormat: 'PNG',
    outputType: 'base64Data',
    includeCost: true,
  };
  if (model === 'runware:300@1' || model === 'bfl:flux@erase') {
    const task = { ...base, inputs: { image: imgUri, mask: maskUri } };
    if (model === 'bfl:flux@erase') task.settings = { dilatePixels: 6 };
    return task;
  }
  if (model.startsWith('google:')) {
    const n = (v) => Math.round((v / size) * 1000);
    return {
      ...base,
      positivePrompt: `Remove the watermark inside box [ymin,xmin,ymax,xmax] = [${n(box.y)},${n(box.x)},${n(box.y + box.h)},${n(box.x + box.w)}] (0-1000 scale) and reconstruct the background naturally. Keep framing, scale, colors, grain and everything outside the box identical.`,
      width: 1024,
      height: 1024,
      inputs: { referenceImages: [imgUri] },
    };
  }
  return {
    ...base,
    positivePrompt: 'clean natural background matching surroundings, seamless texture, no text, no logo, no watermark',
    seedImage: imgUri,
    maskImage: maskUri,
    width: Math.max(512, Math.min(1024, Math.ceil(size / 64) * 64)),
    height: Math.max(512, Math.min(1024, Math.ceil(size / 64) * 64)),
    steps: 20,
    strength: 1.0,
  };
}

const isAuthCode = (code, status) => status === 401 || status === 403 || /invalidApiKey|unauthorized/i.test(code);
const isSkipCode = (code, status) => status === 404 || status === 400 || /thirdPartyInsufficientCredits|unsupported|invalidModel/i.test(code);
const isNoCreditCode = (code) => /insufficientCredits/i.test(code) && !/thirdParty/i.test(code);

async function makeBinaryMaskPng(box, size) {
  const x = Math.max(0, Math.floor(box.x - 6));
  const y = Math.max(0, Math.floor(box.y - 6));
  const w = Math.min(size - x, Math.ceil(box.w + 12));
  const h = Math.min(size - y, Math.ceil(box.h + 12));
  const svg = `<svg width="${size}" height="${size}"><rect width="100%" height="100%" fill="#000000"/><rect x="${x}" y="${y}" width="${w}" height="${h}" fill="#ffffff"/></svg>`;
  return sharp(Buffer.from(svg)).png().toBuffer();
}

async function callModel(token, task) {
  const res = await postJson('https://api.runware.ai/v1', token, [task]);
  let json;
  try { json = JSON.parse(res.text); }
  catch { throw Object.assign(new Error(`Runware returned non-JSON (HTTP ${res.status})`), { status: res.status }); }

  if (json.errors?.length) {
    const first = json.errors[0];
    const code = first.code || '';
    throw Object.assign(new Error(first.message || `Runware error (${code})`), { status: res.status, code });
  }
  const item = json.data?.[0];
  if (!item) throw Object.assign(new Error('Runware returned empty data.'), { status: res.status });
  let buffer;
  if (item.imageBase64Data) {
    buffer = Buffer.from(item.imageBase64Data, 'base64');
  } else if (item.imageDataURI) {
    buffer = Buffer.from(item.imageDataURI.split(',')[1], 'base64');
  } else if (item.imageURL) {
    buffer = await downloadBuffer(item.imageURL);
  } else {
    throw new Error('Runware response contained no image data.');
  }
  return { buffer, cost: Number(item.cost || 0) };
}

async function inpaint(cropBuf, box, size, skipModels) {
  const token = (process.env.RUNWARE_API_KEY || '').trim();
  if (!token) throw new Error('RUNWARE_API_KEY is missing. Add it to .env and restart.');
  if (permanentlyDisabled) {
    throw Object.assign(new Error(`Runware skipped: ${disabledReasonText}`), { hardQuota: true });
  }
  if (Date.now() < cooldownUntil) {
    throw Object.assign(new Error(`Runware temporarily disabled: ${disabledReasonText}`), { hardQuota: false });
  }

  const maskBuf = await makeBinaryMaskPng(box, size);
  const imgUri = `data:image/png;base64,${cropBuf.toString('base64')}`;
  const maskUri = `data:image/png;base64,${maskBuf.toString('base64')}`;

  const errors = [];
  for (const model of models()) {
    if (skipModels?.has(model)) continue;
    for (let attempt = 1; attempt <= 2; attempt++) {
      const task = buildTask(model, imgUri, maskUri, box, size);
      try {
        const out = await callModel(token, task);
        disabledReasonText = null;
        cooldownUntil = 0;
        return { buffer: out.buffer, model, cost: out.cost };
      } catch (e) {
        const code = e.code || '';
        if (isAuthCode(code, e.status)) {
          permanentlyDisabled = true;
          disabledReasonText = 'authentication failed';
          console.warn('[runware] Disabled for this process (invalid API key / unauthorized).');
          throw Object.assign(e, { status: 401, hardQuota: true });
        }
        if (isNoCreditCode(code)) {
          permanentlyDisabled = true;
          disabledReasonText = 'insufficient credits';
          console.warn('[runware] Disabled for this process (insufficient credits).');
          throw Object.assign(e, { hardQuota: true });
        }
        if (isSkipCode(code, e.status)) {
          skipModels?.add(model);
          console.warn(`[runware] ${model} skipped (${code || e.status}): ${e.message}`);
          errors.push({ model, error: e, hardQuota: /InsufficientCredits/i.test(code) });
          break;
        }
        const isNetErr = !e.status || /timed out|ECONN|ENOTFOUND|EAI_AGAIN/i.test(e.message);
        if (attempt < 2 && !isNetErr) {
          await new Promise((r) => setTimeout(r, 1000));
          continue;
        }
        if (isNetErr) {
          cooldownUntil = Date.now() + NET_COOLDOWN_MS;
          disabledReasonText = `network failure (${e.message.slice(0, 60)})`;
          console.warn(`[runware] Temporarily disabled for 5m after network failure: ${e.message}`);
          throw Object.assign(e, { hardQuota: false });
        }
        console.warn(`[runware] ${model} failed (${code || e.status || e.message}), trying next fallback...`);
        errors.push({ model, error: e, hardQuota: false });
      }
    }
  }
  if (!errors.length) {
    throw Object.assign(new Error('No available Runware models left.'), { hardQuota: true });
  }
  const last = errors[errors.length - 1].error;
  if (errors.every((x) => x.hardQuota)) {
    permanentlyDisabled = true;
    disabledReasonText = 'credits unavailable across all models';
  }
  throw Object.assign(
    new Error(`All Runware models failed (${errors.map((x) => x.model).join(', ')}). Last error: ${last.message}`),
    { status: last.status, hardQuota: errors.every((x) => x.hardQuota) },
  );
}

module.exports = { configured, available, disabledReason, resetAvailability, models, inpaint };
