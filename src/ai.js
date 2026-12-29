const { GoogleGenAI } = require('@google/genai');

const DEFAULT_DETECT_FALLBACKS = [
  'gemini-3-flash-preview',
  'gemini-3.1-flash-lite',
  'gemini-3.5-flash-lite',
  'gemini-2.5-flash',
  'gemini-flash-lite-latest',
  'gemini-3.8-flash',
];
const DEFAULT_IMAGE_FALLBACKS = [
  'gemini-nano-banana-2.1',
  'gemini-3.1-flash-image',
  'gemini-3.1-flash-lite-image',
  'gemini-2.5-flash-image',
  'gemini-3-pro-image',
];

let detectClient, imageClient;
const getClient = (kind) => {
  if (!process.env.GEMINI_API_KEY) throw new Error('GEMINI_API_KEY is missing. Add it to .env and restart.');
  if (kind === 'detect') return (detectClient ||= new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY, httpOptions: { timeout: 20_000 } }));
  return (imageClient ||= new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY, httpOptions: { timeout: 60_000 } }));
};

const modelList = (primaryEnv, defaultPrimary, fallbackEnv, defaultFallbacks) => {
  const primary = (process.env[primaryEnv] || defaultPrimary).trim();
  const extra = process.env[fallbackEnv] !== undefined ? process.env[fallbackEnv].split(',') : defaultFallbacks;
  return [...new Set([primary, ...extra].map((s) => s.trim()).filter(Boolean))];
};

const detectModels = () => modelList('DETECT_MODEL', 'gemini-flash-latest', 'DETECT_FALLBACK_MODELS', DEFAULT_DETECT_FALLBACKS);
const imageModels = () => modelList('IMAGE_MODEL', 'gemini-nano-banana-3', 'IMAGE_FALLBACK_MODELS', DEFAULT_IMAGE_FALLBACKS);

const img = (buf) => ({ inlineData: { mimeType: 'image/png', data: buf.toString('base64') } });
const isHardQuota = (e) => e?.status === 429 && /\blimit:\s*0\b/i.test(String(e?.message || ''));
const isAuthError = (e) => e?.status === 401 || e?.status === 403;
const isSkipModelError = (e) => isHardQuota(e) || e?.status === 404 || e?.status === 400;
const isTransient = (e) => !isHardQuota(e) && (!e?.status || e.status === 429 || e.status >= 500);

async function retry(fn, tries = 2) {
  for (let i = 1; ; i++) {
    try { return await fn(); }
    catch (e) {
      if (i >= tries || !isTransient(e)) throw e;
      await new Promise((r) => setTimeout(r, 1500 * i));
    }
  }
}

async function withFallback(models, skipModels, label, fn) {
  const errors = [];
  for (const model of models) {
    if (skipModels?.has(model)) continue;
    try {
      const value = await retry(() => fn(model), 2);
      return { value, model };
    } catch (e) {
      if (isAuthError(e)) throw e;
      if (skipModels && isSkipModelError(e)) skipModels.add(model);
      const reason = isHardQuota(e) ? 'free tier limit: 0' : (e?.status ? `HTTP ${e.status}` : (e?.message || 'error'));
      console.warn(`[ai:${label}] ${model} failed (${reason}), trying next fallback...`);
      errors.push({ model, error: e, hardQuota: isHardQuota(e) });
    }
  }
  if (!errors.length) {
    throw Object.assign(new Error(`No available Gemini ${label} models left.`), { code: 'NO_MODELS', hardQuota: true });
  }
  if (errors.every((x) => x.hardQuota)) {
    throw Object.assign(
      new Error(`All Gemini ${label} models hit Free Tier quota limit: 0 (${errors.map((x) => x.model).join(', ')}). Enable billing at https://aistudio.google.com/rate-limit.`),
      { status: 429, hardQuota: true },
    );
  }
  const last = errors[errors.length - 1].error;
  throw Object.assign(
    new Error(`All Gemini ${label} models failed (${errors.map((x) => x.model).join(', ')}). Last error: ${last.message}`),
    { status: last.status, hardQuota: errors.some((x) => x.hardQuota) },
  );
}

function parseBox(text) {
  const clean = String(text || '').trim().replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '');
  const box = JSON.parse(clean).box_2d;
  if (box === null || box === undefined) return null;
  if (!Array.isArray(box) || box.length !== 4 || !box.every((v) => Number.isFinite(Number(v)))) {
    throw new Error('Detection returned an invalid bounding box.');
  }
  return box.map(Number);
}

exports.detect = async (frames) => {
  const { value, model } = await withFallback(detectModels(), new Set(), 'detect', async (model) => {
    const res = await getClient('detect').models.generateContent({
      model,
      contents: [...frames.map(img), { text: 'These are frames of one video. Find the static overlaid watermark or logo that appears in the same place. Reply as JSON: {"box_2d":[ymin,xmin,ymax,xmax]} scaled 0-1000, or {"box_2d":null} if there is none.' }],
      config: { responseMimeType: 'application/json' },
    });
    return parseBox(res.text);
  });
  return { box: value, model };
};

exports.inpaint = async (crop, box, size, previous, skipModels) => {
  const n = (v) => Math.round((v / size) * 1000);
  const parts = [img(crop), { text: `Edit the first image. Remove the watermark inside box [ymin,xmin,ymax,xmax] = [${n(box.y)},${n(box.x)},${n(box.y + box.h)},${n(box.x + box.w)}] (0-1000 scale) and reconstruct the background behind it. Keep framing, scale, colors, grain and everything outside the box identical. Return only the image.` }];
  if (previous) parts.push({ text: 'The next image is the cleaned previous frame. Match its reconstructed texture for consistency, following any motion in the first image.' }, img(previous));

  const { value, model } = await withFallback(imageModels(), skipModels, 'image', async (model) => {
    const res = await getClient('image').models.generateContent({
      model,
      contents: parts,
      config: { responseModalities: ['IMAGE'], imageConfig: { aspectRatio: '1:1' } },
    });
    const out = res.candidates?.[0]?.content?.parts?.find((p) => p.inlineData);
    if (!out) throw new Error('Gemini returned no image (the request may have been blocked).');
    return Buffer.from(out.inlineData.data, 'base64');
  });
  return { buffer: value, model };
};

exports.detectModels = detectModels;
exports.imageModels = imageModels;
exports.isHardQuota = isHardQuota;
