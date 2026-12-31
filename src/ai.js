const fs = require('fs');
const path = require('path');
const { GoogleGenAI } = require('@google/genai');
const { createHash } = require('crypto');

const DEFAULT_DETECT_MODEL = 'gemini-3.1-flash-lite';
const DEFAULT_DETECT_FALLBACKS = [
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
// Known deprecated detect models that return HTTP 404 — excluded from default runtime probing.
const DEFAULT_DEPRECATED_DETECT = [
  'gemini-flash-latest',
  'gemini-3-flash-preview',
];

const DEFAULT_COOLDOWN_MS = 15_000;
const CACHED_MODEL_MAX_FAILURES = Math.max(2, Number(process.env.GEMINI_MAX_MODEL_FAILURES || 2));
const clientPool = new Map();
const permanentlyExhaustedKeys = new Set();
const exhaustedKeyModels = new Set();
const keyCooldownUntil = new Map();
const deprecatedModels = {
  detect: new Set(DEFAULT_DEPRECATED_DETECT),
  image: new Set(),
};
const preferredModel = { detect: null, image: null };
const cachedFailures = { detect: 0, image: 0 };
let loadedCachePath = null;
let lastKeySignature = '';
let stateMutex = Promise.resolve();

function cacheFilePath() {
  const configured = (process.env.GEMINI_CACHE_PATH || '').trim();
  return configured ? path.resolve(configured) : path.resolve(__dirname, '..', '.gemini-cache.json');
}

function loadModelCache() {
  const file = cacheFilePath();
  if (loadedCachePath === file) return;
  loadedCachePath = file;
  deprecatedModels.detect = new Set(process.env.ALLOW_DEPRECATED_DETECT === 'true' ? [] : DEFAULT_DEPRECATED_DETECT);
  deprecatedModels.image = new Set();
  preferredModel.detect = null;
  preferredModel.image = null;
  cachedFailures.detect = 0;
  cachedFailures.image = 0;

  if (process.env.GEMINI_RESET_CACHE === 'true' || !fs.existsSync(file)) return;
  try {
    const raw = JSON.parse(fs.readFileSync(file, 'utf8'));
    if (Array.isArray(raw?.deprecated?.detect)) {
      for (const m of raw.deprecated.detect) if (typeof m === 'string' && m.trim()) deprecatedModels.detect.add(m.trim());
    }
    if (Array.isArray(raw?.deprecated?.image)) {
      for (const m of raw.deprecated.image) if (typeof m === 'string' && m.trim()) deprecatedModels.image.add(m.trim());
    }
    if (typeof raw?.preferred?.detect === 'string' && raw.preferred.detect.trim() && !deprecatedModels.detect.has(raw.preferred.detect.trim())) {
      preferredModel.detect = raw.preferred.detect.trim();
    }
    if (typeof raw?.preferred?.image === 'string' && raw.preferred.image.trim() && !deprecatedModels.image.has(raw.preferred.image.trim())) {
      preferredModel.image = raw.preferred.image.trim();
    }
  } catch (err) {
    console.warn(`[ai] Ignoring unreadable model cache (${file}): ${err.message}`);
  }
}

function saveModelCache() {
  const file = cacheFilePath();
  const payload = {
    version: 1,
    preferred: {
      detect: preferredModel.detect || null,
      image: preferredModel.image || null,
    },
    deprecated: {
      detect: [...deprecatedModels.detect].sort(),
      image: [...deprecatedModels.image].sort(),
    },
    updatedAt: new Date().toISOString(),
  };
  try {
    const dir = path.dirname(file);
    fs.mkdirSync(dir, { recursive: true });
    const tmp = `${file}.${process.pid}.tmp`;
    fs.writeFileSync(tmp, JSON.stringify(payload, null, 2) + '\n', 'utf8');
    fs.renameSync(tmp, file);
  } catch (err) {
    console.warn(`[ai] Could not persist model cache (${file}): ${err.message}`);
  }
}

function markModelDeprecated(label, model) {
  loadModelCache();
  let changed = false;
  if (!deprecatedModels[label].has(model)) {
    deprecatedModels[label].add(model);
    changed = true;
  }
  if (preferredModel[label] === model) {
    preferredModel[label] = null;
    cachedFailures[label] = 0;
    changed = true;
  }
  if (changed) saveModelCache();
}

function markModelWorking(label, model) {
  loadModelCache();
  cachedFailures[label] = 0;
  let changed = false;
  if (preferredModel[label] !== model) {
    preferredModel[label] = model;
    changed = true;
  }
  if (deprecatedModels[label].delete(model)) changed = true;
  if (changed) {
    saveModelCache();
    console.log(`[ai:${label}] Saved working model to cache: ${model}`);
  }
}

// Load persisted cache eagerly at module init so startup logs reflect cached/deprecated state immediately.
loadModelCache();

function withStateLock(fn) {
  const next = stateMutex.then(fn, fn);
  stateMutex = next.catch(() => {});
  return next;
}

/** Collect deduplicated Gemini API keys from GEMINI_API_KEYS and fallback single-key env vars. */
function getApiKeys() {
  const keys = [];
  const rawMulti = (process.env.GEMINI_API_KEYS || '').trim();
  if (rawMulti) {
    for (const part of rawMulti.split(/[,\r\n;]+/)) {
      const k = part.trim();
      if (k) keys.push(k);
    }
  }
  for (const name of ['GEMINI_API_KEY', 'GEMINI_API_KEY_2']) {
    const k = (process.env[name] || '').trim();
    if (k) keys.push(k);
  }
  return [...new Set(keys)];
}

/** Reset cached clients and per-key failure/cooldown tracking (keeps persistent model cache). */
function resetKeyState() {
  permanentlyExhaustedKeys.clear();
  exhaustedKeyModels.clear();
  keyCooldownUntil.clear();
  clientPool.clear();
}

/** Clear persistent model cache state and reload cleanly from disk (or defaults). */
function resetModelCache({ deleteFile = false } = {}) {
  const file = cacheFilePath();
  if (deleteFile) {
    try { fs.rmSync(file, { force: true }); } catch {}
  }
  loadedCachePath = null;
  loadModelCache();
}

async function syncAndGetKeys() {
  const keys = getApiKeys();
  const sig = keys.map((k) => createHash('sha256').update(k).digest('hex')).join(',');
  await withStateLock(() => {
    if (sig !== lastKeySignature) {
      resetKeyState();
      lastKeySignature = sig;
    }
  });
  return keys;
}

const configured = () => getApiKeys().length > 0;
const keyCount = () => getApiKeys().length;

function getClientForKey(kind, keyIndex, apiKey) {
  const apiVersion = (process.env.GEMINI_API_VERSION || '').trim();
  const keyDigest = createHash('sha256').update(apiKey).digest('hex').slice(0, 16);
  const poolKey = `${kind}:${keyIndex}:${apiVersion || 'default'}:${keyDigest}`;
  let client = clientPool.get(poolKey);
  if (!client) {
    const timeout = kind === 'detect' ? 20_000 : 60_000;
    const opts = { apiKey, httpOptions: { timeout } };
    if (apiVersion) opts.apiVersion = apiVersion;
    client = new GoogleGenAI(opts);
    clientPool.set(poolKey, client);
  }
  return client;
}

const modelList = (primaryEnv, defaultPrimary, fallbackEnv, defaultFallbacks) => {
  const primary = (process.env[primaryEnv] || defaultPrimary).trim();
  const extra = process.env[fallbackEnv] !== undefined ? process.env[fallbackEnv].split(',') : defaultFallbacks;
  return [...new Set([primary, ...extra].map((s) => s.trim()).filter(Boolean))];
};

const orderedActiveModels = (label, rawList) => {
  loadModelCache();
  const deprecated = deprecatedModels[label];
  const filtered = rawList.filter((m) => !deprecated.has(m));
  const cached = preferredModel[label];
  if (cached && !deprecated.has(cached)) {
    return [cached, ...filtered.filter((m) => m !== cached)];
  }
  return filtered;
};

const detectModels = () => orderedActiveModels(
  'detect',
  modelList('DETECT_MODEL', DEFAULT_DETECT_MODEL, 'DETECT_FALLBACK_MODELS', DEFAULT_DETECT_FALLBACKS),
);
const imageModels = () => orderedActiveModels(
  'image',
  modelList('IMAGE_MODEL', 'gemini-nano-banana-3', 'IMAGE_FALLBACK_MODELS', DEFAULT_IMAGE_FALLBACKS),
);
const cachedModels = () => {
  loadModelCache();
  return { detect: preferredModel.detect, image: preferredModel.image };
};
const deprecatedModelList = () => {
  loadModelCache();
  return { detect: [...deprecatedModels.detect].sort(), image: [...deprecatedModels.image].sort() };
};

const img = (buf) => ({ inlineData: { mimeType: 'image/png', data: buf.toString('base64') } });

function sanitizeMessage(text, keys) {
  let out = String(text || '');
  keys.forEach((k, idx) => {
    if (k && out.includes(k)) out = out.split(k).join(`Gemini Key #${idx + 1}`);
  });
  return out;
}

function getStatus(e) {
  const num = Number(e?.status || e?.statusCode || (Number.isFinite(Number(e?.code)) ? e.code : 0));
  if (num > 0) return num;
  const m = String(e?.message || '').match(/"code"\s*:\s*(\d{3})/);
  return m ? Number(m[1]) : 0;
}

const isAuthError = (e) => {
  const status = getStatus(e);
  const msg = String(e?.message || '');
  return status === 401
    || status === 403
    || (status === 400 && /API_KEY_INVALID|API key not valid|API key expired|PERMISSION_DENIED|API_KEY_SERVICE_BLOCKED/i.test(msg));
};

const isHardQuota = (e) => {
  const status = getStatus(e);
  const msg = String(e?.message || '');
  const dailyOnly = /RequestsPerDay|GenerateRequestsPerDay|PerDay|daily.?limit/i.test(msg) && !/PerMinute/i.test(msg);
  return (status === 429 && /\blimit:\s*0\b/i.test(msg))
    || /\blimit:\s*0\b|billing.?not.?enabled/i.test(msg)
    || dailyOnly;
};

const isRateOrQuotaError = (e) => {
  const status = getStatus(e);
  const msg = String(e?.message || '');
  return status === 429
    || /quota.?exceeded|rate.?limit|resource.?exhausted|too many requests|RESOURCE_EXHAUSTED|RATE_LIMIT_EXCEEDED/i.test(msg);
};

const isSkipModelError = (e) => {
  if (isAuthError(e)) return false;
  const status = getStatus(e);
  return status === 404 || status === 400;
};

const isTransientServer = (e) => {
  if (isAuthError(e) || isRateOrQuotaError(e) || isHardQuota(e)) return false;
  const status = getStatus(e);
  return !status || status >= 500;
};

function parseRetryDelayMs(e) {
  const msg = String(e?.message || '');
  const m = msg.match(/retryDelay["']?\s*[:=]\s*["']?(\d+(?:\.\d+)?)s/i) || msg.match(/retry in\s+(\d+(?:\.\d+)?)s/i);
  if (!m) return 0;
  const ms = Math.round(Number(m[1]) * 1000);
  return Number.isFinite(ms) && ms > 0 ? Math.min(ms, 60_000) : 0;
}

async function retrySameKey(fn, tries = 2) {
  for (let i = 1; ; i++) {
    try { return await fn(); }
    catch (e) {
      if (i >= tries || !isTransientServer(e)) throw e;
      await new Promise((r) => setTimeout(r, 1500 * i));
    }
  }
}

async function getOrderedKeysForModel(totalKeys, model) {
  return withStateLock(() => {
    const now = Date.now();
    const ready = [];
    const cooling = [];
    for (let idx = 0; idx < totalKeys; idx++) {
      if (permanentlyExhaustedKeys.has(idx)) continue;
      if (exhaustedKeyModels.has(`${idx}:${model}`)) continue;
      const until = keyCooldownUntil.get(idx) || 0;
      if (until > now) cooling.push({ idx, until });
      else ready.push(idx);
    }
    cooling.sort((a, b) => a.until - b.until);
    return [...ready, ...cooling.map((c) => c.idx)];
  });
}

async function recordKeyFailure(keyIdx, model, allModels, err) {
  return withStateLock(() => {
    if (isAuthError(err)) {
      permanentlyExhaustedKeys.add(keyIdx);
      return { permanentKey: true };
    }
    if (isHardQuota(err)) {
      exhaustedKeyModels.add(`${keyIdx}:${model}`);
      const allExhausted = allModels.every((m) => exhaustedKeyModels.has(`${keyIdx}:${m}`));
      if (allExhausted) permanentlyExhaustedKeys.add(keyIdx);
      return { permanentKey: allExhausted };
    }
    if (isRateOrQuotaError(err)) {
      const delay = parseRetryDelayMs(err) || DEFAULT_COOLDOWN_MS;
      keyCooldownUntil.set(keyIdx, Date.now() + delay);
      return { permanentKey: false };
    }
    return { permanentKey: false };
  });
}

async function withFallback(models, skipModels, label, fn) {
  const keys = await syncAndGetKeys();
  if (!keys.length) {
    throw new Error('GEMINI_API_KEYS (or GEMINI_API_KEY) is missing. Add it to .env and restart.');
  }

  const allExhaustedAtStart = await withStateLock(() => keys.every((_, idx) => permanentlyExhaustedKeys.has(idx)));
  if (allExhaustedAtStart) {
    throw Object.assign(
      new Error(`All ${keys.length} Gemini API key(s) are invalid or exhausted for this process.`),
      { status: 429, hardQuota: true },
    );
  }

  loadModelCache();
  const errors = [];
  const activeModels = models.filter((m) => !skipModels?.has(m) && !deprecatedModels[label].has(m));
  for (const model of activeModels) {
    if (skipModels?.has(model) || deprecatedModels[label].has(model)) continue;
    const candidateKeys = await getOrderedKeysForModel(keys.length, model);
    if (!candidateKeys.length) continue;

    let modelSkipped = false;
    let modelSucceeded = false;
    const isCachedModel = preferredModel[label] === model;
    for (let pos = 0; pos < candidateKeys.length; pos++) {
      const keyIdx = candidateKeys[pos];
      const stillBlocked = await withStateLock(() => permanentlyExhaustedKeys.has(keyIdx) || exhaustedKeyModels.has(`${keyIdx}:${model}`));
      if (stillBlocked) continue;

      const keyLabel = `Gemini Key #${keyIdx + 1}`;
      try {
        const client = getClientForKey(label, keyIdx, keys[keyIdx]);
        const value = await retrySameKey(() => fn(model, client), 2);
        modelSucceeded = true;
        markModelWorking(label, model);
        return { value, model, keyIndex: keyIdx + 1 };
      } catch (rawErr) {
        const cleanMsg = sanitizeMessage(rawErr?.message || String(rawErr), keys);
        const e = Object.assign(new Error(cleanMsg), {
          status: getStatus(rawErr),
          code: rawErr?.code,
        });

        const status = e.status;
        const rateOrQuota = isRateOrQuotaError(e) || isHardQuota(e);
        const { permanentKey } = await recordKeyFailure(keyIdx, model, activeModels, e);
        const hasNextKey = pos + 1 < candidateKeys.length;
        const nextSuffix = hasNextKey ? `, rotating to Gemini Key #${candidateKeys[pos + 1] + 1}...` : ', trying next fallback...';

        if (isAuthError(e)) {
          console.warn(`[ai:${label}] ${keyLabel} failed auth (${status || 'invalid key'}) on ${model}${nextSuffix}`);
        } else if (isHardQuota(e)) {
          console.warn(`[ai:${label}] ${keyLabel} hit quota limit on ${model}${nextSuffix}`);
        } else if (rateOrQuota) {
          console.warn(`[ai:${label}] ${keyLabel} hit rate limit (${status || '429'}) on ${model}${nextSuffix}`);
        } else if (isSkipModelError(e)) {
          skipModels?.add(model);
          modelSkipped = true;
          if (status === 404) {
            markModelDeprecated(label, model);
            console.warn(`[ai:${label}] ${model} returned HTTP 404 — removed from runtime list and persisted as deprecated.`);
          } else {
            console.warn(`[ai:${label}] ${model} failed (${status || cleanMsg}), trying next fallback...`);
          }
        } else {
          console.warn(`[ai:${label}] ${keyLabel} on ${model} failed (${status ? `HTTP ${status}` : cleanMsg.slice(0, 100)})${nextSuffix}`);
        }

        errors.push({
          model,
          keyIndex: keyIdx + 1,
          error: e,
          hardQuota: isHardQuota(e) || permanentKey,
          rateLimited: rateOrQuota,
        });

        if (modelSkipped) break;
      }
    }

    // If the cached model failed across keys repeatedly, clear it so discovery picks a new model.
    if (!modelSucceeded && !modelSkipped && isCachedModel && preferredModel[label] === model) {
      cachedFailures[label]++;
      if (cachedFailures[label] >= CACHED_MODEL_MAX_FAILURES) {
        console.warn(`[ai:${label}] Cached model ${model} failed ${cachedFailures[label]} times — discovering a new working model...`);
        preferredModel[label] = null;
        cachedFailures[label] = 0;
        saveModelCache();
      }
    }
  }

  if (!errors.length) {
    throw Object.assign(new Error(`No available Gemini ${label} keys/models left.`), { code: 'NO_MODELS', hardQuota: true });
  }
  if (errors.every((x) => x.hardQuota)) {
    throw Object.assign(
      new Error(`All Gemini ${label} keys/models hit Free Tier quota limit: 0 (${errors.map((x) => `Key #${x.keyIndex}:${x.model}`).join(', ')}). Enable billing at https://aistudio.google.com/rate-limit.`),
      { status: 429, hardQuota: true },
    );
  }
  const last = errors[errors.length - 1].error;
  throw Object.assign(
    new Error(`All Gemini ${label} keys/models failed (${[...new Set(errors.map((x) => `Key #${x.keyIndex}`))].join(', ')}). Last error: ${last.message}`),
    { status: last.status || (errors.some((x) => x.rateLimited) ? 429 : 500), hardQuota: errors.some((x) => x.hardQuota) },
  );
}

function parseDetection(text) {
  const clean = String(text || '').trim().replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '');
  const parsed = JSON.parse(clean);
  const box = parsed.box_2d;
  if (box === null || box === undefined) return { box: null, confidence: 0 };
  if (!Array.isArray(box) || box.length !== 4 || !box.every((v) => Number.isFinite(Number(v)))) {
    throw new Error('Detection returned an invalid bounding box.');
  }
  const rawConf = Number(parsed.confidence);
  const confidence = Number.isFinite(rawConf)
    ? Math.max(0, Math.min(100, rawConf <= 1 ? rawConf * 100 : rawConf))
    : 85;
  return { box: box.map(Number), confidence };
}

exports.detect = async (frames, opts = {}) => {
  const prompt = opts.highRes
    ? 'This is a high-resolution 2x2 grid of zoomed corner crops (top-left, top-right, bottom-left, bottom-right) from a video. Find any watermark or logo — including tiny (12-80px), white, gray, low-opacity transparent, glowing, or animated marks. Reply strictly as JSON: {"box_2d":[ymin,xmin,ymax,xmax],"confidence":0-100} scaled 0-1000 across the whole image, or {"box_2d":null,"confidence":0} if there is none.'
    : 'These are frames of one video. Find the static or animated overlaid watermark or logo (including small 12-80px corner marks, white, gray, transparent, or glowing logos) that appears in the same region. Reply strictly as JSON: {"box_2d":[ymin,xmin,ymax,xmax],"confidence":0-100} scaled 0-1000, or {"box_2d":null,"confidence":0} if there is none.';
  const { value, model, keyIndex } = await withFallback(detectModels(), new Set(), 'detect', async (model, client) => {
    const res = await client.models.generateContent({
      model,
      contents: [...frames.map(img), { text: prompt }],
      config: { responseMimeType: 'application/json' },
    });
    return parseDetection(res.text);
  });
  return { box: value.box, confidence: value.confidence, model, keyIndex };
};

exports.inpaint = async (crop, box, size, previous, skipModels) => {
  const n = (v) => Math.round((v / size) * 1000);
  const parts = [img(crop), { text: `Edit the first image. Remove the watermark inside box [ymin,xmin,ymax,xmax] = [${n(box.y)},${n(box.x)},${n(box.y + box.h)},${n(box.x + box.w)}] (0-1000 scale) and reconstruct the background behind it. Keep framing, scale, colors, grain and everything outside the box identical. Return only the image.` }];
  if (previous) parts.push({ text: 'The next image is the cleaned previous frame. Match its reconstructed texture for consistency, following any motion in the first image.' }, img(previous));

  const { value, model, keyIndex } = await withFallback(imageModels(), skipModels, 'image', async (model, client) => {
    const res = await client.models.generateContent({
      model,
      contents: parts,
      config: { responseModalities: ['IMAGE'], imageConfig: { aspectRatio: '1:1' } },
    });
    const out = res.candidates?.[0]?.content?.parts?.find((p) => p.inlineData);
    if (!out) throw new Error('Gemini returned no image (the request may have been blocked).');
    return Buffer.from(out.inlineData.data, 'base64');
  });
  return { buffer: value, model, keyIndex };
};

/**
 * Microscopic restoration-only final touch-up pass after Local LaMa.
 * Receives the LaMa-cleaned patch first, plus original frame and diagnostic maps.
 * Strictly forbids regenerating, redrawing, altering colors/lighting/content, or editing outside the mask.
 */
exports.touchUp = async ({
  basePatch,
  origPatch,
  binaryMask,
  alphaMask,
  diffMap,
  artifactMap,
  residualMap,
  confidenceMap,
  prevPatch,
  nextPatch,
  patchSize,
  skipModels,
}) => {
  const instructions = [
    `RESTORATION-ONLY FINAL TOUCH-UP PASS (${patchSize}x${patchSize} crop).`,
    'Image 1 is the BASE IMAGE to polish (already cleaned by Local LaMa).',
    'Image 2 is the original frame before cleanup (reference only — do NOT restore the watermark).',
    'Image 3 is the binary watermark mask (white = original watermark location).',
    'Image 4 is the REFINEMENT ALPHA MASK (white = ONLY allowed edit pixels, expanded <=2px).',
    'Image 5 is the amplified difference map |original - LaMa|.',
    'Image 6 is the remaining artifact map (white-patch, blur, texture-loss, seam, rim).',
    'Image 7 is the residual watermark map (remaining logo fragments/halo/ghost edges).',
    'Image 8 is the confidence map (brighter = higher certainty an artifact remains).',
  ];
  if (prevPatch) instructions.push('The next reference image is the cleaned previous frame for temporal consistency.');
  if (nextPatch) instructions.push('The following reference image is the cleaned next frame for temporal consistency.');
  instructions.push(
    'TASK: Perform ONLY microscopic restoration strictly inside the white pixels of Image 4 (Refinement Alpha Mask).',
    'Fix ONLY remaining watermark fragments, transparent logo residue, white sparkle remnants, compression artifacts, halos, ghost edges, blur, broken texture, incorrect blending, missing pixels, visible seams, patch borders, or tiny color mismatches.',
    'STRICTLY FORBIDDEN: Do NOT regenerate, redraw, or redesign the image. Do NOT create new content or hallucinate details. Do NOT change colors, brightness, contrast, saturation, lighting, camera angle, perspective, composition, face, body, clothes, background, hair, eyes, or skin. Do NOT globally smooth, sharpen, upscale, crop, or resize. Leave every black pixel outside Image 4 100% identical to Image 1.',
    `Return ONLY the restored ${patchSize}x${patchSize} image matching Image 1 pixel-for-pixel outside the white mask in Image 4.`,
  );

  const parts = [
    img(basePatch),
    img(origPatch),
    img(binaryMask),
    img(alphaMask),
    img(diffMap),
    img(artifactMap),
    img(residualMap),
    img(confidenceMap),
  ];
  if (prevPatch) parts.push(img(prevPatch));
  if (nextPatch) parts.push(img(nextPatch));
  parts.push({ text: instructions.join('\n') });

  const { value, model, keyIndex } = await withFallback(imageModels(), skipModels, 'image', async (model, client) => {
    const res = await client.models.generateContent({
      model,
      contents: parts,
      config: { responseModalities: ['IMAGE'], imageConfig: { aspectRatio: '1:1' } },
    });
    const out = res.candidates?.[0]?.content?.parts?.find((p) => p.inlineData);
    if (!out) throw new Error('Gemini touch-up returned no image (request may have been blocked).');
    return Buffer.from(out.inlineData.data, 'base64');
  });
  return { buffer: value, model, keyIndex };
};

exports.configured = configured;
exports.keyCount = keyCount;
exports.getApiKeys = getApiKeys;
exports.detectModels = detectModels;
exports.imageModels = imageModels;
exports.cachedModels = cachedModels;
exports.deprecatedModelList = deprecatedModelList;
exports.cacheFilePath = cacheFilePath;
exports.isHardQuota = isHardQuota;
exports.resetKeyState = resetKeyState;
exports.resetModelCache = resetModelCache;
