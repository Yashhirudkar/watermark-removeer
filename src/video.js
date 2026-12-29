const { spawn } = require('child_process');
const ffmpeg = process.env.FFMPEG_PATH || require('ffmpeg-static');
const ffprobe = process.env.FFPROBE_PATH || require('ffprobe-static').path;

function run(bin, args, onData) {
  return new Promise((resolve, reject) => {
    const p = spawn(bin, args);
    let out = '', err = '';
    p.stdout.on('data', (d) => { out += d; onData?.(String(d)); });
    p.stderr.on('data', (d) => { err = (err + d).slice(-2000); });
    p.on('error', reject);
    p.on('close', (c) => (c === 0 ? resolve(out) : reject(new Error(`Video processing failed: ${err.trim().split('\n').pop()}`))));
  });
}
const ff = (args, onData) => run(ffmpeg, ['-hide_banner', '-y', ...args], onData);

async function probe(file) {
  const data = JSON.parse(await run(ffprobe, ['-v', 'error', '-show_streams', '-show_format', '-of', 'json', file]));
  const v = data.streams.find((s) => s.codec_type === 'video');
  if (!v) throw new Error('No video stream found.');
  const a = data.streams.find((s) => s.codec_type === 'audio');
  const fps = v.avg_frame_rate !== '0/0' ? v.avg_frame_rate : v.r_frame_rate;
  return {
    v, fps, audio: a?.codec_name,
    duration: Number(data.format.duration),
    bitrate: Number(v.bit_rate || data.format.bit_rate),
    matrix: v.color_space === 'bt709' || (!v.color_space && v.height >= 720) ? 'bt709' : v.color_space?.startsWith('bt2020') ? 'bt2020' : 'bt601',
  };
}

function encodeArgs(m) {
  const { v } = m;
  const pix = ['yuv420p', 'yuv422p', 'yuv444p', 'yuv420p10le'].includes(v.pix_fmt) ? v.pix_fmt : 'yuv420p';
  const color = [['color_primaries', v.color_primaries], ['color_trc', v.color_transfer], ['colorspace', v.color_space], ['color_range', v.color_range]]
    .flatMap(([k, val]) => (val && val !== 'unknown' ? [`-${k}`, val] : []));
  const rate = m.bitrate ? ['-b:v', `${m.bitrate}`, '-maxrate', `${Math.round(m.bitrate * 1.5)}`, '-bufsize', `${m.bitrate * 2}`] : ['-crf', '17'];
  const audio = ['aac', 'mp3', 'ac3', 'eac3', 'alac'].includes(m.audio) ? ['copy'] : ['aac', '-b:a', '256k'];
  return {
    pix,
    args: ['-map', '[o]', '-map', '0:a?', '-c:v', 'libx264', '-preset', 'slow', '-pix_fmt', pix, ...rate, ...color,
      '-c:a', ...audio, '-map_metadata', '0', '-movflags', '+faststart', '-progress', 'pipe:1'],
  };
}

const track = (m, onProgress) => (text) => {
  const t = text.match(/out_time_us=(\d+)/);
  if (t && m.duration > 0) onProgress(Math.min(1, t[1] / 1e6 / m.duration));
};

const base = (m) => `setpts=PTS-STARTPTS,fps=${m.fps}`;
const snapshot = (input, t, out) => ff(['-ss', String(t), '-i', input, '-frames:v', '1', out]);
const extract = (input, m, r, dir) => ff(['-i', input, '-an', '-vf',
  `${base(m)},crop=${r.size}:${r.size}:${r.x}:${r.y},scale=in_color_matrix=${m.matrix},format=rgb24`, `${dir}/%06d.png`]);
const extractRect = (input, m, r, dir) => ff(['-i', input, '-an', '-vf',
  `${base(m)},crop=${r.w}:${r.h}:${r.x}:${r.y},scale=in_color_matrix=${m.matrix},format=rgb24`, `${dir}/%06d.png`]);

function merge(input, m, r, dir, out, onProgress) {
  const { v } = m;
  const { pix, args } = encodeArgs(m);
  const range = v.color_range === 'pc' ? 'pc' : 'tv';
  const alpha = pix.startsWith('yuv420') ? 'yuva420p' : 'yuva444p';
  return ff(['-i', input, '-framerate', m.fps, '-i', `${dir}/%06d.png`, '-filter_complex',
    `[0:v]${base(m)}[b];[1:v]scale=out_color_matrix=${m.matrix}:out_range=${range},format=${alpha}[p];[b][p]overlay=${r.x}:${r.y}:format=auto[o]`,
    ...args, out], track(m, onProgress));
}

function delogo(input, m, box, out, onProgress) {
  const { args } = encodeArgs(m);
  const W = m.width, H = m.height;
  const dx = Math.max(1, Math.min(W - 4, Math.floor(box.x)));
  const dy = Math.max(1, Math.min(H - 4, Math.floor(box.y)));
  const dw = Math.max(2, Math.min(W - dx - 1, Math.ceil(box.w)));
  const dh = Math.max(2, Math.min(H - dy - 1, Math.ceil(box.h)));
  return ff(['-i', input, '-filter_complex',
    `[0:v]${base(m)},delogo=x=${dx}:y=${dy}:w=${dw}:h=${dh}[o]`,
    ...args, out], track(m, onProgress));
}

module.exports = { probe, snapshot, extract, extractRect, merge, delogo };
