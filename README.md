# Cleanplate

Requires Node 20+. FFmpeg is installed by npm.

    npm install
    cp .env.example .env    # add GEMINI_API_KEY
    npm start               # http://localhost:3000

## How it works
Every frame's watermark region is extracted. Gemini inpaints it, and only the masked, feathered area is overlaid on the source video. While the surroundings are unchanged, the last patch is reused.

## Limits
- Video is re-encoded to H.264, so bitrate is approximated. Variable frame rate becomes the average rate. PCM and other audio is converted to AAC.
- Moving backgrounds can still flicker and need one paid AI call per changed frame. Test with a short clip first.
- HDR is not reliably preserved. Moving watermarks are not tracked.
- No login or rate limiting. Keep HOST on 127.0.0.1 unless you add them.
