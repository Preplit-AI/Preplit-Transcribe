# Preplit Transcribe

Fast, cheap lecture audio transcription and study summaries built for long university recordings. Upload an hour-long lecture (in Korean, English, or mixed speech) and get back a timestamped transcript, optional full translation, and structured study notes in ~45 seconds for roughly 2 cents.

## Speed & Cost (per 1 hour of audio)

| Setup | Time / 1 hr audio | Cost / 1 hr audio | Notes |
| --- | --- | --- | --- |
| **v1 (initial prototype)** | ~6 min | ~$0.35 | Heavy cloud processing without local silence trimming or snapshot warmup |
| **Ready-made APIs / multimodal models** (e.g. Gemini 3.5 transcribe) | ~10–15s | ~$0.37 | Very fast, but nearly 20x the cost per hour |
| **Preplit Transcribe (now)** | **~45s** *(40–55s w/ summary)* | **$0.01–$0.03** *(usually ~$0.02)* | Local silence trimming + ADPCM streaming + Modal GPU Whisper + DeepSeek |

Depending on how much silence gets trimmed out of a recording, the cost usually lands around **$0.02/hr** (rarely reaches 3¢, and sometimes dips to 1¢).

### Mode breakdown (1 hr lecture)
- **Transcript + study summary (default):** ~40–55s (`~$0.02`)
- **Transcript only (`skip_summary=true`):** ~35–40s (`~$0.01–$0.02`)
- **Transcript + summary + full translation (`translate_transcript=true`):** ~1m 25s–1m 45s (`~$0.02–$0.03`)

## How it works

Instead of sending a raw 1–3 hour audio file straight to a managed LLM or an unoptimized GPU container, the pipeline strips out the wasted time and bytes before anything hits the cloud:

1. **Decode & trim silence locally (`app/audio.py`):**
   `ffmpeg` normalizes any uploaded recording (MP3, WAV, M4A, WebM, OGG, FLAC, AAC, MP4) into 16 kHz mono audio. A vectorized NumPy speech-band VAD (`FastEnergyVAD`, ~0.07s per hour of audio — with Silero ONNX available as an option) strips pauses, hum, and dead air while saving an exact interval map so every transcript timestamp maps straight back to the original lecture timeline.
2. **Stream compressed speech to IMA ADPCM:**
   Speech segments are piped directly into `ffmpeg` to produce a lightweight IMA ADPCM WAV (~28 MB/hr — roughly 4x smaller than PCM WAV) without writing an extra intermediate file to disk.
3. **Warm up Modal while local prep finishes:**
   As soon as `ffmpeg` finishes decoding and tells us the audio duration, the server schedules an early warmup ping to the Modal endpoint so the GPU container boots, loads weights into VRAM, and primes CUDA kernels while local VAD/encoding and R2 upload finish.
4. **Ephemeral Cloudflare R2 handoff (`app/storage.py`):**
   The trimmed file is uploaded to Cloudflare R2 with a short-lived presigned URL, handed off to Modal, and deleted immediately from both local `/tmp` and R2 as soon as Modal responds (with a 1-hour TTL + background sweep as backup).
5. **GPU Whisper transcription (`whisper_app.py` + `app/transcriber.py`):**
   Modal runs `deepdml/faster-whisper-large-v3-turbo-ct2` (`float16`, `BatchedInferencePipeline` with `batch_size=32` across 30s chunks, `beam_size=1`, `enable_memory_snapshot=True`) on its GPU pool (`L4`, `A10`, `L40S`, `A100`, `T4`), seeded with optional course keywords to catch technical terms.
6. **Structured summary & optional translation (`app/summarizer.py`):**
   OpenRouter (`deepseek/deepseek-v4.1-flash-1017`, with Zero Data Retention enforced) turns the transcript into JSON study notes (title, TL;DR, key points, bilingual terminology, study questions, and action items) across 11 output languages, and optionally translates the full transcript in parallel.

### Why it got ~8x faster and ~17x cheaper than v1
- Cutting lecture pauses locally avoids burning GPU time on silence.
- Direct pipe encoding to IMA ADPCM makes R2 upload and Modal download near-instant (~1.5s total).
- Modal memory snapshots, startup CUDA priming, and early warmup pings eliminate cold-start waiting on the critical path.
- Batched `faster-whisper-large-v3-turbo` (`batch_size=32`, `beam_size=1`) plus OpenRouter DeepSeek Flash keeps inference fast at ~2¢/hr.

## How Preplit Runs This

In production, this microservice runs as a Docker container behind Coolify (`ENABLE_TEST_UI=false`), exposing only `/health`, `/api/languages`, and internal API-key endpoints to Preplit's main backend. The GPU worker (`whisper_app.py`) is deployed independently on Modal (`modal deploy whisper_app.py`), with Cloudflare R2 used strictly for ephemeral audio transfer and OpenRouter handling structured summaries and optional full-transcript translation.

### Local development & tests
Requires Python 3.11+ and `ffmpeg` on `PATH`. Configuration variables are documented in [.env.example](.env.example).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
.venv/bin/pytest -v
```

To run the server locally with the built-in Test Console (`ENABLE_TEST_UI=true`, requires `.env` credentials):

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Or build the production container image directly:

```bash
docker build -t preplit-transcribe .
```

## API & Backend Integration

Full endpoint specs, request/response schemas, edge cases, and a Node.js/TypeScript polling client are in:
- [endpointDocs/transcribe_endpoints.pdf](endpointDocs/transcribe_endpoints.pdf)
- [endpointDocs/transcribe_endpoints.txt](endpointDocs/transcribe_endpoints.txt)

Production traffic uses the async flow: submit jobs with `POST /api/transcribe/jobs` (`202 Accepted`) via `X-API-Key: <INTERNAL_API_KEY>` (or `Authorization: Bearer`) and poll `GET /api/transcribe/jobs/{job_id}?consume=true` every 1.5–2 seconds.

## Security & Privacy Highlights
- **Zero retention:** Audio files are deleted from local `/tmp` and Cloudflare R2 immediately after Modal completes; OpenRouter requests set `provider.zdr = true` and `provider.data_collection = "deny"`.
- **Fail-closed auth & owner isolation:** API-key jobs are isolated from Test UI sessions, secrets compare in constant time, and Test UI sessions use HMAC-signed `HttpOnly` `SameSite=Strict` cookies, strict `Origin` + `X-Requested-With` CSRF checks, and per-IP login rate limiting.
- **No duplicate GPU spend:** Automatic retries default to `0` across Modal, R2, and OpenRouter, and non-retryable HTTP errors fail immediately.
- **Prompt boundary escaping:** Untrusted transcript and keyword tags are XML-escaped and length-bounded before reaching OpenRouter.

## Development Note

Built with AI-assisted development using Gemini 4 Hydrogen, Carbon, and Neon (Hydrogen and Carbon for implementation and optimization; Neon for comment cleanup and documentation formatting), with architecture, real-lecture benchmarking, and production tuning driven by the Preplit team.

## License

Copyright (c) 2026 Preplit AI. All rights reserved.

This repository is published for technical evaluation, startup competitions, and architecture transparency. It is not licensed for redistribution or commercial reuse without written permission.
