# Preplit Transcribe

Fast, cheap lecture audio transcription and study summaries built for long university recordings. Upload an hour-long lecture (in Korean, English, or mixed speech) and get back a timestamped transcript, optional full translation, and structured study notes in ~23 seconds for around 1 cent.

## Speed & Cost (per 1 hour of audio)

| Setup | Time / 1 hr audio | Cost / 1 hr audio | Notes |
| --- | --- | --- | --- |
| **Ready-made APIs / multimodal models** (e.g. Gemini 3.5 transcribe) | ~10–15s | ~$0.37 | Very fast, but roughly 35x the cost per hour |
| **v1 (initial prototype)** | ~6 min | ~$0.35 | Heavy cloud processing without local silence trimming or snapshot warmup |
| **v2 (Whisper + warmup)** | ~45s | ~$0.02 | Local silence trimming + ADPCM + Modal `faster-whisper-large-v3-turbo` |
| **v3 (Qwen3-ASR + optimizations)** | **~23s** *(22–28s w/ summary)* | **~$0.01** *($0.008–$0.013)* | Local silence trimming + pre-decode warmup + Qwen3-ASR 1.7B + DeepSeek |

Depending on how much silence gets trimmed out and which GPU picks up the job, a 1-hour lecture usually lands at **~23 seconds** and around **1 cent per hour** (including Modal GPU, CPU, RAM, and OpenRouter).

### Mode breakdown (1 hr lecture)
- **Transcript + study summary (default):** ~22–28s (`~$0.01`)
- **Transcript only (`skip_summary=true`):** ~20–24s (`~$0.004–$0.008`)
- **Transcript + summary + full translation (`translate_transcript=true`):** ~1m 05s–1m 25s (`~$0.015–$0.02`)

## How it works

Instead of sending a raw 1–3 hour audio file straight to a managed LLM or an unoptimized GPU container, the pipeline strips out the wasted time and bytes before anything hits the cloud:

1. **Decode & trim silence locally (`app/audio.py`):**
   `ffmpeg` decodes any uploaded recording (MP3, WAV, M4A, WebM, OGG, FLAC, AAC, MP4) to 16 kHz mono audio with a lightweight high-pass filter (`highpass=f=80`), keeping decode fast and avoiding boosting quiet pauses before speech detection. A vectorized NumPy VAD (`FastEnergyVAD` — with Silero ONNX available as an option) strips pauses, hum, and dead air while saving an exact interval map so every transcript timestamp maps straight back to the original lecture timeline.
2. **Level loudness & stream to IMA ADPCM:**
   Kept speech segments are piped through `ffmpeg` with dynamic loudness leveling (`dynaudnorm`) straight into a lightweight IMA ADPCM WAV (~28 MB/hr — roughly 4x smaller than PCM WAV) without writing an extra intermediate file to disk.
3. **Pre-decode Modal warmup (`app/audio.py` + `app/main.py`):**
   A quick `ffprobe` check reads the file duration before `ffmpeg` starts decoding, estimates how long local prep will take, and schedules the Modal warmup ping just in time so the GPU container wakes from its memory snapshot right before the R2 upload finishes—hiding cold-start latency without paying idle GPU time.
4. **Ephemeral Cloudflare R2 handoff (`app/storage.py`):**
   The trimmed file is uploaded to Cloudflare R2 with a short-lived presigned URL, handed off to Modal, deleted immediately from local `/tmp`, and deleted from R2 concurrently while OpenRouter generates the study summary (with a 1-hour TTL + background sweep as backup).
5. **GPU Qwen3-ASR transcription (`qwen_asr_app.py` + `app/transcriber.py`):**
   Modal runs `Qwen/Qwen3-ASR-1.7B` on vLLM with continuous batching across 30s chunks (up to 160 concurrent sequences), compiled CUDA graphs, and Modal GPU Memory Snapshots for near-instant container wakeups across its fallback pool (`A10`, `L4`, `L40S`, `A100`), returning sentence-level timestamps mapped back to the original audio and supporting optional course keywords for domain terminology.
6. **Structured summary & optional translation (`app/summarizer.py`):**
   OpenRouter (`deepseek/deepseek-v4.1-flash-1017`, with Zero Data Retention enforced) turns the transcript into JSON study notes (title, TL;DR, key points, bilingual terminology, study questions, and action items) across 11 output languages, and optionally translates the full transcript in parallel.

### Why it got ~15x faster and ~35x cheaper than v1
- Cutting lecture pauses locally avoids burning GPU time on silence, while deferring loudness leveling keeps decode lightweight.
- Direct pipe encoding to IMA ADPCM makes R2 upload (~1.5–2s) and Modal download (~1s) near-instant.
- Modal GPU Memory Snapshots and `ffprobe`-timed pre-decode warmup eliminate cold-start waiting on the critical path.
- Continuous-batched `Qwen/Qwen3-ASR-1.7B` on vLLM plus OpenRouter DeepSeek Flash keeps end-to-end 1-hour runs around **~23s** at **~1¢/hr**.

## How Preplit Runs This

In production, this microservice runs as a Docker container behind Coolify (`ENABLE_TEST_UI=false`), exposing only `/health`, `/api/languages`, and internal API-key endpoints to Preplit's main backend. The GPU worker (`qwen_asr_app.py`) is deployed independently on Modal (`modal deploy qwen_asr_app.py`), with Cloudflare R2 used strictly for ephemeral audio transfer and OpenRouter handling structured summaries and optional full-transcript translation. (`whisper_app.py` remains in the repository as the legacy Whisper worker.)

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
- **Zero retention:** Audio files are deleted from local `/tmp` immediately after Modal finishes and deleted from Cloudflare R2 concurrently before the response returns; OpenRouter requests set `provider.zdr = true` and `provider.data_collection = "deny"`.
- **URL & duration hardening:** The GPU worker validates audio download URLs with HTTPS/DNS SSRF checks, disables cross-host redirects, and caps decoded audio duration (`14400s` / 4h worker hard cap, `10800s` / 3h default API upload limit).
- **Fail-closed auth & owner isolation:** API-key jobs are isolated from Test UI sessions, secrets compare in constant time, and Test UI sessions use HMAC-signed `HttpOnly` `SameSite=Strict` cookies, strict `Origin` + `X-Requested-With` CSRF checks, and per-IP login rate limiting.
- **No duplicate GPU spend:** Automatic retries default to `0` across Modal, R2, and OpenRouter, and non-retryable HTTP errors fail immediately.
- **Prompt boundary escaping:** Untrusted transcript and keyword tags are XML-escaped and length-bounded before reaching OpenRouter.

## Development Note

Built with AI-assisted development using Gemini 4 Hydrogen, Carbon, and Neon (Hydrogen and Carbon for implementation and optimization; Neon for comment cleanup and documentation formatting), with architecture, real-lecture benchmarking, and production tuning driven by the Preplit team.

## License

Copyright (c) 2026 Preplit AI. All rights reserved.

This repository is published for technical evaluation, startup competitions, and architecture transparency. It is not licensed for redistribution or commercial reuse without written permission.
