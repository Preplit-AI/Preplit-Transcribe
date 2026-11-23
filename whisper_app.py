import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import wave
import modal

MODEL_ID = "deepdml/faster-whisper-large-v3-turbo-ct2"
MODEL_DIR = "/models/faster-whisper-large-v3-turbo"
SAMPLING_RATE = 16000
CHUNK_SECONDS = 30
CHUNK_SAMPLES = CHUNK_SECONDS * SAMPLING_RATE


def download_model():
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=MODEL_ID,
        local_dir=MODEL_DIR,
    )


image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install("ffmpeg")
    .pip_install(
        "faster-whisper==1.2.1",
        "huggingface-hub>=0.25.0",
        "fastapi[standard]",
    )
    .run_function(download_model)
)

app = modal.App("lecture-transcriber")


@app.cls(
    image=image,
    gpu=["L4", "A10", "L40S", "A100", "T4"],
    cpu=4.0,
    memory=8192,
    timeout=600,
    scaledown_window=20,
    enable_memory_snapshot=True,
)
@modal.concurrent(max_inputs=2)
class WhisperTranscriber:
    @modal.enter(snap=True)
    def preload_libraries(self):
        import faster_whisper  # noqa: F401
        import numpy  # noqa: F401

    @modal.enter(snap=False)
    def load_model(self):
        import numpy as np
        from faster_whisper import BatchedInferencePipeline, WhisperModel

        self.gpu_lock = threading.Lock()

        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                text=True,
                timeout=5,
            ).strip()
            self.gpu_name = out.splitlines()[0] if out else "unknown"
        except Exception:
            self.gpu_name = "unknown"

        base_model = WhisperModel(
            MODEL_DIR,
            device="cuda",
            compute_type="float16",
            cpu_threads=4,
            num_workers=2,
        )
        self.batched_model = BatchedInferencePipeline(model=base_model)

        # warm up cuBLAS/CTranslate2 kernels at startup so the first real batch flies
        dummy = np.zeros(SAMPLING_RATE // 2, dtype=np.float32)
        list(base_model.transcribe(dummy, beam_size=1, language="ko", vad_filter=False)[0])

    @modal.fastapi_endpoint(method="POST", requires_proxy_auth=True)
    def transcribe(self, payload: dict):
        # warmup ping: boots GPU, loads VRAM, and primes CUDA then returns right away
        if payload.get("warmup"):
            return {"ok": True, "warmed": True, "gpu": self.gpu_name}

        import numpy as np
        from faster_whisper import decode_audio

        audio_url = str(payload.get("audio_url") or "")
        parsed = urllib.parse.urlsplit(audio_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("audio_url must be a valid http(s) URL")

        raw_lang = payload.get("language") or payload.get("language_mode")
        language = (
            None
            if not raw_lang or str(raw_lang).strip().lower() == "auto"
            else str(raw_lang).strip()
        )
        initial_prompt = payload.get("initial_prompt") or payload.get("course_keywords") or None
        beam_size = int(payload.get("beam_size", 1))
        batch_size = int(payload.get("batch_size", 32))

        raw_suffix = os.path.splitext(parsed.path)[1].lower()
        suffix = raw_suffix if re.fullmatch(r"\.[a-z0-9]{1,8}", raw_suffix) else ".audio"
        fd, tmp_path = tempfile.mkstemp(suffix=suffix)
        os.close(fd)

        try:
            t_dl = time.perf_counter()
            req = urllib.request.Request(
                audio_url,
                headers={"User-Agent": "Modal-Whisper-Worker/1.0"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_path, "wb") as out_file:
                shutil.copyfileobj(resp, out_file)
            download_seconds = round(time.perf_counter() - t_dl, 2)

            t0 = time.perf_counter()

            # fast path for 16kHz 16-bit mono PCM .wav (~25ms vs ~600ms with PyAV)
            audio = None
            if suffix == ".wav":
                try:
                    with wave.open(tmp_path, "rb") as wf:
                        if (
                            wf.getnchannels() == 1
                            and wf.getsampwidth() == 2
                            and wf.getframerate() == SAMPLING_RATE
                            and wf.getcomptype() == "NONE"
                        ):
                            raw = wf.readframes(wf.getnframes())
                            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                except Exception:
                    audio = None

            if audio is None:
                audio = decode_audio(tmp_path, sampling_rate=SAMPLING_RATE)

            total_samples = int(audio.shape[0])

            if total_samples < 2:
                return {
                    "gpu": self.gpu_name,
                    "download_seconds": download_seconds,
                    "inference_seconds": 0.0,
                    "language": language or "ko",
                    "language_probability": 0.0,
                    "duration": 0.0,
                    "segments": [],
                }

            clip_timestamps = []
            for start_sample in range(0, total_samples, CHUNK_SAMPLES):
                end_sample = min(start_sample + CHUNK_SAMPLES, total_samples)
                if end_sample - start_sample < 2:
                    break
                clip_timestamps.append(
                    {
                        "start": start_sample / SAMPLING_RATE,
                        "end": end_sample / SAMPLING_RATE,
                    }
                )

            with self.gpu_lock:
                segments_iter, info = self.batched_model.transcribe(
                    audio,
                    batch_size=batch_size,
                    beam_size=beam_size,
                    language=language,
                    initial_prompt=initial_prompt,
                    vad_filter=False,
                    clip_timestamps=clip_timestamps,
                    without_timestamps=False,
                    no_repeat_ngram_size=3,
                    repetition_penalty=1.1,
                )

                segments = [
                    {
                        "start": round(seg.start, 3),
                        "end": round(seg.end, 3),
                        "text": seg.text.strip(),
                    }
                    for seg in segments_iter
                    if seg.text.strip()
                ]

            inference_seconds = round(time.perf_counter() - t0, 2)

            return {
                "gpu": self.gpu_name,
                "download_seconds": download_seconds,
                "inference_seconds": inference_seconds,
                "language": info.language,
                "language_probability": round(info.language_probability, 4),
                "duration": round(total_samples / SAMPLING_RATE, 3),
                "segments": segments,
            }
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
