from collections import Counter
import ipaddress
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

ASR_MODEL_ID = "Qwen/Qwen3-ASR-1.7B"
ASR_MODEL_DIR = "/models/qwen3-asr-1.7b"
ALIGNER_MODEL_ID = "Qwen/Qwen3-ForcedAligner-0.6B"
ALIGNER_MODEL_DIR = "/models/qwen3-forced-aligner-0.6b"

SAMPLING_RATE = 16000
CHUNK_SECONDS = 30
CHUNK_SAMPLES = CHUNK_SECONDS * SAMPLING_RATE
DEFAULT_BATCH_SIZE = 16
_MAX_DOWNLOAD_BYTES = 256 * 1024 * 1024
_BLOCKED_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0", "169.254.169.254"}

_ISO_TO_QWEN_LANG = {
    "ar": "Arabic",
    "cs": "Czech",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fa": "Persian",
    "fi": "Finnish",
    "fil": "Filipino",
    "fr": "French",
    "hi": "Hindi",
    "hu": "Hungarian",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "mk": "Macedonian",
    "ms": "Malay",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "sv": "Swedish",
    "th": "Thai",
    "tr": "Turkish",
    "vi": "Vietnamese",
    "yue": "Cantonese",
    "zh": "Chinese",
    "zh-cn": "Chinese",
    "zh-tw": "Chinese",
}

_QWEN_LANG_TO_ISO = {
    "arabic": "ar",
    "cantonese": "yue",
    "chinese": "zh",
    "czech": "cs",
    "danish": "da",
    "dutch": "nl",
    "english": "en",
    "filipino": "fil",
    "finnish": "fi",
    "french": "fr",
    "german": "de",
    "greek": "el",
    "hindi": "hi",
    "hungarian": "hu",
    "indonesian": "id",
    "italian": "it",
    "japanese": "ja",
    "korean": "ko",
    "macedonian": "mk",
    "malay": "ms",
    "mandarin": "zh",
    "persian": "fa",
    "polish": "pl",
    "portuguese": "pt",
    "romanian": "ro",
    "russian": "ru",
    "spanish": "es",
    "swedish": "sv",
    "thai": "th",
    "turkish": "tr",
    "vietnamese": "vi",
}

_ALIGNER_SUPPORTED_LANGS = {
    "cantonese",
    "chinese",
    "english",
    "french",
    "german",
    "italian",
    "japanese",
    "korean",
    "mandarin",
    "portuguese",
    "russian",
    "spanish",
}

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.?!…])\s+|(?<=[。？！])")
_QWEN_CANONICAL_LANGS = {name.lower(): name for name in _ISO_TO_QWEN_LANG.values()}
_QWEN_CANONICAL_LANGS["mandarin"] = "Chinese"


def download_models():
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=ASR_MODEL_ID, local_dir=ASR_MODEL_DIR)
    snapshot_download(repo_id=ALIGNER_MODEL_ID, local_dir=ALIGNER_MODEL_DIR)


image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install("ffmpeg", "libsndfile1")
    .pip_install(
        "qwen-asr[vllm]",
        "huggingface-hub>=0.25.0",
        "fastapi[standard]",
        "soundfile",
    )
    .env(
        {
            # single-process vLLM so Modal GPU snapshots checkpoint cleanly
            "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
            "HF_HUB_DISABLE_TELEMETRY": "1",
        }
    )
    .run_function(download_models)
)

app = modal.App("lecture-transcriber-qwen")


def _normalize_language(raw_lang: object) -> str | None:
    if not raw_lang:
        return None
    cleaned = str(raw_lang).strip().lower()
    if not cleaned or cleaned == "auto":
        return None
    if cleaned in _ISO_TO_QWEN_LANG:
        return _ISO_TO_QWEN_LANG[cleaned]
    return _QWEN_CANONICAL_LANGS.get(cleaned)


def _validate_remote_url(url: str) -> urllib.parse.SplitResult:
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").strip().lower()
    if parsed.scheme not in ("http", "https") or not parsed.netloc or not host:
        raise ValueError("audio_url must be a valid http(s) URL")
    if host in _BLOCKED_HOSTS or host.endswith(".local") or host.endswith(".internal"):
        raise ValueError("audio_url points to a disallowed local host")
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise ValueError("audio_url points to a disallowed IP address")
    except ValueError as exc:
        if "disallowed IP" in str(exc):
            raise
    return parsed


def _to_iso_lang(qwen_lang: object) -> str | None:
    if not qwen_lang:
        return None
    cleaned = str(qwen_lang).strip()
    if not cleaned:
        return None
    return _QWEN_LANG_TO_ISO.get(cleaned.lower(), cleaned[:16])


def _extract_align_items(raw_ts: object) -> list:
    if raw_ts is None:
        return []
    if hasattr(raw_ts, "items"):
        raw_ts = raw_ts.items
    if not isinstance(raw_ts, (list, tuple)):
        return []
    out = []
    for elem in raw_ts:
        if hasattr(elem, "start_time") and hasattr(elem, "end_time"):
            out.append(elem)
        elif hasattr(elem, "items"):
            out.extend(elem.items)
        elif isinstance(elem, (list, tuple)):
            out.extend(elem)
    return out


def _snap_whitespace_cut(text: str, left_bound: int, gap_start: int, gap_end: int, right_bound: int) -> int:
    # keep ForcedAligner morphemes/words whole instead of splitting mid-word
    between = text.find(" ", gap_start, min(len(text), gap_end + 1))
    if between != -1:
        return between
    backward = text.rfind(" ", left_bound, gap_start + 1)
    if backward != -1 and backward > left_bound:
        return backward
    forward = text.find(" ", gap_end, right_bound)
    if forward != -1:
        return forward
    return gap_end


def _split_sentence_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _SENTENCE_SPLIT_RE.finditer(text):
        end = match.start()
        if end > start:
            spans.append((start, end))
        start = match.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def _project_aligned_segments(
    chunk_text: str,
    items: list,
    chunk_offset: float,
    chunk_end: float,
) -> list[dict]:
    clean_text = chunk_text.strip()
    if not clean_text:
        return []
    if not items:
        return [{"start": round(chunk_offset, 3), "end": round(chunk_end, 3), "text": clean_text}]

    lower_text = clean_text.lower()
    anchors: list[tuple[int, int, float, float]] = []
    cursor = 0
    for item in items:
        tok = str(getattr(item, "text", "") or "").strip()
        if not tok:
            continue
        t_start = max(chunk_offset, min(chunk_end, chunk_offset + float(item.start_time)))
        t_end = max(t_start, min(chunk_end, chunk_offset + float(item.end_time)))
        pos = lower_text.find(tok.lower(), cursor, min(len(clean_text), cursor + 80))
        if pos != -1:
            anchors.append((pos, pos + len(tok), t_start, t_end))
            cursor = pos + len(tok)

    if not anchors:
        return [{"start": round(chunk_offset, 3), "end": round(chunk_end, 3), "text": clean_text}]

    # split at sentence boundaries first, then break long spans or >=0.75s pauses at word boundaries
    sub_slices: list[tuple[int, int]] = []
    for s_start, s_end in _split_sentence_spans(clean_text):
        span_anchors = [a for a in anchors if a[1] > s_start and a[0] < s_end]
        if len(span_anchors) < 2:
            sub_slices.append((s_start, s_end))
            continue

        cur_slice_start = s_start
        cur_t_start = span_anchors[0][2]
        prev_anchor = span_anchors[0]
        for nxt in span_anchors[1:]:
            gap = nxt[2] - prev_anchor[3]
            elapsed = nxt[3] - cur_t_start
            if gap >= 0.75 or elapsed >= 12.0:
                cut = _snap_whitespace_cut(clean_text, cur_slice_start, prev_anchor[1], nxt[0], s_end)
                if cur_slice_start < cut < s_end:
                    sub_slices.append((cur_slice_start, cut))
                    while cut < s_end and clean_text[cut].isspace():
                        cut += 1
                    cur_slice_start = cut
                    cur_t_start = nxt[2]
            prev_anchor = nxt
        if cur_slice_start < s_end:
            sub_slices.append((cur_slice_start, s_end))

    segments: list[dict] = []
    prev_seg_end = chunk_offset
    for sl_start, sl_end in sub_slices:
        piece = clean_text[sl_start:sl_end].strip()
        if not piece:
            continue
        overlapping = [a for a in anchors if a[1] > sl_start and a[0] < sl_end]
        if overlapping:
            seg_start = max(prev_seg_end, overlapping[0][2])
            seg_end = max(seg_start, min(chunk_end, overlapping[-1][3]))
        else:
            later = next((a[2] for a in anchors if a[0] >= sl_end), chunk_end)
            seg_start = prev_seg_end
            seg_end = max(seg_start, min(chunk_end, later))
        prev_seg_end = seg_end
        segments.append(
            {
                "start": round(seg_start, 3),
                "end": round(seg_end, 3),
                "text": piece,
            }
        )

    if not segments:
        return [{"start": round(chunk_offset, 3), "end": round(chunk_end, 3), "text": clean_text}]
    return segments


@app.cls(
    image=image,
    gpu=["A10", "L4", "L40S", "A100"],
    cpu=(2.0, 4.0),
    memory=(8192, 16384),
    timeout=600,
    scaledown_window=10,
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
)
@modal.concurrent(max_inputs=2)
class QwenASRTranscriber:
    @modal.enter(snap=True)
    def load_model(self):
        import numpy as np
        import torch
        from qwen_asr import Qwen3ASRModel

        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        self.gpu_lock = threading.Lock()
        self.gpu_name = "unknown"

        # keep GPU memory utilization around 0.65 so ForcedAligner-0.6B fits cleanly alongside vLLM KV cache
        self.model = Qwen3ASRModel.LLM(
            model=ASR_MODEL_DIR,
            gpu_memory_utilization=0.65,
            max_inference_batch_size=DEFAULT_BATCH_SIZE,
            max_new_tokens=2048,
            forced_aligner=ALIGNER_MODEL_DIR,
            forced_aligner_kwargs={
                "dtype": torch.bfloat16,
                "device_map": "cuda:0",
            },
        )

        # bake CUDA graphs & aligner kernels into the GPU snapshot
        dummy = np.zeros(SAMPLING_RATE // 2, dtype=np.float32)
        try:
            self.model.transcribe(
                audio=(dummy, SAMPLING_RATE),
                language="Korean",
                return_time_stamps=True,
            )
        except Exception:
            self.model.transcribe(
                audio=(dummy, SAMPLING_RATE),
                language="Korean",
                return_time_stamps=False,
            )

    @modal.enter(snap=False)
    def detect_gpu(self):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                text=True,
                timeout=5,
            ).strip()
            self.gpu_name = out.splitlines()[0] if out else "unknown"
        except Exception:
            self.gpu_name = "unknown"

    def _decode_to_float32_16k(self, tmp_path: str, suffix: str):
        import numpy as np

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
                        return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            except Exception:
                pass

        raw_pcm = subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-threads",
                "2",
                "-i",
                tmp_path,
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(SAMPLING_RATE),
                "-f",
                "f32le",
                "pipe:1",
            ],
            timeout=120,
        )
        usable = len(raw_pcm) - (len(raw_pcm) % 4)
        return np.frombuffer(raw_pcm[:usable], dtype="<f4").copy()

    @modal.fastapi_endpoint(method="POST", requires_proxy_auth=True)
    def transcribe(self, payload: dict):
        if payload.get("warmup"):
            return {"ok": True, "warmed": True, "gpu": self.gpu_name}

        audio_url = str(payload.get("audio_url") or "")
        parsed = _validate_remote_url(audio_url)

        language = _normalize_language(payload.get("language") or payload.get("language_mode"))
        context = str(
            payload.get("context")
            or payload.get("initial_prompt")
            or payload.get("course_keywords")
            or ""
        ).strip()
        raw_bs = payload.get("batch_size")
        batch_size = max(1, min(DEFAULT_BATCH_SIZE, int(raw_bs if raw_bs is not None else DEFAULT_BATCH_SIZE)))

        raw_suffix = os.path.splitext(parsed.path)[1].lower()
        suffix = raw_suffix if re.fullmatch(r"\.[a-z0-9]{1,8}", raw_suffix) else ".audio"
        fd, tmp_path = tempfile.mkstemp(suffix=suffix)
        os.close(fd)

        try:
            t_dl = time.perf_counter()
            req = urllib.request.Request(
                audio_url,
                headers={"User-Agent": "Modal-QwenASR-Worker/1.0"},
            )
            total_downloaded = 0
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_path, "wb") as out_file:
                _validate_remote_url(resp.geturl())
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    total_downloaded += len(chunk)
                    if total_downloaded > _MAX_DOWNLOAD_BYTES:
                        raise ValueError("Downloaded audio exceeds maximum size limit.")
                    out_file.write(chunk)
            download_seconds = round(time.perf_counter() - t_dl, 2)

            t0 = time.perf_counter()
            audio = self._decode_to_float32_16k(tmp_path, suffix)
            total_samples = int(audio.shape[0])

            if total_samples < 2:
                return {
                    "gpu": self.gpu_name,
                    "download_seconds": download_seconds,
                    "inference_seconds": 0.0,
                    "language": _to_iso_lang(language) or "ko",
                    "language_probability": None,
                    "duration": 0.0,
                    "segments": [],
                }

            chunks = []
            for start_sample in range(0, total_samples, CHUNK_SAMPLES):
                end_sample = min(start_sample + CHUNK_SAMPLES, total_samples)
                if end_sample - start_sample < 2:
                    break
                chunks.append(
                    (
                        start_sample / SAMPLING_RATE,
                        end_sample / SAMPLING_RATE,
                        (audio[start_sample:end_sample], SAMPLING_RATE),
                    )
                )

            want_align = (language is None) or (language.lower() in _ALIGNER_SUPPORTED_LANGS)
            segments: list[dict] = []
            lang_votes: Counter[str] = Counter()

            with self.gpu_lock:
                for idx in range(0, len(chunks), batch_size):
                    sub = chunks[idx : idx + batch_size]
                    batch_audio = [item[2] for item in sub]
                    batch_lang = [language] * len(sub) if language is not None else None
                    batch_ctx = [context] * len(sub) if context else ""

                    try:
                        results = self.model.transcribe(
                            audio=batch_audio,
                            context=batch_ctx,
                            language=batch_lang,
                            return_time_stamps=want_align,
                        )
                    except Exception:
                        if not want_align:
                            raise
                        # fallback if auto language detects a language outside ForcedAligner's 11-lang set
                        results = self.model.transcribe(
                            audio=batch_audio,
                            context=batch_ctx,
                            language=batch_lang,
                            return_time_stamps=False,
                        )

                    for (chunk_start, chunk_end, _), res in zip(sub, results):
                        detected = _to_iso_lang(getattr(res, "language", None))
                        if detected:
                            lang_votes[detected] += 1

                        chunk_text = str(getattr(res, "text", "") or "").strip()
                        if not chunk_text:
                            continue

                        align_items = _extract_align_items(getattr(res, "time_stamps", None))
                        segments.extend(
                            _project_aligned_segments(chunk_text, align_items, chunk_start, chunk_end)
                        )

            detected_iso = (
                lang_votes.most_common(1)[0][0]
                if lang_votes
                else (_to_iso_lang(language) or "ko")
            )
            inference_seconds = round(time.perf_counter() - t0, 2)

            return {
                "gpu": self.gpu_name,
                "download_seconds": download_seconds,
                "inference_seconds": inference_seconds,
                "language": detected_iso,
                "language_probability": None,
                "duration": round(total_samples / SAMPLING_RATE, 3),
                "segments": segments,
            }
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
