from collections import Counter
import ipaddress
import math
import os
import re
import socket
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
MAX_AUDIO_SECONDS = 14400
MAX_AUDIO_SAMPLES = MAX_AUDIO_SECONDS * SAMPLING_RATE
CHUNK_SECONDS = 30
CHUNK_SAMPLES = CHUNK_SECONDS * SAMPLING_RATE
MAX_ASR_CONCURRENCY = 112
ALIGN_SPAN_CHUNKS = 4
ALIGN_BATCH_SIZE = 10
_MAX_CONTEXT_CHARS = 1000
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
    .apt_install("ffmpeg", "libsndfile1", "build-essential")
    .pip_install(
        "qwen-asr[vllm]",
        "huggingface-hub>=0.25.0",
        "fastapi[standard]",
        "soundfile",
    )
    .env(
        {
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


def _is_disallowed_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None and _is_disallowed_ip(mapped):
        return True
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )


def _validate_remote_url(url: str, *, resolve_dns: bool = False) -> urllib.parse.SplitResult:
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").strip().lower()
    if parsed.scheme not in ("http", "https") or not parsed.netloc or not host:
        raise ValueError("audio_url must be a valid http(s) URL")
    if host in _BLOCKED_HOSTS or host.endswith(".local") or host.endswith(".internal"):
        raise ValueError("audio_url points to a disallowed local host")

    clean_host = host.split("%", 1)[0]
    try:
        ip = ipaddress.ip_address(clean_host)
    except ValueError:
        ip = None

    if ip is not None:
        if _is_disallowed_ip(ip):
            raise ValueError("audio_url points to a disallowed IP address")
        return parsed

    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host, None)
        except socket.gaierror as exc:
            raise ValueError(f"Could not resolve audio_url host: {host}") from exc
        for info in infos:
            addr = info[4][0].split("%", 1)[0]
            try:
                resolved_ip = ipaddress.ip_address(addr)
            except ValueError:
                continue
            if _is_disallowed_ip(resolved_ip):
                raise ValueError("audio_url resolved to a disallowed IP address")

    return parsed


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    max_redirections = 5

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urljoin(req.full_url, newurl)
        _validate_remote_url(target, resolve_dns=True)
        return super().redirect_request(req, fp, code, msg, headers, target)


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
    if hasattr(raw_ts, "items") and not callable(raw_ts.items):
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
        raw_s = float(item.start_time)
        raw_e = float(item.end_time)
        if not (math.isfinite(raw_s) and math.isfinite(raw_e)):
            continue
        t_start = max(chunk_offset, min(chunk_end, chunk_offset + raw_s))
        t_end = max(t_start, min(chunk_end, chunk_offset + raw_e))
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


def _build_align_spans(
    chunks: list[tuple[int, int, float, float]],
    asr_results: list,
    forced_language: str | None,
    *,
    max_span_chunks: int = ALIGN_SPAN_CHUNKS,
) -> list[dict]:
    spans: list[dict] = []
    cur: dict | None = None

    for (start_sample, end_sample, c_start, c_end), res in zip(chunks, asr_results):
        text = str(getattr(res, "text", "") or "").strip()
        if not text:
            if cur is not None:
                spans.append(cur)
                cur = None
            continue

        align_lang = forced_language or _normalize_language(getattr(res, "language", None))
        can_align = bool(align_lang and align_lang.lower() in _ALIGNER_SUPPORTED_LANGS)

        if (
            can_align
            and cur is not None
            and cur["align_lang"] == align_lang
            and len(cur["chunks"]) < max_span_chunks
            and cur["end_sample"] == start_sample
        ):
            cur["end_sample"] = end_sample
            cur["end_sec"] = c_end
            cur["texts"].append(text)
            cur["chunks"].append((c_start, c_end, text))
            continue

        if cur is not None:
            spans.append(cur)

        cur = {
            "start_sample": start_sample,
            "end_sample": end_sample,
            "start_sec": c_start,
            "end_sec": c_end,
            "align_lang": align_lang if can_align else None,
            "texts": [text],
            "chunks": [(c_start, c_end, text)],
        }
        if not can_align:
            spans.append(cur)
            cur = None

    if cur is not None:
        spans.append(cur)
    return spans


@app.cls(
    image=image,
    gpu="A10",
    cpu=(2.0, 4.0),
    memory=(8192, 32768),
    timeout=600,
    startup_timeout=180,
    scaledown_window=5,
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
)
@modal.concurrent(max_inputs=2)
class QwenASRTranscriber:
    @modal.enter(snap=True)
    def load_model(self):
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        os.environ["HF_HUB_OFFLINE"] = "1"
        # disable NCCL TCPStore heartbeat monitor so restored GPU snapshots don't log Broken pipe against dead snapshot sockets
        os.environ["TORCH_NCCL_ENABLE_MONITORING"] = "0"

        import gc
        import numpy as np
        import torch
        from qwen_asr import Qwen3ASRModel

        self.gpu_lock = threading.Lock()
        self.gpu_name = "unknown"
        self._vllm_sleeping = False

        # compile + capture CUDA graphs once inside the GPU snapshot; 0.64 VRAM fits 112 slots and leaves room for ForcedAligner
        self.model = Qwen3ASRModel.LLM(
            model=ASR_MODEL_DIR,
            gpu_memory_utilization=0.64,
            max_model_len=4096,
            max_num_seqs=MAX_ASR_CONCURRENCY,
            max_inference_batch_size=-1,
            max_new_tokens=2048,
            enable_sleep_mode=True,
            forced_aligner=ALIGNER_MODEL_DIR,
            forced_aligner_kwargs={
                "dtype": torch.bfloat16,
                "device_map": "cuda:0",
            },
        )

        # warm up both ASR and ForcedAligner (including soynlp Korean tokenizer) before freezing snapshot
        dummy = np.zeros(SAMPLING_RATE // 2, dtype=np.float32)
        try:
            self.model.transcribe(
                audio=(dummy, SAMPLING_RATE),
                language="Korean",
                return_time_stamps=False,
            )
        except Exception as exc:
            print(f"[qwen-asr] ASR warmup skipped: {exc}")
        forced_aligner = getattr(self.model, "forced_aligner", None)
        if forced_aligner is not None:
            try:
                forced_aligner.align(
                    audio=(dummy, SAMPLING_RATE),
                    text="테스트",
                    language="Korean",
                )
            except Exception as exc:
                print(f"[qwen-asr] ForcedAligner warmup skipped: {exc}")

        # sleep vLLM before snapshotting to drop empty KV cache and shrink snapshot restore size
        vllm_engine = getattr(self.model, "model", None)
        if vllm_engine is not None and hasattr(vllm_engine, "sleep"):
            try:
                vllm_engine.sleep(level=1)
                self._vllm_sleeping = True
            except Exception as exc:
                print(f"[qwen-asr] vLLM sleep skipped before snapshot: {exc}")
        gc.collect()
        torch.cuda.empty_cache()

    @modal.enter(snap=False)
    def wake_up(self):
        if getattr(self, "_vllm_sleeping", False):
            self.model.model.wake_up()
            self._vllm_sleeping = False

        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                text=True,
                timeout=5,
            ).strip()
            self.gpu_name = out.splitlines()[0] if out else "unknown"
        except Exception:
            self.gpu_name = "unknown"

    @modal.exit()
    def shutdown(self):
        from concurrent.futures import ThreadPoolExecutor
        import gc

        vllm_engine = getattr(getattr(self, "model", None), "model", None)
        llm_engine = getattr(vllm_engine, "llm_engine", None)
        engine_core = getattr(llm_engine, "engine_core", None)
        raw_core = getattr(engine_core, "engine_core", engine_core)
        executor = getattr(raw_core, "model_executor", None)
        driver_worker = getattr(executor, "driver_worker", None)

        if engine_core is not None and hasattr(engine_core, "shutdown"):
            try:
                engine_core.shutdown()
            except Exception as exc:
                print(f"[qwen-asr] engine_core shutdown warning: {exc}")

        # shut down any lingering ThreadPoolExecutor (e.g. WorkerAsyncOutput_0) so Modal exits immediately
        for holder in (executor, driver_worker, raw_core):
            if holder is None or not hasattr(holder, "__dict__"):
                continue
            for obj in vars(holder).values():
                if isinstance(obj, ThreadPoolExecutor):
                    try:
                        obj.shutdown(wait=True, cancel_futures=True)
                    except Exception:
                        pass

        try:
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass

        self.model = None
        gc.collect()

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
                        nframes = wf.getnframes()
                        if nframes > MAX_AUDIO_SAMPLES:
                            raise ValueError(f"Audio duration exceeds maximum limit ({MAX_AUDIO_SECONDS}s).")
                        raw = wf.readframes(nframes)
                        return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            except ValueError:
                raise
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
                "-t",
                str(MAX_AUDIO_SECONDS + 1),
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
        if not isinstance(payload, dict):
            raise ValueError("payload must be a JSON object")
        if payload.get("warmup"):
            return {"ok": True, "warmed": True, "gpu": self.gpu_name}

        audio_url = str(payload.get("audio_url") or "")
        parsed = _validate_remote_url(audio_url, resolve_dns=True)

        language = _normalize_language(payload.get("language") or payload.get("language_mode"))
        context = str(
            payload.get("context")
            or payload.get("initial_prompt")
            or payload.get("course_keywords")
            or ""
        ).strip()[:_MAX_CONTEXT_CHARS]
        raw_align_bs = payload.get("align_batch_size")
        align_batch_size = ALIGN_BATCH_SIZE
        if raw_align_bs is not None and not isinstance(raw_align_bs, bool):
            try:
                align_batch_size = max(1, min(ALIGN_BATCH_SIZE, int(raw_align_bs)))
            except (TypeError, ValueError):
                align_batch_size = ALIGN_BATCH_SIZE

        raw_suffix = os.path.splitext(parsed.path)[1].lower()
        suffix = raw_suffix if re.fullmatch(r"\.[a-z0-9]{1,8}", raw_suffix) else ".audio"
        fd, tmp_path = tempfile.mkstemp(suffix=suffix)
        os.close(fd)

        try:
            t_dl = time.perf_counter()
            opener = urllib.request.build_opener(_SafeRedirectHandler)
            req = urllib.request.Request(
                audio_url,
                headers={"User-Agent": "Modal-QwenASR-Worker/1.0"},
            )
            total_downloaded = 0
            with opener.open(req, timeout=60) as resp, open(tmp_path, "wb") as out_file:
                _validate_remote_url(resp.geturl(), resolve_dns=True)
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
            decode_seconds = round(time.perf_counter() - t0, 2)
            total_samples = int(audio.shape[0])
            if total_samples > MAX_AUDIO_SAMPLES:
                raise ValueError(f"Audio duration exceeds maximum limit ({MAX_AUDIO_SECONDS}s).")

            if total_samples < 2:
                return {
                    "gpu": self.gpu_name,
                    "download_seconds": download_seconds,
                    "decode_seconds": decode_seconds,
                    "asr_seconds": 0.0,
                    "align_seconds": 0.0,
                    "inference_seconds": decode_seconds,
                    "language": _to_iso_lang(language) or "ko",
                    "language_probability": None,
                    "duration": 0.0,
                    "segments": [],
                }

            chunks: list[tuple[int, int, float, float]] = []
            for start_sample in range(0, total_samples, CHUNK_SAMPLES):
                end_sample = min(start_sample + CHUNK_SAMPLES, total_samples)
                if end_sample - start_sample < 2:
                    break
                chunks.append((start_sample, end_sample, start_sample / SAMPLING_RATE, end_sample / SAMPLING_RATE))

            want_align = (language is None) or (language.lower() in _ALIGNER_SUPPORTED_LANGS)
            all_audios = [(audio[s:e], SAMPLING_RATE) for s, e, _, _ in chunks]
            all_langs = [language] * len(chunks) if language is not None else None
            all_ctx = [context] * len(chunks) if context else ""

            with self.gpu_lock:
                if getattr(self, "_vllm_sleeping", False):
                    self.model.model.wake_up()
                    self._vllm_sleeping = False

                # pass all chunks together so vLLM's continuous batcher fills all 112 slots without bubbles
                t_asr = time.perf_counter()
                asr_results = self.model.transcribe(
                    audio=all_audios,
                    context=all_ctx,
                    language=all_langs,
                    return_time_stamps=False,
                )
                asr_seconds = round(time.perf_counter() - t_asr, 2)

                spans = _build_align_spans(chunks, asr_results, language)
                align_by_span: dict[int, list] = {}
                t_align = time.perf_counter()
                forced_aligner = getattr(self.model, "forced_aligner", None)
                if want_align and forced_aligner is not None:
                    to_align = [
                        (span_idx, span)
                        for span_idx, span in enumerate(spans)
                        if span["align_lang"] is not None
                    ]
                    for start in range(0, len(to_align), align_batch_size):
                        batch = to_align[start : start + align_batch_size]
                        try:
                            aligned_batch = forced_aligner.align(
                                audio=[(audio[sp["start_sample"] : sp["end_sample"]], SAMPLING_RATE) for _, sp in batch],
                                text=[" ".join(sp["texts"]) for _, sp in batch],
                                language=[sp["align_lang"] for _, sp in batch],
                            )
                            for (span_idx, _), aligned_res in zip(batch, aligned_batch):
                                align_by_span[span_idx] = _extract_align_items(aligned_res)
                        except Exception as exc:
                            print(f"[qwen-asr] alignment batch skipped ({len(batch)} spans): {exc}")
                            try:
                                import torch

                                torch.cuda.empty_cache()
                            except Exception:
                                pass
                align_seconds = round(time.perf_counter() - t_align, 2)

            lang_votes: Counter[str] = Counter()
            for res in asr_results:
                detected = _to_iso_lang(getattr(res, "language", None))
                if detected:
                    lang_votes[detected] += 1

            segments: list[dict] = []
            for span_idx, span in enumerate(spans):
                items = align_by_span.get(span_idx, [])
                if items:
                    segments.extend(
                        _project_aligned_segments(
                            " ".join(span["texts"]),
                            items,
                            span["start_sec"],
                            span["end_sec"],
                        )
                    )
                else:
                    for c_start, c_end, c_text in span["chunks"]:
                        segments.append({"start": round(c_start, 3), "end": round(c_end, 3), "text": c_text})

            detected_iso = (
                lang_votes.most_common(1)[0][0]
                if lang_votes
                else (_to_iso_lang(language) or "ko")
            )
            inference_seconds = round(time.perf_counter() - t0, 2)
            print(
                f"[qwen-asr] gpu={self.gpu_name} chunks={len(chunks)} spans={len(spans)} "
                f"dl={download_seconds:.2f}s dec={decode_seconds:.2f}s "
                f"asr={asr_seconds:.2f}s align={align_seconds:.2f}s "
                f"total={inference_seconds:.2f}s"
            )

            return {
                "gpu": self.gpu_name,
                "download_seconds": download_seconds,
                "decode_seconds": decode_seconds,
                "asr_seconds": asr_seconds,
                "align_seconds": align_seconds,
                "inference_seconds": inference_seconds,
                "language": detected_iso,
                "language_probability": None,
                "duration": round(total_samples / SAMPLING_RATE, 3),
                "segments": segments,
            }
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
