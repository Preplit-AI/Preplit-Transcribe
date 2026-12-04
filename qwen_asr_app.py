from collections import Counter
import ipaddress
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
MAX_ASR_CONCURRENCY = 160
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


def _segment_chunk_text(chunk_text: str, chunk_start: float, chunk_end: float) -> list[dict]:
    clean_text = chunk_text.strip()
    if not clean_text:
        return []

    pieces = [clean_text[s:e].strip() for s, e in _split_sentence_spans(clean_text)]
    pieces = [p for p in pieces if p]
    if len(pieces) <= 1:
        return [{"start": round(chunk_start, 3), "end": round(chunk_end, 3), "text": clean_text}]

    # distribute sentence timestamps proportionally across the 30s chunk by non-whitespace length
    weights = [max(1, sum(1 for ch in p if not ch.isspace())) for p in pieces]
    total_weight = sum(weights)
    span_dur = max(0.0, chunk_end - chunk_start)

    segments: list[dict] = []
    cum_weight = 0
    prev_end = chunk_start
    for idx, (piece, w) in enumerate(zip(pieces, weights)):
        seg_start = prev_end
        if idx + 1 == len(pieces):
            seg_end = max(seg_start, chunk_end)
        else:
            cum_weight += w
            seg_end = max(seg_start, min(chunk_end, chunk_start + span_dur * (cum_weight / total_weight)))
        prev_end = seg_end
        segments.append(
            {
                "start": round(seg_start, 3),
                "end": round(seg_end, 3),
                "text": piece,
            }
        )
    return segments


def _read_container_memory_gib(min_gib: float = 8.0, max_gib: float = 32.0) -> float:
    for path in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                used_bytes = int(f.read().strip())
            if used_bytes > 0:
                return round(max(min_gib, min(max_gib, used_bytes / (1024.0 ** 3))), 2)
        except (OSError, ValueError):
            continue
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    kib = int(line.split()[1])
                    return round(max(min_gib, min(max_gib, kib / (1024.0 ** 2))), 2)
    except (OSError, ValueError, IndexError):
        pass
    return 10.0


@app.cls(
    image=image,
    gpu=["A10", "L4", "L40S", "A100"],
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
        # disable NCCL heartbeat & timeout-dump monitors so restored snapshots don't poll dead TCPStore sockets
        os.environ["TORCH_NCCL_ENABLE_MONITORING"] = "0"
        os.environ["TORCH_NCCL_DUMP_ON_TIMEOUT"] = "0"
        os.environ["TORCH_NCCL_TRACE_BUFFER_SIZE"] = "0"

        import gc
        import numpy as np
        import torch
        from qwen_asr import Qwen3ASRModel

        self.gpu_lock = threading.Lock()
        self.gpu_name = "unknown"
        self._vllm_sleeping = False

        # compile + capture CUDA graphs once inside the GPU snapshot
        self.model = Qwen3ASRModel.LLM(
            model=ASR_MODEL_DIR,
            gpu_memory_utilization=0.85,
            max_model_len=4096,
            max_num_seqs=MAX_ASR_CONCURRENCY,
            max_inference_batch_size=-1,
            max_new_tokens=2048,
            enable_sleep_mode=True,
        )

        # warm up ASR kernels before freezing snapshot
        dummy = np.zeros(SAMPLING_RATE // 2, dtype=np.float32)
        try:
            self.model.transcribe(
                audio=(dummy, SAMPLING_RATE),
                language="Korean",
                return_time_stamps=False,
            )
        except Exception as exc:
            print(f"[qwen-asr] ASR warmup skipped: {exc}")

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

        raw_suffix = os.path.splitext(parsed.path)[1].lower()
        suffix = raw_suffix if re.fullmatch(r"\.[a-z0-9]{1,8}", raw_suffix) else ".audio"
        fd, tmp_path = tempfile.mkstemp(suffix=suffix)
        os.close(fd)

        try:
            t_dl = time.perf_counter()
            times_start = os.times()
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
                    "cpu_cores": 2.0,
                    "memory_gib": _read_container_memory_gib(),
                    "download_seconds": download_seconds,
                    "decode_seconds": decode_seconds,
                    "asr_seconds": 0.0,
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

            all_audios = [(audio[s:e], SAMPLING_RATE) for s, e, _, _ in chunks]
            all_langs = [language] * len(chunks) if language is not None else None
            all_ctx = [context] * len(chunks) if context else ""

            with self.gpu_lock:
                if getattr(self, "_vllm_sleeping", False):
                    self.model.model.wake_up()
                    self._vllm_sleeping = False

                # pass all chunks together so vLLM's continuous batcher saturates slots without bubbles
                t_asr = time.perf_counter()
                asr_results = self.model.transcribe(
                    audio=all_audios,
                    context=all_ctx,
                    language=all_langs,
                    return_time_stamps=False,
                )
                asr_seconds = round(time.perf_counter() - t_asr, 2)

            lang_votes: Counter[str] = Counter()
            segments: list[dict] = []
            for (_, _, c_start, c_end), res in zip(chunks, asr_results):
                detected = _to_iso_lang(getattr(res, "language", None))
                if detected:
                    lang_votes[detected] += 1

                chunk_text = str(getattr(res, "text", "") or "").strip()
                if chunk_text:
                    segments.extend(_segment_chunk_text(chunk_text, c_start, c_end))

            detected_iso = (
                lang_votes.most_common(1)[0][0]
                if lang_votes
                else (_to_iso_lang(language) or "ko")
            )
            inference_seconds = round(time.perf_counter() - t0, 2)
            wall_sec = max(0.1, time.perf_counter() - t_dl)
            times_end = os.times()
            cpu_used = (
                (times_end.user - times_start.user)
                + (times_end.system - times_start.system)
                + (times_end.children_user - times_start.children_user)
                + (times_end.children_system - times_start.children_system)
            )
            cpu_cores = round(max(2.0, min(4.0, cpu_used / wall_sec)), 2)
            memory_gib = _read_container_memory_gib()
            print(
                f"[qwen-asr] gpu={self.gpu_name} chunks={len(chunks)} "
                f"dl={download_seconds:.2f}s dec={decode_seconds:.2f}s "
                f"asr={asr_seconds:.2f}s total={inference_seconds:.2f}s "
                f"cpu={cpu_cores:.2f} mem={memory_gib:.2f}GiB"
            )

            return {
                "gpu": self.gpu_name,
                "cpu_cores": cpu_cores,
                "memory_gib": memory_gib,
                "download_seconds": download_seconds,
                "decode_seconds": decode_seconds,
                "asr_seconds": asr_seconds,
                "inference_seconds": inference_seconds,
                "language": detected_iso,
                "language_probability": None,
                "duration": round(total_samples / SAMPLING_RATE, 3),
                "segments": segments,
            }
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
