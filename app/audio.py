from __future__ import annotations

import logging
import math
import re
import shutil
import subprocess
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import onnxruntime as ort
from fastapi import UploadFile

from app.schemas import AudioStats, TranscriptSegment

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
WINDOW_SAMPLES = 512  # 32ms frame at 16 kHz
CONTEXT_SAMPLES = 64  # silero v5/v6 trailing context at 16 kHz
SPACER_SECONDS = 0.20
SPACER_SAMPLES = int(SPACER_SECONDS * SAMPLE_RATE)  # 0.2s zero gap between stitched speech chunks
FADE_SAMPLES = int(0.010 * SAMPLE_RATE)  # 10ms edge fade so cuts don't click
MERGE_GAP_SAMPLES = int(0.30 * SAMPLE_RATE)  # merge speech islands <= 300ms apart
UPLOAD_CHUNK_BYTES = 65536
SAFE_EXT_PATTERN = re.compile(r"\.[a-z0-9]{1,6}")
PRE_VAD_AUDIO_FILTER = "highpass=f=80"
POST_VAD_AUDIO_FILTER = "dynaudnorm=f=150:g=15:m=6:p=0.9"


class UploadTooLargeError(Exception):
    pass


class InvalidAudioError(Exception):
    pass


class AudioProcessingError(Exception):
    pass


@dataclass(frozen=True)
class IntervalMapping:
    trim_start: float
    trim_end: float
    orig_start: float
    orig_end: float


def _safe_nonneg_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        fval = float(value)
        if math.isfinite(fval):
            return max(0.0, fval)
    try:
        fval = float(value)
        if math.isfinite(fval):
            return max(0.0, fval)
    except (TypeError, ValueError):
        pass
    return default


def _pcm16_from_bytes(raw_bytes: bytes) -> np.ndarray:
    if len(raw_bytes) % 2 != 0:
        raw_bytes = raw_bytes[:-1]
    return np.frombuffer(raw_bytes, dtype="<i2")


class TimestampMap:
    def __init__(self, entries: list[IntervalMapping]) -> None:
        self.entries = entries

    def map_time(self, trimmed_seconds: float, *, is_end: bool) -> float:
        if not self.entries:
            return max(0.0, trimmed_seconds)

        if trimmed_seconds <= self.entries[0].trim_start:
            return self.entries[0].orig_start

        for idx, entry in enumerate(self.entries):
            if entry.trim_start <= trimmed_seconds <= entry.trim_end:
                return entry.orig_start + (trimmed_seconds - entry.trim_start)

            if idx + 1 < len(self.entries):
                next_entry = self.entries[idx + 1]
                if entry.trim_end < trimmed_seconds < next_entry.trim_start:
                    return entry.orig_end if is_end else next_entry.orig_start

        return self.entries[-1].orig_end

    def map_segments(self, raw_segments: list[dict[str, Any]]) -> list[TranscriptSegment]:
        mapped: list[TranscriptSegment] = []
        for raw in raw_segments:
            if not isinstance(raw, dict):
                continue
            text = str(raw.get("text") or "").strip()
            if not text:
                continue
            raw_start = _safe_nonneg_float(raw.get("start"), 0.0)
            raw_end = _safe_nonneg_float(raw.get("end"), raw_start)

            orig_start = round(self.map_time(raw_start, is_end=False), 2)
            orig_end = round(self.map_time(raw_end, is_end=True), 2)
            if orig_end < orig_start:
                orig_end = orig_start

            mapped.append(TranscriptSegment(start=orig_start, end=orig_end, text=text))
        return mapped


@dataclass
class ProcessedAudio:
    trimmed_path: Path | None
    no_speech: bool
    stats: AudioStats
    timestamp_map: TimestampMap
    decode_seconds: float = 0.0
    vad_seconds: float = 0.0
    encode_seconds: float = 0.0


class FastEnergyVAD:
    # vectorized NumPy speech-band VAD (~0.07s per hour of audio)
    pass


class SileroVADOnnx:
    def __init__(self, model_path: Path) -> None:
        if not model_path.is_file():
            raise AudioProcessingError(f"Silero VAD ONNX model not found at {model_path}")

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1

        self.session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
            sess_options=opts,
        )

        inputs = {inp.name: inp for inp in self.session.get_inputs()}
        self._uses_combined_state = "state" in inputs
        self._uses_split_hc = "h" in inputs and "c" in inputs
        if not (self._uses_combined_state or self._uses_split_hc):
            raise AudioProcessingError(
                f"Unsupported Silero VAD ONNX inputs: {list(inputs.keys())}"
            )

        sr_input = inputs.get("sr")
        if sr_input is not None and len(sr_input.shape) == 0:
            self._sr_tensor = np.array(SAMPLE_RATE, dtype=np.int64)
        else:
            self._sr_tensor = np.array([SAMPLE_RATE], dtype=np.int64)

        input_shape = inputs["input"].shape
        expected_len = input_shape[1] if len(input_shape) > 1 else None
        # silero v5/v6 expects 64 context + 512 frame = 576 samples at 16 kHz
        self._needs_context = self._uses_combined_state and (
            expected_len is None or expected_len == WINDOW_SAMPLES + CONTEXT_SAMPLES
        )

    def create_stream_state(self) -> dict[str, np.ndarray]:
        # per-call state so concurrent jobs don't clobber each other's LSTM state
        if self._uses_combined_state:
            return {
                "state": np.zeros((2, 1, 128), dtype=np.float32),
                "context": np.zeros((1, CONTEXT_SAMPLES), dtype=np.float32),
                "infer_buf": np.zeros((1, WINDOW_SAMPLES + CONTEXT_SAMPLES), dtype=np.float32),
            }
        return {
            "h": np.zeros((2, 1, 128), dtype=np.float32),
            "c": np.zeros((2, 1, 128), dtype=np.float32),
        }

    def score_chunk(self, chunk_512: np.ndarray, stream_state: dict[str, np.ndarray]) -> float:
        frame = np.reshape(chunk_512, (1, WINDOW_SAMPLES)).astype(np.float32, copy=False)

        if self._uses_combined_state:
            if self._needs_context:
                infer_buf = stream_state["infer_buf"]
                infer_buf[:, :CONTEXT_SAMPLES] = stream_state["context"]
                infer_buf[:, CONTEXT_SAMPLES:] = frame
            else:
                infer_buf = frame

            ort_inputs = {
                "input": infer_buf,
                "state": stream_state["state"],
                "sr": self._sr_tensor,
            }
            out, new_state = self.session.run(None, ort_inputs)
            stream_state["state"] = new_state
            if self._needs_context:
                stream_state["context"][:] = frame[:, -CONTEXT_SAMPLES:]
            return float(np.asarray(out).item())

        ort_inputs = {
            "input": frame,
            "sr": self._sr_tensor,
            "h": stream_state["h"],
            "c": stream_state["c"],
        }
        out, new_h, new_c = self.session.run(None, ort_inputs)
        stream_state["h"] = new_h
        stream_state["c"] = new_c
        return float(np.asarray(out).item())


def _sanitize_extension(filename: str | None) -> str:
    if not filename:
        return ".bin"
    ext = Path(filename).suffix.lower()
    if SAFE_EXT_PATTERN.fullmatch(ext):
        return ext
    return ".bin"


async def save_upload_safely(upload: UploadFile, work_dir: Path, max_bytes: int) -> Path:
    raw_path = work_dir / f"raw_input{_sanitize_extension(upload.filename)}"
    total_bytes = 0

    try:
        with raw_path.open("wb") as out_file:
            while True:
                chunk = await upload.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise UploadTooLargeError(
                        f"Uploaded file exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB."
                    )
                out_file.write(chunk)
    except BaseException:
        raw_path.unlink(missing_ok=True)
        raise
    finally:
        await upload.close()

    if total_bytes == 0:
        raw_path.unlink(missing_ok=True)
        raise InvalidAudioError("Uploaded audio file is empty.")

    return raw_path


def _find_ffmpeg() -> str | None:
    for candidate in (
        shutil.which("ffmpeg"),
        "/opt/homebrew/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
        "/usr/bin/ffmpeg",
    ):
        if candidate and Path(candidate).is_file():
            return candidate
    return None


def _read_pcm16_16k_mono_wav_frames(path: Path) -> int | None:
    try:
        file_size = path.stat().st_size
        if file_size < 44:
            return None
        with wave.open(str(path), "rb") as wf:
            if (
                wf.getnchannels() == 1
                and wf.getsampwidth() == 2
                and wf.getframerate() == SAMPLE_RATE
                and wf.getcomptype() == "NONE"
            ):
                declared = wf.getnframes()
                max_possible = max(0, file_size - 44) // 2
                return min(declared, max_possible)
    except (wave.Error, EOFError, OSError):
        return None
    return None


def _find_ffprobe() -> str | None:
    ffmpeg_bin = _find_ffmpeg()
    candidates = [
        shutil.which("ffprobe"),
        str(Path(ffmpeg_bin).with_name("ffprobe")) if ffmpeg_bin else None,
        "/opt/homebrew/bin/ffprobe",
        "/usr/local/bin/ffprobe",
        "/usr/bin/ffprobe",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    return None


def probe_audio_duration_seconds(raw_path: Path) -> tuple[float, bool] | None:
    # fast path for 16k PCM16 WAV avoids spawning ffprobe
    direct_frames = _read_pcm16_16k_mono_wav_frames(raw_path)
    if direct_frames is not None and direct_frames > 0:
        return direct_frames / float(SAMPLE_RATE), True

    ffprobe_bin = _find_ffprobe()
    if ffprobe_bin is None:
        return None

    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(raw_path),
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None

    if proc.returncode != 0:
        return None

    for line in proc.stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            dur = float(stripped)
        except ValueError:
            return None
        if math.isfinite(dur) and dur > 0.0:
            return dur, False
        return None
    return None


def normalize_to_wav16k(raw_path: Path, wav_path: Path, max_duration_seconds: int) -> int:
    try:
        direct_frames = _read_pcm16_16k_mono_wav_frames(raw_path)
        if direct_frames is not None:
            if direct_frames <= 0:
                raise InvalidAudioError("Audio file contains no playable audio frames.")
            duration = direct_frames / float(SAMPLE_RATE)
            if duration > max_duration_seconds:
                raise InvalidAudioError(
                    f"Audio duration ({duration:.1f}s) exceeds maximum allowed limit ({max_duration_seconds}s)."
                )
            shutil.move(str(raw_path), str(wav_path))
            return direct_frames

        ffmpeg_bin = _find_ffmpeg()
        if ffmpeg_bin is None:
            raise AudioProcessingError(
                "ffmpeg is required to decode non-PCM audio formats."
            )

        try:
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-threads",
                    "0",
                    "-y",
                    "-i",
                    str(raw_path),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    str(SAMPLE_RATE),
                    "-t",
                    str(max_duration_seconds + 1),
                    "-af",
                    PRE_VAD_AUDIO_FILTER,
                    "-c:a",
                    "pcm_s16le",
                    str(wav_path),
                ],
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            wav_path.unlink(missing_ok=True)
            raise AudioProcessingError("Audio decoding timed out.") from exc
        if proc.returncode != 0:
            wav_path.unlink(missing_ok=True)
            detail = (proc.stderr or "").strip()[:240] or "ffmpeg failed to decode media"
            raise InvalidAudioError(f"Could not decode audio file: {detail}")
    finally:
        raw_path.unlink(missing_ok=True)

    frames = _read_pcm16_16k_mono_wav_frames(wav_path)
    if frames is None or frames <= 0:
        wav_path.unlink(missing_ok=True)
        raise InvalidAudioError("Audio file contains no playable audio frames.")

    duration = frames / float(SAMPLE_RATE)
    if duration > max_duration_seconds:
        wav_path.unlink(missing_ok=True)
        raise InvalidAudioError(
            f"Audio duration ({duration:.1f}s) exceeds maximum allowed limit ({max_duration_seconds}s)."
        )

    return frames


def _merge_and_pad_segments(
    raw_segments: list[tuple[int, int]],
    *,
    total_samples: int,
    pad_samples: int,
) -> list[tuple[int, int]]:
    if not raw_segments:
        return []

    merged: list[tuple[int, int]] = []
    for seg_start, seg_end in raw_segments:
        padded_start = max(0, seg_start - pad_samples)
        padded_end = min(total_samples, seg_end + pad_samples)
        if merged and padded_start - merged[-1][1] <= MERGE_GAP_SAMPLES:
            prev_start, prev_end = merged[-1]
            merged[-1] = (prev_start, max(prev_end, padded_end))
        else:
            merged.append((padded_start, padded_end))
    return merged


def detect_speech_intervals_fast(
    wav_path: Path,
    *,
    min_speech_ms: int,
    min_silence_ms: int,
    speech_pad_ms: int,
) -> tuple[list[tuple[int, int]], int]:
    min_speech_samples = int(min_speech_ms * SAMPLE_RATE / 1000)
    min_silence_samples = int(min_silence_ms * SAMPLE_RATE / 1000)
    pad_samples = int(speech_pad_ms * SAMPLE_RATE / 1000)

    db_chunks: list[np.ndarray] = []
    tail_frame_len = 0
    actual_total_samples = 0

    with wave.open(str(wav_path), "rb") as wf:
        batch_frames = WINDOW_SAMPLES * 2048  # ~65.5s per chunk

        while True:
            raw_bytes = wf.readframes(batch_frames)
            if not raw_bytes:
                break

            pcm_i16 = _pcm16_from_bytes(raw_bytes)
            if len(pcm_i16) == 0:
                continue
            pcm = pcm_i16.astype(np.float32) / 32768.0
            n = len(pcm)
            actual_total_samples += n

            n_full = (n // WINDOW_SAMPLES) * WINDOW_SAMPLES
            if n_full > 0:
                frames = pcm[:n_full].reshape(-1, WINDOW_SAMPLES)
                centered = frames - np.mean(frames, axis=1, keepdims=True)
                pre = centered[:, 1:] - 0.85 * centered[:, :-1]
                ms = np.mean(pre * pre, axis=1)
                db_chunks.append(10.0 * np.log10(np.maximum(ms, 1e-10)))

            rem = pcm[n_full:]
            if len(rem) > 0:
                tail_frame_len = len(rem)
                centered_tail = rem - float(np.mean(rem))
                if len(centered_tail) >= 2:
                    pre_tail = centered_tail[1:] - 0.85 * centered_tail[:-1]
                    ms_tail = float(np.mean(pre_tail * pre_tail))
                else:
                    ms_tail = float(np.mean(centered_tail * centered_tail))
                db_tail = 10.0 * math.log10(max(ms_tail, 1e-10))
                db_chunks.append(np.array([db_tail], dtype=np.float32))

    if not db_chunks or actual_total_samples <= 0:
        return [], 0

    frame_db = np.concatenate(db_chunks)
    p10, p95 = (float(x) for x in np.percentile(frame_db, [10, 95]))
    k = min(len(frame_db), max(1, min_speech_samples // WINDOW_SAMPLES))
    peak_db = float(np.partition(frame_db, -k)[-k])

    # skip pure silence or steady room hum/HVAC with no real speech bursts
    if peak_db < -50.0 or (peak_db < -38.0 and (peak_db - p10) < 6.0):
        return [], actual_total_samples

    # cap the noise floor so non-stop speech (high p10) doesn't clip quiet syllables
    noise_floor = min(p10, -34.0, p95 - 8.0)
    start_db = max(-50.0, noise_floor + 5.5)
    end_db = max(-53.0, start_db - 2.5)

    raw_segments: list[tuple[int, int]] = []
    in_speech = False
    speech_start = 0
    temp_end = 0
    pos = 0

    db_values = frame_db.tolist()
    last_idx = len(db_values) - 1

    for idx, db_val in enumerate(db_values):
        actual_len = (
            tail_frame_len if (idx == last_idx and tail_frame_len > 0) else WINDOW_SAMPLES
        )
        window_end = min(actual_total_samples, pos + actual_len)

        if db_val >= start_db:
            if not in_speech:
                in_speech = True
                speech_start = pos
            temp_end = 0
        elif in_speech:
            if db_val >= end_db:
                temp_end = 0
            else:
                if temp_end == 0:
                    temp_end = pos
                if window_end - temp_end >= min_silence_samples:
                    if temp_end - speech_start >= min_speech_samples:
                        raw_segments.append((speech_start, temp_end))
                    in_speech = False
                    temp_end = 0

        pos += actual_len

    if in_speech and (actual_total_samples - speech_start) >= min_speech_samples:
        raw_segments.append((speech_start, actual_total_samples))

    merged = _merge_and_pad_segments(
        raw_segments,
        total_samples=actual_total_samples,
        pad_samples=pad_samples,
    )
    return merged, actual_total_samples


def detect_speech_intervals(
    wav_path: Path,
    vad: SileroVADOnnx,
    *,
    threshold: float,
    min_speech_ms: int,
    min_silence_ms: int,
    speech_pad_ms: int,
) -> tuple[list[tuple[int, int]], int]:
    end_threshold = max(0.05, threshold - 0.15)
    min_speech_samples = int(min_speech_ms * SAMPLE_RATE / 1000)
    min_silence_samples = int(min_silence_ms * SAMPLE_RATE / 1000)
    pad_samples = int(speech_pad_ms * SAMPLE_RATE / 1000)

    stream_state = vad.create_stream_state()
    raw_segments: list[tuple[int, int]] = []

    in_speech = False
    speech_start = 0
    temp_end = 0
    pos = 0

    with wave.open(str(wav_path), "rb") as wf:
        declared_samples = wf.getnframes()
        batch_frames = WINDOW_SAMPLES * 256

        while True:
            raw_bytes = wf.readframes(batch_frames)
            if not raw_bytes:
                break

            pcm_i16 = _pcm16_from_bytes(raw_bytes)
            if len(pcm_i16) == 0:
                continue
            pcm = pcm_i16.astype(np.float32) / 32768.0
            offset = 0
            n = len(pcm)

            while offset < n:
                chunk = pcm[offset : offset + WINDOW_SAMPLES]
                actual_len = len(chunk)
                if actual_len < WINDOW_SAMPLES:
                    padded = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
                    padded[:actual_len] = chunk
                    chunk = padded

                window_end = min(declared_samples, pos + actual_len)
                if not in_speech and float(np.max(np.abs(chunk))) < 0.0015:
                    if "context" in stream_state:
                        stream_state["context"][0, :] = chunk[-CONTEXT_SAMPLES:]
                    prob = 0.0
                else:
                    prob = vad.score_chunk(chunk, stream_state)

                if prob >= threshold:
                    if not in_speech:
                        in_speech = True
                        speech_start = pos
                    temp_end = 0
                elif in_speech:
                    if prob >= end_threshold:
                        temp_end = 0
                    else:
                        if temp_end == 0:
                            temp_end = pos
                        if window_end - temp_end >= min_silence_samples:
                            if temp_end - speech_start >= min_speech_samples:
                                raw_segments.append((speech_start, temp_end))
                            in_speech = False
                            temp_end = 0

                pos += actual_len
                offset += actual_len

    total_samples = pos
    if in_speech and (total_samples - speech_start) >= min_speech_samples:
        raw_segments.append((speech_start, total_samples))

    merged = _merge_and_pad_segments(
        raw_segments,
        total_samples=total_samples,
        pad_samples=pad_samples,
    )
    return merged, total_samples


def _apply_edge_fades(
    samples: np.ndarray,
    *,
    fade_in: bool,
    fade_out: bool,
) -> np.ndarray:
    n = len(samples)
    if n < 4:
        return samples
    fade_len = min(FADE_SAMPLES, n // 2)
    if fade_len <= 0:
        return samples

    out = samples.astype(np.float32, copy=True)
    if fade_in:
        ramp = np.linspace(0.0, 1.0, fade_len, endpoint=False, dtype=np.float32)
        out[:fade_len] *= ramp
    if fade_out:
        ramp = np.linspace(1.0, 0.0, fade_len, endpoint=False, dtype=np.float32)
        out[-fade_len:] *= ramp
    return np.clip(np.rint(out), -32768, 32767).astype("<i2")


def _stream_trimmed_to_adpcm(
    src_wav: Path,
    adpcm_path: Path,
    work_dir: Path,
    intervals: list[tuple[int, int]],
    total_samples: int,
    ffmpeg_bin: str,
    *,
    audio_filter: str | None = POST_VAD_AUDIO_FILTER,
) -> tuple[TimestampMap, int] | None:
    # pipe straight to ffmpeg IMA ADPCM so we skip writing an intermediate WAV
    mappings: list[IntervalMapping] = []
    trim_cursor = 0
    spacer_bytes = np.zeros(SPACER_SAMPLES, dtype="<i2").tobytes()
    err_path = work_dir / "ffmpeg_adpcm.err"
    proc: subprocess.Popen[bytes] | None = None

    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "s16le",
        "-ar",
        str(SAMPLE_RATE),
        "-ac",
        "1",
        "-i",
        "pipe:0",
    ]
    if audio_filter:
        cmd.extend(["-af", audio_filter])
    cmd.extend(["-c:a", "adpcm_ima_wav", "-ac", "1", "-ar", str(SAMPLE_RATE), str(adpcm_path)])

    try:
        with err_path.open("wb") as err_file:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=err_file,
            )

            assert proc.stdin is not None
            try:
                with wave.open(str(src_wav), "rb") as wf_in:
                    for idx, (orig_start, orig_end) in enumerate(intervals):
                        seg_len = orig_end - orig_start
                        if seg_len <= 0:
                            continue

                        wf_in.setpos(orig_start)
                        remaining = seg_len
                        written_in_seg = 0
                        chunk_idx = 0

                        while remaining > 0:
                            to_read = min(remaining, 65536)
                            raw = wf_in.readframes(to_read)
                            samples = _pcm16_from_bytes(raw)
                            if len(samples) == 0:
                                break

                            is_first_chunk = chunk_idx == 0
                            is_last_chunk = remaining <= len(samples)
                            fade_in = is_first_chunk and orig_start > 0
                            fade_out = is_last_chunk and orig_end < total_samples

                            if fade_in or fade_out:
                                faded = _apply_edge_fades(
                                    samples, fade_in=fade_in, fade_out=fade_out
                                )
                                proc.stdin.write(faded.tobytes())
                            else:
                                proc.stdin.write(
                                    samples.tobytes() if len(raw) != len(samples) * 2 else raw
                                )

                            written_in_seg += len(samples)
                            remaining -= len(samples)
                            chunk_idx += 1

                        if written_in_seg > 0:
                            mappings.append(
                                IntervalMapping(
                                    trim_start=trim_cursor / float(SAMPLE_RATE),
                                    trim_end=(trim_cursor + written_in_seg) / float(SAMPLE_RATE),
                                    orig_start=orig_start / float(SAMPLE_RATE),
                                    orig_end=(orig_start + written_in_seg) / float(SAMPLE_RATE),
                                )
                            )
                            trim_cursor += written_in_seg
                            if idx + 1 < len(intervals):
                                proc.stdin.write(spacer_bytes)
                                trim_cursor += SPACER_SAMPLES
            except (BrokenPipeError, OSError):
                pass
            finally:
                try:
                    proc.stdin.close()
                except OSError:
                    pass

            try:
                proc.wait(timeout=300)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                adpcm_path.unlink(missing_ok=True)
                logger.warning("Direct ADPCM streaming timed out; falling back to WAV.")
                return None

        if proc.returncode == 0 and adpcm_path.is_file() and adpcm_path.stat().st_size > 0:
            return TimestampMap(mappings), trim_cursor

        err_msg = ""
        if err_path.is_file():
            err_msg = err_path.read_text(encoding="utf-8", errors="replace").strip()[:240]
        adpcm_path.unlink(missing_ok=True)
        logger.warning("Direct ADPCM streaming unavailable; falling back (%s)", err_msg)
        return None
    except OSError as exc:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
        adpcm_path.unlink(missing_ok=True)
        logger.warning("Could not spawn ffmpeg for ADPCM streaming: %s", exc)
        return None
    finally:
        err_path.unlink(missing_ok=True)


def _build_trimmed_wav(
    src_wav: Path,
    dst_wav: Path,
    intervals: list[tuple[int, int]],
    total_samples: int,
) -> tuple[TimestampMap, int]:
    mappings: list[IntervalMapping] = []
    trim_cursor = 0
    spacer_bytes = np.zeros(SPACER_SAMPLES, dtype="<i2").tobytes()

    with wave.open(str(src_wav), "rb") as wf_in, wave.open(str(dst_wav), "wb") as wf_out:
        wf_out.setnchannels(1)
        wf_out.setsampwidth(2)
        wf_out.setframerate(SAMPLE_RATE)

        for idx, (orig_start, orig_end) in enumerate(intervals):
            seg_len = orig_end - orig_start
            if seg_len <= 0:
                continue

            wf_in.setpos(orig_start)
            remaining = seg_len
            written_in_seg = 0
            chunk_idx = 0
            while remaining > 0:
                to_read = min(remaining, 65536)
                raw = wf_in.readframes(to_read)
                samples = _pcm16_from_bytes(raw)
                if len(samples) == 0:
                    break

                is_first_chunk = chunk_idx == 0
                is_last_chunk = remaining <= len(samples)
                fade_in = is_first_chunk and orig_start > 0
                fade_out = is_last_chunk and orig_end < total_samples

                if fade_in or fade_out:
                    samples = _apply_edge_fades(samples, fade_in=fade_in, fade_out=fade_out)
                    wf_out.writeframes(samples.tobytes())
                else:
                    wf_out.writeframes(
                        samples.tobytes() if len(raw) != len(samples) * 2 else raw
                    )

                written_in_seg += len(samples)
                remaining -= len(samples)
                chunk_idx += 1

            if written_in_seg > 0:
                mappings.append(
                    IntervalMapping(
                        trim_start=trim_cursor / float(SAMPLE_RATE),
                        trim_end=(trim_cursor + written_in_seg) / float(SAMPLE_RATE),
                        orig_start=orig_start / float(SAMPLE_RATE),
                        orig_end=(orig_start + written_in_seg) / float(SAMPLE_RATE),
                    )
                )
                trim_cursor += written_in_seg
                if idx + 1 < len(intervals):
                    wf_out.writeframes(spacer_bytes)
                    trim_cursor += SPACER_SAMPLES

    return TimestampMap(mappings), trim_cursor


def _encode_trimmed_audio(
    trimmed_wav: Path,
    work_dir: Path,
    *,
    audio_filter: str | None = POST_VAD_AUDIO_FILTER,
) -> Path:
    ffmpeg_bin = _find_ffmpeg()
    if ffmpeg_bin is None:
        return trimmed_wav

    adpcm_path = work_dir / "trimmed_adpcm.wav"
    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(trimmed_wav),
    ]
    if audio_filter:
        cmd.extend(["-af", audio_filter])
    cmd.extend(["-c:a", "adpcm_ima_wav", "-ac", "1", "-ar", str(SAMPLE_RATE), str(adpcm_path)])

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
    except subprocess.TimeoutExpired:
        adpcm_path.unlink(missing_ok=True)
        logger.warning("ADPCM encoding timed out; falling back to trimmed PCM WAV.")
        return trimmed_wav
    if proc.returncode == 0 and adpcm_path.is_file() and adpcm_path.stat().st_size > 0:
        trimmed_wav.unlink(missing_ok=True)
        return adpcm_path

    adpcm_path.unlink(missing_ok=True)
    logger.warning("ADPCM encoding unavailable; falling back to trimmed PCM WAV (%s)", proc.stderr.strip())
    return trimmed_wav


def process_audio_for_transcription(
    raw_path: Path,
    work_dir: Path,
    vad: FastEnergyVAD | SileroVADOnnx,
    *,
    max_duration_seconds: int,
    vad_threshold: float,
    vad_min_speech_ms: int,
    vad_min_silence_ms: int,
    vad_speech_pad_ms: int,
    on_decoded: Callable[[float], None] | None = None,
) -> ProcessedAudio:
    t0 = time.perf_counter()
    was_direct_pcm = _read_pcm16_16k_mono_wav_frames(raw_path) is not None
    norm_wav = work_dir / "norm_16k.wav"
    total_samples = normalize_to_wav16k(raw_path, norm_wav, max_duration_seconds)
    # direct 16k WAVs skip ffmpeg decode, so apply highpass post-VAD alongside dynaudnorm
    post_vad_filter = (
        f"{PRE_VAD_AUDIO_FILTER},{POST_VAD_AUDIO_FILTER}"
        if was_direct_pcm
        else POST_VAD_AUDIO_FILTER
    )
    t_decoded = time.perf_counter()
    decode_sec = round(t_decoded - t0, 3)

    orig_duration = round(total_samples / float(SAMPLE_RATE), 2)
    if on_decoded is not None:
        try:
            on_decoded(orig_duration)
        except Exception:
            pass

    try:
        if isinstance(vad, FastEnergyVAD):
            intervals, total_samples = detect_speech_intervals_fast(
                norm_wav,
                min_speech_ms=vad_min_speech_ms,
                min_silence_ms=vad_min_silence_ms,
                speech_pad_ms=vad_speech_pad_ms,
            )
            orig_duration = round(total_samples / float(SAMPLE_RATE), 2)
        else:
            intervals, total_samples = detect_speech_intervals(
                norm_wav,
                vad,
                threshold=vad_threshold,
                min_speech_ms=vad_min_speech_ms,
                min_silence_ms=vad_min_silence_ms,
                speech_pad_ms=vad_speech_pad_ms,
            )
            orig_duration = round(total_samples / float(SAMPLE_RATE), 2)

        t_vad_done = time.perf_counter()
        vad_sec = round(t_vad_done - t_decoded, 3)

        if not intervals:
            stats = AudioStats(
                original_duration_seconds=orig_duration,
                trimmed_duration_seconds=0.0,
                silence_removed_seconds=orig_duration,
                silence_removed_percent=100.0 if orig_duration > 0 else 0.0,
                speech_segments_count=0,
            )
            return ProcessedAudio(
                trimmed_path=None,
                no_speech=True,
                stats=stats,
                timestamp_map=TimestampMap([]),
                decode_seconds=decode_sec,
                vad_seconds=vad_sec,
                encode_seconds=0.0,
            )

        ffmpeg_bin = _find_ffmpeg()
        streamed_result: tuple[TimestampMap, int] | None = None
        adpcm_path = work_dir / "trimmed_adpcm.wav"

        if ffmpeg_bin is not None:
            streamed_result = _stream_trimmed_to_adpcm(
                norm_wav,
                adpcm_path,
                work_dir,
                intervals,
                total_samples,
                ffmpeg_bin,
                audio_filter=post_vad_filter,
            )

        if streamed_result is not None:
            ts_map, trimmed_samples = streamed_result
            trimmed_path = adpcm_path
            encode_sec = round(time.perf_counter() - t_vad_done, 3)
        else:
            trimmed_wav = work_dir / "trimmed.wav"
            ts_map, trimmed_samples = _build_trimmed_wav(
                norm_wav, trimmed_wav, intervals, total_samples
            )
            trimmed_path = _encode_trimmed_audio(
                trimmed_wav,
                work_dir,
                audio_filter=post_vad_filter,
            )
            encode_sec = round(time.perf_counter() - t_vad_done, 3)
    finally:
        norm_wav.unlink(missing_ok=True)

    trimmed_duration = round(trimmed_samples / float(SAMPLE_RATE), 2)
    removed_sec = round(max(0.0, orig_duration - trimmed_duration), 2)
    removed_pct = (
        round(min(100.0, max(0.0, (removed_sec / orig_duration) * 100.0)), 1)
        if orig_duration > 0
        else 0.0
    )

    stats = AudioStats(
        original_duration_seconds=orig_duration,
        trimmed_duration_seconds=trimmed_duration,
        silence_removed_seconds=removed_sec,
        silence_removed_percent=removed_pct,
        speech_segments_count=len(intervals),
    )
    return ProcessedAudio(
        trimmed_path=trimmed_path,
        no_speech=False,
        stats=stats,
        timestamp_map=ts_map,
        decode_seconds=decode_sec,
        vad_seconds=vad_sec,
        encode_seconds=encode_sec,
    )
