from __future__ import annotations

import importlib
import sys
import types
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from app.audio import (
    POST_VAD_AUDIO_FILTER,
    PRE_VAD_AUDIO_FILTER,
    SAMPLE_RATE,
    SPACER_SAMPLES,
    FastEnergyVAD,
    IntervalMapping,
    SileroVADOnnx,
    TimestampMap,
    _stream_trimmed_to_adpcm,
    probe_audio_duration_seconds,
    process_audio_for_transcription,
)
from app.config import DEFAULT_VAD_MODEL_PATH


def write_pcm16_wav(path: Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    pcm = np.clip(np.rint(samples * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


class StubVAD:
    """Deterministic frame-energy VAD stub for testing trimming and timestamp mapping."""

    def create_stream_state(self) -> dict[str, int]:
        return {"idx": 0}

    def score_chunk(self, chunk_512: np.ndarray, stream_state: dict[str, int]) -> float:
        stream_state["idx"] += 1
        rms = float(np.sqrt(np.mean(np.square(chunk_512))))
        return 0.92 if rms > 0.05 else 0.02


def test_pure_silence_returns_no_speech(tmp_path: Path) -> None:
    wav_path = tmp_path / "silence.wav"
    silence = np.zeros(SAMPLE_RATE * 4, dtype=np.float32)
    write_pcm16_wav(wav_path, silence)

    vad = SileroVADOnnx(DEFAULT_VAD_MODEL_PATH)
    work_dir = tmp_path / "work"
    work_dir.mkdir()

    result = process_audio_for_transcription(
        wav_path,
        work_dir,
        vad,
        max_duration_seconds=600,
        vad_threshold=0.5,
        vad_min_speech_ms=250,
        vad_min_silence_ms=400,
        vad_speech_pad_ms=250,
    )

    assert result.no_speech is True
    assert result.trimmed_path is None
    assert result.stats.original_duration_seconds == 4.0
    assert result.stats.trimmed_duration_seconds == 0.0
    assert result.stats.silence_removed_percent == 100.0
    assert result.stats.speech_segments_count == 0


def test_timestamp_map_accuracy_and_spacer_edges() -> None:
    ts_map = TimestampMap(
        [
            IntervalMapping(trim_start=0.0, trim_end=2.0, orig_start=2.0, orig_end=4.0),
            IntervalMapping(trim_start=2.2, trim_end=4.2, orig_start=14.0, orig_end=16.0),
        ]
    )

    segments = ts_map.map_segments(
        [
            {"start": 0.5, "end": 1.5, "text": "first part"},
            {"start": 2.5, "end": 3.8, "text": "second part"},
            {"start": 1.0, "end": 2.1, "text": "ends in spacer"},
            {"start": 2.1, "end": 3.0, "text": "starts in spacer"},
            {"start": 2.05, "end": 2.15, "text": "entirely in spacer"},
            {"start": -1.0, "end": 99.0, "text": "clamped"},
        ]
    )

    assert segments[0].start == 2.5 and segments[0].end == 3.5
    assert segments[1].start == 14.3 and segments[1].end == 15.6
    assert segments[2].start == 3.0 and segments[2].end == 4.0
    assert segments[3].start == 14.0 and segments[3].end == 14.8
    assert segments[4].end >= segments[4].start
    assert segments[5].start == 2.0 and segments[5].end == 16.0


def test_process_audio_trims_silence_and_maps_intervals(tmp_path: Path) -> None:
    total = SAMPLE_RATE * 18
    audio = np.zeros(total, dtype=np.float32)
    t1 = np.linspace(0, 2.0, SAMPLE_RATE * 2, endpoint=False, dtype=np.float32)
    audio[SAMPLE_RATE * 2 : SAMPLE_RATE * 4] = 0.4 * np.sin(2 * np.pi * 440 * t1)
    audio[SAMPLE_RATE * 14 : SAMPLE_RATE * 16] = 0.4 * np.sin(2 * np.pi * 330 * t1)

    wav_path = tmp_path / "lecture.wav"
    write_pcm16_wav(wav_path, audio)
    work_dir = tmp_path / "work"
    work_dir.mkdir()

    result = process_audio_for_transcription(
        wav_path,
        work_dir,
        StubVAD(),  # type: ignore[arg-type]
        max_duration_seconds=600,
        vad_threshold=0.5,
        vad_min_speech_ms=250,
        vad_min_silence_ms=400,
        vad_speech_pad_ms=0,
    )

    assert result.no_speech is False
    assert result.trimmed_path is not None and result.trimmed_path.is_file()
    assert not wav_path.exists()
    assert not (work_dir / "norm_16k.wav").exists()
    assert result.stats.speech_segments_count == 2
    assert result.stats.original_duration_seconds == 18.0
    assert result.stats.trimmed_duration_seconds < 6.0

    mapped = result.timestamp_map.map_segments(
        [
            {"start": 0.2, "end": 1.8, "text": "hello"},
            {"start": 2.4, "end": 4.0, "text": "world"},
        ]
    )
    assert 2.0 <= mapped[0].start <= 2.4
    assert 14.0 <= mapped[1].start <= 14.6


def test_silero_vad_onnx_loads_and_is_thread_safe() -> None:
    vad = SileroVADOnnx(DEFAULT_VAD_MODEL_PATH)
    silence = np.zeros(512, dtype=np.float32)
    tone = 0.3 * np.sin(2 * np.pi * 300 * np.arange(512, dtype=np.float32) / SAMPLE_RATE)

    def run_worker(worker_id: int) -> list[float]:
        state = vad.create_stream_state()
        probs = []
        for idx in range(10):
            frame = tone if (worker_id + idx) % 2 == 0 else silence
            p = vad.score_chunk(frame, state)
            assert 0.0 <= p <= 1.0
            probs.append(p)
        return probs

    with ThreadPoolExecutor(max_workers=4) as pool:
        outputs = list(pool.map(run_worker, range(4)))

    assert len(outputs) == 4
    assert outputs[0] == outputs[2]
    assert outputs[1] == outputs[3]


def test_fast_energy_vad_handles_silence_hum_bursts_and_continuous_speech(tmp_path: Path) -> None:
    fast_vad = FastEnergyVAD()

    # 1) Stationary 60 Hz AC hum + faint room hiss must return no_speech=True
    rng = np.random.default_rng(42)
    t_hum = np.arange(SAMPLE_RATE * 6, dtype=np.float32) / SAMPLE_RATE
    hum_only = 0.015 * np.sin(2 * np.pi * 60.0 * t_hum) + 0.002 * rng.standard_normal(
        len(t_hum), dtype=np.float32
    )
    hum_wav = tmp_path / "hum.wav"
    write_pcm16_wav(hum_wav, hum_only)
    hum_work = tmp_path / "hum_work"
    hum_work.mkdir()

    hum_res = process_audio_for_transcription(
        hum_wav,
        hum_work,
        fast_vad,
        max_duration_seconds=600,
        vad_threshold=0.5,
        vad_min_speech_ms=250,
        vad_min_silence_ms=400,
        vad_speech_pad_ms=250,
    )
    assert hum_res.no_speech is True
    assert hum_res.trimmed_path is None

    # 2) Speech bursts over classroom hum are trimmed and mapped accurately
    total = SAMPLE_RATE * 16
    t_all = np.arange(total, dtype=np.float32) / SAMPLE_RATE
    lecture = 0.004 * np.sin(2 * np.pi * 60.0 * t_all) + 0.001 * rng.standard_normal(
        total, dtype=np.float32
    )
    t_seg = np.arange(SAMPLE_RATE * 2, dtype=np.float32) / SAMPLE_RATE
    burst = 0.25 * np.sin(2 * np.pi * 500.0 * t_seg) + 0.12 * np.sin(2 * np.pi * 1200.0 * t_seg)
    lecture[SAMPLE_RATE * 2 : SAMPLE_RATE * 4] += burst
    lecture[SAMPLE_RATE * 11 : SAMPLE_RATE * 13] += burst

    lec_wav = tmp_path / "lec_fast.wav"
    write_pcm16_wav(lec_wav, lecture)
    lec_work = tmp_path / "lec_work"
    lec_work.mkdir()

    lec_res = process_audio_for_transcription(
        lec_wav,
        lec_work,
        fast_vad,
        max_duration_seconds=600,
        vad_threshold=0.5,
        vad_min_speech_ms=250,
        vad_min_silence_ms=400,
        vad_speech_pad_ms=200,
    )
    assert lec_res.no_speech is False
    assert lec_res.trimmed_path is not None and lec_res.trimmed_path.is_file()
    assert lec_res.stats.speech_segments_count == 2
    assert lec_res.stats.trimmed_duration_seconds < 6.5

    mapped = lec_res.timestamp_map.map_segments(
        [
            {"start": 0.25, "end": 1.8, "text": "part one"},
            {"start": 2.9, "end": 4.2, "text": "part two"},
        ]
    )
    assert 1.8 <= mapped[0].start <= 2.3
    assert 10.8 <= mapped[1].start <= 11.7

    # 3) 100% continuous non-stop speech (with amplitude modulation) is preserved without clipping
    t_cont = np.arange(SAMPLE_RATE * 5, dtype=np.float32) / SAMPLE_RATE
    env = 0.15 + 0.10 * np.sin(2 * np.pi * 3.5 * t_cont)
    cont_speech = env * np.sin(2 * np.pi * 650.0 * t_cont)
    cont_wav = tmp_path / "cont.wav"
    write_pcm16_wav(cont_wav, cont_speech)
    cont_work = tmp_path / "cont_work"
    cont_work.mkdir()

    cont_res = process_audio_for_transcription(
        cont_wav,
        cont_work,
        fast_vad,
        max_duration_seconds=600,
        vad_threshold=0.5,
        vad_min_speech_ms=250,
        vad_min_silence_ms=400,
        vad_speech_pad_ms=250,
    )
    assert cont_res.no_speech is False
    assert cont_res.stats.trimmed_duration_seconds >= 4.8


def test_stream_trimmed_to_adpcm_success_and_broken_pipe_fallback(tmp_path: Path) -> None:
    total = SAMPLE_RATE * 6
    t = np.arange(total, dtype=np.float32) / SAMPLE_RATE
    audio = 0.2 * np.sin(2 * np.pi * 440.0 * t)
    src_wav = tmp_path / "src.wav"
    write_pcm16_wav(src_wav, audio)

    work_dir = tmp_path / "work"
    work_dir.mkdir()
    adpcm_path = work_dir / "trimmed_adpcm.wav"

    fake_ffmpeg = tmp_path / "fake_ffmpeg"
    fake_ffmpeg.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "data = sys.stdin.buffer.read()\n"
        "out_path = sys.argv[-1]\n"
        "with open(out_path, 'wb') as f:\n"
        "    f.write(b'RIFF' + str(len(data)).encode('ascii'))\n",
        encoding="utf-8",
    )
    fake_ffmpeg.chmod(0o755)

    intervals = [(SAMPLE_RATE * 1, SAMPLE_RATE * 2), (SAMPLE_RATE * 4, SAMPLE_RATE * 5)]
    res = _stream_trimmed_to_adpcm(
        src_wav,
        adpcm_path,
        work_dir,
        intervals,
        total,
        str(fake_ffmpeg),
    )
    assert res is not None
    ts_map, trimmed_samples = res
    expected_samples = SAMPLE_RATE * 2 + SPACER_SAMPLES
    assert trimmed_samples == expected_samples
    assert adpcm_path.read_bytes() == f"RIFF{expected_samples * 2}".encode("ascii")
    assert not (work_dir / "ffmpeg_adpcm.err").exists()
    mapped = ts_map.map_segments([{"start": 1.5, "end": 2.1, "text": "test"}])
    assert mapped[0].start == 4.3

    # Verify early failure / broken pipe cleans up and returns None
    failing_ffmpeg = tmp_path / "fail_ffmpeg"
    failing_ffmpeg.write_text(
        "#!/usr/bin/env python3\nimport sys\nsys.stderr.write('no adpcm_ima_wav\\n')\nsys.exit(1)\n",
        encoding="utf-8",
    )
    failing_ffmpeg.chmod(0o755)

    adpcm_fail = work_dir / "fail_adpcm.wav"
    res_fail = _stream_trimmed_to_adpcm(
        src_wav,
        adpcm_fail,
        work_dir,
        intervals,
        total,
        str(failing_ffmpeg),
    )
    assert res_fail is None
    assert not adpcm_fail.exists()
    assert not (work_dir / "ffmpeg_adpcm.err").exists()


def test_fast_energy_vad_detects_sparse_speech_in_long_silence(tmp_path: Path) -> None:
    # 1.0s of speech inside 200s of total silence (~0.5% duty cycle, well under 1%)
    total = SAMPLE_RATE * 200
    audio = np.zeros(total, dtype=np.float32)
    t_seg = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
    audio[SAMPLE_RATE * 100 : SAMPLE_RATE * 101] = 0.25 * np.sin(2 * np.pi * 500.0 * t_seg)

    wav_path = tmp_path / "sparse.wav"
    write_pcm16_wav(wav_path, audio)
    work_dir = tmp_path / "sparse_work"
    work_dir.mkdir()

    res = process_audio_for_transcription(
        wav_path,
        work_dir,
        FastEnergyVAD(),
        max_duration_seconds=600,
        vad_threshold=0.5,
        vad_min_speech_ms=250,
        vad_min_silence_ms=400,
        vad_speech_pad_ms=200,
    )
    assert res.no_speech is False
    assert res.stats.speech_segments_count == 1
    assert res.stats.trimmed_duration_seconds < 3.0
    mapped = res.timestamp_map.map_segments([{"start": 0.2, "end": 1.0, "text": "brief phrase"}])
    assert 99.5 <= mapped[0].start <= 100.5


def test_ffmpeg_audio_filters_pre_and_post_vad(tmp_path: Path, monkeypatch) -> None:
    log_path = tmp_path / "ffmpeg_calls.log"
    fake_ffmpeg = tmp_path / "fake_ffmpeg.py"
    fake_ffmpeg.write_text(
        "#!/usr/bin/env python3\n"
        "import math, os, struct, sys, wave\n"
        "args = sys.argv[1:]\n"
        "with open(os.environ['FFMPEG_LOG_FILE'], 'a', encoding='utf-8') as logf:\n"
        "    logf.write(' '.join(args) + '\\n')\n"
        "out_path = args[-1]\n"
        "if 'pcm_s16le' in args:\n"
        "    sr = 16000\n"
        "    frames = bytearray()\n"
        "    for i in range(sr * 4):\n"
        "        sample = int(8000 * math.sin(2 * math.pi * 500 * i / sr)) if sr <= i < sr * 3 else 0\n"
        "        frames.extend(struct.pack('<h', sample))\n"
        "    with wave.open(out_path, 'wb') as wf:\n"
        "        wf.setnchannels(1)\n"
        "        wf.setsampwidth(2)\n"
        "        wf.setframerate(sr)\n"
        "        wf.writeframes(bytes(frames))\n"
        "else:\n"
        "    sys.stdin.buffer.read()\n"
        "    with open(out_path, 'wb') as out:\n"
        "        out.write(b'RIFF_ADPCM')\n",
        encoding="utf-8",
    )
    fake_ffmpeg.chmod(0o755)
    monkeypatch.setenv("FFMPEG_LOG_FILE", str(log_path))
    monkeypatch.setattr("app.audio._find_ffmpeg", lambda: str(fake_ffmpeg))

    # Case A: compressed input runs ffmpeg decode (highpass) then ADPCM encode (dynaudnorm)
    mp3_path = tmp_path / "lecture.mp3"
    mp3_path.write_bytes(b"fake-mp3-bytes")
    work_a = tmp_path / "work_a"
    work_a.mkdir()
    res_a = process_audio_for_transcription(
        mp3_path,
        work_a,
        FastEnergyVAD(),
        max_duration_seconds=600,
        vad_threshold=0.5,
        vad_min_speech_ms=250,
        vad_min_silence_ms=400,
        vad_speech_pad_ms=200,
    )
    assert res_a.no_speech is False

    calls_a = log_path.read_text(encoding="utf-8").splitlines()
    assert len(calls_a) == 2
    assert f"-af {PRE_VAD_AUDIO_FILTER}" in calls_a[0]
    assert "dynaudnorm" not in calls_a[0]
    assert f"-af {POST_VAD_AUDIO_FILTER}" in calls_a[1]
    assert "highpass" not in calls_a[1]

    # Case B: direct 16 kHz PCM16 WAV skips decode, so both filters run post-VAD
    log_path.unlink()
    total = SAMPLE_RATE * 4
    pcm_audio = np.zeros(total, dtype=np.float32)
    t_seg = np.arange(SAMPLE_RATE * 2, dtype=np.float32) / SAMPLE_RATE
    pcm_audio[SAMPLE_RATE : SAMPLE_RATE * 3] = 0.25 * np.sin(2 * np.pi * 500.0 * t_seg)
    wav_path = tmp_path / "direct_16k.wav"
    write_pcm16_wav(wav_path, pcm_audio)
    work_b = tmp_path / "work_b"
    work_b.mkdir()
    res_b = process_audio_for_transcription(
        wav_path,
        work_b,
        FastEnergyVAD(),
        max_duration_seconds=600,
        vad_threshold=0.5,
        vad_min_speech_ms=250,
        vad_min_silence_ms=400,
        vad_speech_pad_ms=200,
    )
    assert res_b.no_speech is False

    calls_b = log_path.read_text(encoding="utf-8").splitlines()
    assert len(calls_b) == 1
    assert f"-af {PRE_VAD_AUDIO_FILTER},{POST_VAD_AUDIO_FILTER}" in calls_b[0]


def _load_qwen_app(monkeypatch):
    class _FakeImage:
        def apt_install(self, *args, **kwargs):
            return self

        def pip_install(self, *args, **kwargs):
            return self

        def env(self, *args, **kwargs):
            return self

        def run_function(self, *args, **kwargs):
            return self

    class _FakeApp:
        def __init__(self, name: str) -> None:
            self.name = name

        def cls(self, *args, **kwargs):
            return lambda fn: fn

    fake_modal = types.ModuleType("modal")
    fake_modal.Image = types.SimpleNamespace(from_registry=lambda *a, **kw: _FakeImage())  # type: ignore[attr-defined]
    fake_modal.App = _FakeApp  # type: ignore[attr-defined]
    fake_modal.concurrent = lambda *a, **kw: (lambda fn: fn)  # type: ignore[attr-defined]
    fake_modal.enter = lambda *a, **kw: (lambda fn: fn)  # type: ignore[attr-defined]
    fake_modal.exit = lambda *a, **kw: (lambda fn: fn)  # type: ignore[attr-defined]
    fake_modal.fastapi_endpoint = lambda *a, **kw: (lambda fn: fn)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    sys.modules.pop("qwen_asr_app", None)
    return importlib.import_module("qwen_asr_app")


def test_qwen_asr_language_sentence_segments_and_ssrf_validation(monkeypatch) -> None:
    qwen_app = _load_qwen_app(monkeypatch)

    assert qwen_app._normalize_language("ko") == "Korean"
    assert qwen_app._normalize_language("Korean") == "Korean"
    assert qwen_app._normalize_language("auto") is None
    assert qwen_app._normalize_language("mn") is None

    chunk_text = "자 오늘은 virtual memory 구조에 대해서 살펴보겠습니다. 먼저 page table이 중요합니다."
    segs = qwen_app._segment_chunk_text(chunk_text, chunk_start=30.0, chunk_end=60.0)
    assert len(segs) == 2
    assert segs[0]["text"] == "자 오늘은 virtual memory 구조에 대해서 살펴보겠습니다."
    assert segs[1]["text"] == "먼저 page table이 중요합니다."
    assert segs[0]["start"] == 30.0
    assert segs[0]["end"] == segs[1]["start"]
    assert segs[-1]["end"] == 60.0
    assert 30.0 < segs[0]["end"] < 60.0

    # Single unpunctuated chunk spans [chunk_start, chunk_end]; empty returns []
    assert qwen_app._segment_chunk_text("짧은 테스트", 10.0, 12.5) == [
        {"start": 10.0, "end": 12.5, "text": "짧은 테스트"}
    ]
    assert qwen_app._segment_chunk_text("   ", 0.0, 5.0) == []

    # SSRF validation blocks loopback, mapped IPv6 metadata, 0.0.0.0, .internal, and non-http schemes
    parsed = qwen_app._validate_remote_url("https://acct.r2.cloudflarestorage.com/audio.wav")
    assert parsed.hostname == "acct.r2.cloudflarestorage.com"
    for bad_url in (
        "http://127.0.0.1/a.wav",
        "https://[::ffff:169.254.169.254]/latest",
        "http://0.0.0.0/a.wav",
        "https://worker.internal/a.wav",
        "file:///etc/passwd",
    ):
        with pytest.raises(ValueError):
            qwen_app._validate_remote_url(bad_url)


def test_qwen_asr_download_hardening(tmp_path: Path, monkeypatch) -> None:
    import socket

    qwen_app = _load_qwen_app(monkeypatch)
    monkeypatch.setattr(qwen_app.time, "sleep", lambda _s: None)

    dns_calls = 0

    def fake_getaddrinfo(host, port, *_args, **_kwargs):
        nonlocal dns_calls
        dns_calls += 1
        if host == "evil.example.com":
            return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("10.0.0.5", 443))]
        return [
            (socket.AF_INET6, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("2606:4700::1", 443, 0, 0)),
            (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("104.16.0.2", 443)),
            (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("104.16.0.2", 443)),
            (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("104.16.0.1", 443)),
        ]

    monkeypatch.setattr(qwen_app.socket, "getaddrinfo", fake_getaddrinfo)

    parsed, addrs = qwen_app._resolve_and_validate_url(
        "https://acct.r2.cloudflarestorage.com/audio.wav?X-Amz-Signature=abc",
        resolve_dns=True,
    )
    assert parsed.hostname == "acct.r2.cloudflarestorage.com"
    assert [a[4][0] for a in addrs] == ["104.16.0.2", "104.16.0.1", "2606:4700::1"]
    with pytest.raises(ValueError, match="disallowed IP"):
        qwen_app._resolve_and_validate_url("https://evil.example.com/a.wav", resolve_dns=True)

    seen_first_ips: list[str] = []
    outcomes: list[object] = []

    class _FakeResp:
        def __init__(self, status: int, body: bytes = b"", headers: dict[str, str] | None = None) -> None:
            self.status = status
            self._body = body
            self._offset = 0
            self._headers = {k.lower(): v for k, v in (headers or {}).items()}

        def getheader(self, name: str, default: str | None = None) -> str | None:
            return self._headers.get(name.lower(), default)

        def read(self, n: int = -1) -> bytes:
            if n < 0:
                chunk = self._body[self._offset :]
                self._offset = len(self._body)
                return chunk
            chunk = self._body[self._offset : self._offset + n]
            self._offset += len(chunk)
            return chunk

    class _FakeHTTPSConn:
        def __init__(self, host, port=None, *, timeout=5.0, pinned_addrs=()):
            self.host = host
            self.port = port
            self.sock = None
            self._pinned_addrs = list(pinned_addrs)

        def connect(self) -> None:
            seen_first_ips.append(self._pinned_addrs[0][4][0])
            outcome = outcomes[0]
            if isinstance(outcome, BaseException):
                outcomes.pop(0)
                raise outcome

        def request(self, method: str, target: str, headers=None) -> None:
            assert method == "GET"
            assert "X-Amz-Signature=abc" in target

        def getresponse(self):
            outcome = outcomes.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

        def close(self) -> None:
            pass

    monkeypatch.setattr(qwen_app, "_PinnedHTTPSConnection", _FakeHTTPSConn)

    out_path = tmp_path / "dl.wav"
    url = "https://acct.r2.cloudflarestorage.com/audio.wav?X-Amz-Signature=abc"

    # 1) Single-DNS happy path
    dns_calls = 0
    seen_first_ips.clear()
    outcomes[:] = [_FakeResp(200, b"RIFFpayload", {"Content-Length": "11"})]
    size, dl_sec, ttfb_sec, read_sec, attempts = qwen_app._download_audio_file(url, str(out_path))
    assert dns_calls == 1
    assert size == 11
    assert attempts == 1
    assert dl_sec >= 0.0 and ttfb_sec >= 0.0 and read_sec >= 0.0
    assert out_path.read_bytes() == b"RIFFpayload"

    # 2) Retries TimeoutError -> 503 -> 200 while rotating IPv4 first and keeping 1 DNS lookup
    dns_calls = 0
    seen_first_ips.clear()
    outcomes[:] = [
        TimeoutError("connect stall"),
        _FakeResp(503),
        _FakeResp(200, b"ok-audio", {"Content-Length": "8"}),
    ]
    size, _, _, _, attempts = qwen_app._download_audio_file(url, str(out_path))
    assert dns_calls == 1
    assert size == 8
    assert attempts == 3
    assert seen_first_ips == ["104.16.0.2", "104.16.0.1", "104.16.0.2"]

    # 3) Non-retryable 403, oversized body, and SSRF redirect fail immediately in 1 attempt
    seen_first_ips.clear()
    outcomes[:] = [_FakeResp(403)]
    with pytest.raises(RuntimeError, match="HTTP 403"):
        qwen_app._download_audio_file(url, str(out_path))
    assert len(seen_first_ips) == 1

    seen_first_ips.clear()
    outcomes[:] = [_FakeResp(200, b"x" * 100, {"Content-Length": str(qwen_app._MAX_DOWNLOAD_BYTES + 1)})]
    with pytest.raises(ValueError, match="maximum size limit"):
        qwen_app._download_audio_file(url, str(out_path))
    assert len(seen_first_ips) == 1

    seen_first_ips.clear()
    outcomes[:] = [_FakeResp(302, b"", {"Location": "http://127.0.0.1/secret.wav"})]
    with pytest.raises(ValueError, match="disallowed"):
        qwen_app._download_audio_file(url, str(out_path))
    assert len(seen_first_ips) == 1


def test_probe_audio_duration_seconds_direct_wav_and_ffprobe(tmp_path: Path, monkeypatch) -> None:
    wav_path = tmp_path / "direct.wav"
    write_pcm16_wav(wav_path, np.zeros(SAMPLE_RATE * 3, dtype=np.float32))
    assert probe_audio_duration_seconds(wav_path) == (3.0, True)

    fake_mp3 = tmp_path / "lecture.mp3"
    fake_mp3.write_bytes(b"ID3")

    fake_ffprobe = tmp_path / "fake_ffprobe"
    fake_ffprobe.write_text("#!/usr/bin/env python3\nprint('3874.61')\n", encoding="utf-8")
    fake_ffprobe.chmod(0o755)
    monkeypatch.setattr("app.audio._find_ffprobe", lambda: str(fake_ffprobe))
    assert probe_audio_duration_seconds(fake_mp3) == (3874.61, False)

    fake_na = tmp_path / "fake_ffprobe_na"
    fake_na.write_text("#!/usr/bin/env python3\nprint('N/A')\n", encoding="utf-8")
    fake_na.chmod(0o755)
    monkeypatch.setattr("app.audio._find_ffprobe", lambda: str(fake_na))
    assert probe_audio_duration_seconds(fake_mp3) is None

    monkeypatch.setattr("app.audio._find_ffprobe", lambda: None)
    assert probe_audio_duration_seconds(fake_mp3) is None
