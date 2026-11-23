from __future__ import annotations

import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from app.audio import (
    SAMPLE_RATE,
    SPACER_SAMPLES,
    FastEnergyVAD,
    IntervalMapping,
    SileroVADOnnx,
    TimestampMap,
    _stream_trimmed_to_adpcm,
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
