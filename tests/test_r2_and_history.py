from __future__ import annotations

import time
import wave
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.audio import SAMPLE_RATE
from app.auth import CSRF_HEADER_VALUE
from app.config import Settings
from app.history import TestHistoryStore
from app.main import create_app
from app.schemas import AudioStats, TranscribeResponse
from app.storage import R2AudioStorage, StorageConfigurationError, redact_url_secrets
from app.transcriber import RawTranscriptionResult, TranscriberProvider, TranscriptionOrchestrator


class FakeBotoS3Client:
    """In-memory boto3-compatible S3 stub verifying R2 calls, Expires, presign, and sweep."""

    def __init__(self) -> None:
        self.objects: dict[str, dict[str, object]] = {}
        self.put_calls: list[dict[str, object]] = []
        self.presign_calls: list[dict[str, object]] = []
        self.deleted_keys: list[str] = []

    def put_object(self, **kwargs) -> dict[str, object]:
        key = kwargs["Key"]
        body_stream = kwargs["Body"]
        raw = body_stream.read()
        self.put_calls.append(kwargs)
        self.objects[key] = {
            "Key": key,
            "Body": raw,
            "LastModified": datetime.now(timezone.utc),
            "Expires": kwargs.get("Expires"),
            "Metadata": kwargs.get("Metadata", {}),
        }
        return {"ETag": '"fake"'}

    def generate_presigned_url(self, ClientMethod: str, Params: dict[str, str], ExpiresIn: int) -> str:
        self.presign_calls.append(
            {"ClientMethod": ClientMethod, "Params": Params, "ExpiresIn": ExpiresIn}
        )
        return (
            f"https://acct.r2.cloudflarestorage.com/{Params['Bucket']}/{Params['Key']}"
            f"?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Expires={ExpiresIn}&X-Amz-Signature=secret"
        )

    def delete_object(self, Bucket: str, Key: str) -> dict[str, object]:
        self.objects.pop(Key, None)
        self.deleted_keys.append(Key)
        return {}

    def list_objects_v2(self, Bucket: str, Prefix: str, ContinuationToken: str | None = None) -> dict[str, object]:
        matching = [
            {"Key": k, "LastModified": v["LastModified"]}
            for k, v in sorted(self.objects.items())
            if k.startswith(Prefix)
        ]
        # Paginate with page size 1 to exercise ContinuationToken logic
        idx = int(ContinuationToken) if ContinuationToken is not None else 0
        page = matching[idx : idx + 1]
        is_truncated = idx + 1 < len(matching)
        resp: dict[str, object] = {"Contents": page, "IsTruncated": is_truncated}
        if is_truncated:
            resp["NextContinuationToken"] = str(idx + 1)
        return resp

    def delete_objects(self, Bucket: str, Delete: dict[str, object]) -> dict[str, object]:
        for entry in Delete.get("Objects", []):  # type: ignore[union-attr]
            key = entry["Key"]
            self.objects.pop(key, None)
            self.deleted_keys.append(key)
        return {}


def _make_speech_wav_bytes() -> bytes:
    total = SAMPLE_RATE * 2
    t = np.linspace(0, 1.0, SAMPLE_RATE, endpoint=False, dtype=np.float32)
    audio = np.zeros(total, dtype=np.float32)
    audio[SAMPLE_RATE // 2 : SAMPLE_RATE // 2 + SAMPLE_RATE] = 0.4 * np.sin(2 * np.pi * 400 * t)
    pcm = np.clip(np.rint(audio * 32767.0), -32768, 32767).astype("<i2")
    buf = BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class _VADStub:
    def create_stream_state(self) -> dict[str, int]:
        return {}

    def score_chunk(self, chunk_512: np.ndarray, _state: dict[str, int]) -> float:
        return 0.9 if float(np.sqrt(np.mean(np.square(chunk_512)))) > 0.05 else 0.01


def _sample_response(full_text: str = "hello") -> TranscribeResponse:
    return TranscribeResponse(
        summary_language="English",
        full_text=full_text,
        audio_stats=AudioStats(
            original_duration_seconds=2.0,
            trimmed_duration_seconds=1.0,
            silence_removed_seconds=1.0,
            silence_removed_percent=50.0,
            speech_segments_count=1,
        ),
        audio_deleted=True,
        r2_deleted=True,
        provider="mock",
    )


def test_redact_url_secrets_strips_presigned_query() -> None:
    msg = (
        "Failed fetching https://acct.r2.cloudflarestorage.com/b/k.ogg"
        "?X-Amz-Algorithm=AWS4&X-Amz-Signature=topsecret123 from server"
    )
    redacted = redact_url_secrets(msg)
    assert "topsecret123" not in redacted
    assert "https://acct.r2.cloudflarestorage.com/b/k.ogg?[REDACTED]" in redacted


@pytest.mark.asyncio
async def test_r2_storage_upload_presign_delete_and_sweep(tmp_path: Path) -> None:
    settings = Settings(
        r2_account_id="acct123",
        r2_access_key_id="key123",
        r2_secret_access_key="sec123",
        r2_bucket_name="preplit-temp",
        r2_key_prefix="/custom-prefix",
        r2_object_ttl_seconds=3600,
    )
    assert settings.r2_key_prefix == "custom-prefix/"
    assert settings.effective_r2_endpoint_url == "https://acct123.r2.cloudflarestorage.com"

    fake_boto = FakeBotoS3Client()
    storage = R2AudioStorage(settings, client=fake_boto)

    audio_file = tmp_path / "trimmed.ogg"
    audio_file.write_bytes(b"OggS-fake-audio")

    uploaded = await storage.upload_and_presign(audio_file)
    assert uploaded.key.startswith("custom-prefix/")
    assert uploaded.key.endswith(".ogg")
    assert "X-Amz-Expires=3600" in uploaded.presigned_url
    assert fake_boto.put_calls[0]["ContentType"] == "audio/ogg"
    assert "expires-at" in fake_boto.put_calls[0]["Metadata"]

    # Create an expired object (65 min old) and a fresh object (10 min old)
    now = datetime.now(timezone.utc)
    fake_boto.objects["custom-prefix/old1.ogg"] = {
        "Key": "custom-prefix/old1.ogg",
        "LastModified": now - timedelta(minutes=65),
    }
    fake_boto.objects["custom-prefix/fresh1.ogg"] = {
        "Key": "custom-prefix/fresh1.ogg",
        "LastModified": now - timedelta(minutes=10),
    }
    fake_boto.objects["unrelated/keep.ogg"] = {
        "Key": "unrelated/keep.ogg",
        "LastModified": now - timedelta(hours=10),
    }

    swept = await storage.sweep_expired_objects()
    assert swept == 1
    assert "custom-prefix/old1.ogg" not in fake_boto.objects
    assert "custom-prefix/fresh1.ogg" in fake_boto.objects
    assert "unrelated/keep.ogg" in fake_boto.objects

    deleted = await storage.delete_object(uploaded.key)
    assert deleted is True
    assert uploaded.key not in fake_boto.objects


@pytest.mark.asyncio
async def test_r2_storage_unconfigured_raises_503_error(tmp_path: Path) -> None:
    storage = R2AudioStorage(Settings())
    assert storage.is_configured is False
    dummy = tmp_path / "a.ogg"
    dummy.write_bytes(b"123")
    with pytest.raises(StorageConfigurationError):
        await storage.upload_and_presign(dummy)


def test_test_history_store_ttl_and_bound() -> None:
    store = TestHistoryStore(ttl_seconds=60, max_items=2)
    r1 = store.add("a.wav", _sample_response("first"))
    r2 = store.add("b.wav", _sample_response("second"))
    r3 = store.add("c.wav", _sample_response("third"))

    items = store.list_recent()
    assert [i.filename for i in items] == ["c.wav", "b.wav"]
    assert r1.id not in [i.id for i in items]

    # Expire r2 manually
    store._items[r2.id].created_at -= 120
    items_after = store.list_recent()
    assert [i.id for i in items_after] == [r3.id]


def test_history_saved_only_for_test_ui_sessions_and_csrf_protected(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("TMPDIR", str(tmp_path))

    class HealthyProvider(TranscriberProvider):
        name = "mock:modal"

        async def transcribe(
            self,
            audio_url: str,
            *,
            audio_path: Path | None = None,
            course_keywords: str | None = None,
            language_mode: str = "auto",
        ) -> RawTranscriptionResult:
            return RawTranscriptionResult(
                segments=[{"start": 0.0, "end": 0.8, "text": "Session test run."}],
                text="Session test run.",
                provider=self.name,
            )

    settings = Settings(
        enable_test_ui=True,
        internal_api_key="prod-api-key",
        test_username="admin",
        test_password="pw",
        session_secret="s" * 64,
    )
    r2_settings = Settings(
        r2_account_id="acct",
        r2_access_key_id="k",
        r2_secret_access_key="s",
        r2_bucket_name="bucket",
    )
    app = create_app(settings)

    with TestClient(app) as client:
        fake_boto = FakeBotoS3Client()
        app.state.vad = _VADStub()
        app.state.storage = R2AudioStorage(r2_settings, client=fake_boto)
        app.state.orchestrator = TranscriptionOrchestrator(providers=[HealthyProvider()])

        # Unauthenticated history access denied
        assert client.get("/api/test-history").status_code == 401

        # API-key call must NOT store anything in Test UI temporary history
        api_resp = client.post(
            "/api/transcribe",
            headers={"X-API-Key": "prod-api-key"},
            data={"skip_summary": "true"},
            files={"file": ("prod.wav", _make_speech_wav_bytes(), "audio/wav")},
        )
        assert api_resp.status_code == 200
        assert app.state.test_history.list_recent() == []

        # Log into Test UI
        login = client.post("/api/auth/login", json={"username": "admin", "password": "pw"})
        assert login.status_code == 200

        # Cookie-session call DOES store temporary run in history
        ui_resp = client.post(
            "/api/transcribe",
            headers={"X-Requested-With": CSRF_HEADER_VALUE},
            data={"skip_summary": "true"},
            files={"file": ("lecture.wav", _make_speech_wav_bytes(), "audio/wav")},
        )
        assert ui_resp.status_code == 200

        hist = client.get("/api/test-history")
        assert hist.status_code == 200
        items = hist.json()["items"]
        assert len(items) == 1
        assert items[0]["filename"] == "lecture.wav"

        # DELETE /api/test-history requires CSRF header
        assert client.delete("/api/test-history").status_code == 403
        assert (
            client.delete(
                "/api/test-history",
                headers={"X-Requested-With": CSRF_HEADER_VALUE},
            ).status_code
            == 200
        )
        assert client.get("/api/test-history").json()["items"] == []


def test_async_job_submit_poll_owner_isolation_and_consume(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("TMPDIR", str(tmp_path))

    class HealthyProvider(TranscriberProvider):
        name = "mock:modal"

        async def transcribe(
            self,
            audio_url: str,
            *,
            audio_path: Path | None = None,
            course_keywords: str | None = None,
            language_mode: str = "auto",
        ) -> RawTranscriptionResult:
            return RawTranscriptionResult(
                segments=[{"start": 0.0, "end": 0.9, "text": "Async job result."}],
                text="Async job result.",
                processing_sec=12.3,
                estimated_cost_usd=0.0046,
                provider=self.name,
            )

    settings = Settings(
        enable_test_ui=True,
        internal_api_key="prod-api-key",
        test_username="admin",
        test_password="pw",
        session_secret="s" * 64,
    )
    r2_settings = Settings(
        r2_account_id="acct",
        r2_access_key_id="k",
        r2_secret_access_key="s",
        r2_bucket_name="bucket",
    )
    app = create_app(settings)

    with TestClient(app) as client:
        fake_boto = FakeBotoS3Client()
        app.state.vad = _VADStub()
        app.state.storage = R2AudioStorage(r2_settings, client=fake_boto)
        app.state.orchestrator = TranscriptionOrchestrator(providers=[HealthyProvider()])

        # Log in to get a session cookie too (to verify owner isolation)
        assert client.post("/api/auth/login", json={"username": "admin", "password": "pw"}).status_code == 200

        start = client.post(
            "/api/transcribe/jobs",
            headers={"X-API-Key": "prod-key-wrong"},
            files={"file": ("lecture.wav", _make_speech_wav_bytes(), "audio/wav")},
        )
        assert start.status_code == 401

        start_ok = client.post(
            "/api/transcribe/jobs",
            headers={"X-API-Key": "prod-api-key"},
            data={"skip_summary": "true", "course_keywords": "pointer"},
            files={"file": ("lecture.wav", _make_speech_wav_bytes(), "audio/wav")},
        )
        assert start_ok.status_code == 202
        job_id = start_ok.json()["job_id"]

        # Cookie session owner must NOT be able to view API-key owner's job
        cross_owner = client.get(f"/api/transcribe/jobs/{job_id}")
        assert cross_owner.status_code == 404

        # Poll with matching API key until completed
        job_payload = None
        for _ in range(50):
            poll = client.get(
                f"/api/transcribe/jobs/{job_id}",
                headers={"X-API-Key": "prod-api-key"},
            )
            assert poll.status_code == 200
            data = poll.json()
            if data["status"] == "completed":
                job_payload = data
                break
            time.sleep(0.02)

        assert job_payload is not None
        assert job_payload["result"]["full_text"] == "Async job result."
        assert job_payload["result"]["audio_deleted"] is True
        assert job_payload["result"]["r2_deleted"] is True
        assert not fake_boto.objects
        assert app.state.test_history.list_recent() == []

        # Poll with consume=true pops completed job from memory
        consumed = client.get(
            f"/api/transcribe/jobs/{job_id}?consume=true",
            headers={"X-API-Key": "prod-api-key"},
        )
        assert consumed.status_code == 200
        assert (
            client.get(
                f"/api/transcribe/jobs/{job_id}",
                headers={"X-API-Key": "prod-api-key"},
            ).status_code
            == 404
        )
