from __future__ import annotations

import time
import wave
from io import BytesIO

import numpy as np
from fastapi.testclient import TestClient

from app.auth import (
    CSRF_HEADER_VALUE,
    SESSION_COOKIE_NAME,
    create_session_token,
    get_client_ip,
)
from app.config import Settings
from app.main import create_app


def make_silent_wav_bytes(seconds: float = 1.0) -> bytes:
    buf = BytesIO()
    samples = np.zeros(int(16000 * seconds), dtype="<i2")
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def make_settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "enable_test_ui": True,
        "internal_api_key": "internal-secret-key",
        "test_username": "admin",
        "test_password": "super-secret-password",
        "session_secret": "a" * 64,
        "trust_proxy_headers": True,
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


def test_security_headers_and_health() -> None:
    app = create_app(make_settings())
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok", "vad_loaded": True, "r2_configured": False}
        assert resp.headers.get("X-Frame-Options") == "DENY"
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"
        assert resp.headers.get("Permissions-Policy") == "camera=(), geolocation=(), microphone=(self)"
        assert "default-src 'self'" in resp.headers.get("Content-Security-Policy", "")


def test_unauthenticated_and_empty_api_key_rejected() -> None:
    wav_bytes = make_silent_wav_bytes()

    app = create_app(make_settings(internal_api_key=""))
    with TestClient(app) as client:
        resp_no_auth = client.post(
            "/api/transcribe",
            files={"file": ("clip.wav", wav_bytes, "audio/wav")},
        )
        assert resp_no_auth.status_code == 401

        resp_empty_key = client.post(
            "/api/transcribe",
            headers={"X-API-Key": ""},
            files={"file": ("clip.wav", wav_bytes, "audio/wav")},
        )
        assert resp_empty_key.status_code == 401


def test_api_key_and_bearer_bypass_csrf() -> None:
    wav_bytes = make_silent_wav_bytes()
    app = create_app(make_settings(internal_api_key="node-backend-secret"))

    with TestClient(app) as client:
        resp_key = client.post(
            "/api/transcribe",
            headers={"X-API-Key": "node-backend-secret"},
            files={"file": ("clip.wav", wav_bytes, "audio/wav")},
        )
        assert resp_key.status_code == 200
        assert resp_key.json()["no_speech_detected"] is True

        resp_bearer = client.post(
            "/api/transcribe",
            headers={"Authorization": "Bearer node-backend-secret"},
            files={"file": ("clip.wav", wav_bytes, "audio/wav")},
        )
        assert resp_bearer.status_code == 200

        resp_bad = client.post(
            "/api/transcribe",
            headers={"X-API-Key": "wrong"},
            files={"file": ("clip.wav", wav_bytes, "audio/wav")},
        )
        assert resp_bad.status_code == 401


def test_login_session_csrf_and_tampering() -> None:
    wav_bytes = make_silent_wav_bytes()
    settings = make_settings()
    app = create_app(settings)

    with TestClient(app) as client:
        unauth_sess = client.get("/api/auth/session")
        assert unauth_sess.status_code == 200
        assert unauth_sess.json()["authenticated"] is False
        assert unauth_sess.json()["openrouter_model"] is None

        bad_login = client.post(
            "/api/auth/login",
            json={"username": "admin", "password": "wrong-password"},
        )
        assert bad_login.status_code == 401

        ok_login = client.post(
            "/api/auth/login",
            json={"username": "admin", "password": "super-secret-password"},
        )
        assert ok_login.status_code == 200
        assert ok_login.json()["openrouter_model"] == settings.openrouter_model
        assert SESSION_COOKIE_NAME in client.cookies

        sess = client.get("/api/auth/session")
        assert sess.status_code == 200
        assert sess.headers.get("Cache-Control") == "no-store"
        assert sess.json()["authenticated"] is True
        assert sess.json()["openrouter_model"] == settings.openrouter_model

        # Missing CSRF header must return 403 for cookie-authenticated mutations
        no_csrf = client.post(
            "/api/transcribe",
            files={"file": ("clip.wav", wav_bytes, "audio/wav")},
        )
        assert no_csrf.status_code == 403

        # Mismatched Origin must return 403
        bad_origin = client.post(
            "/api/transcribe",
            headers={
                "X-Requested-With": CSRF_HEADER_VALUE,
                "Origin": "https://attacker.example",
            },
            files={"file": ("clip.wav", wav_bytes, "audio/wav")},
        )
        assert bad_origin.status_code == 403

        # Valid session cookie + CSRF header succeeds (including default-port normalization behind proxy)
        ok_req = client.post(
            "/api/transcribe",
            headers={
                "X-Requested-With": CSRF_HEADER_VALUE,
                "Origin": "https://transcribe.example.com",
                "X-Forwarded-Proto": "https",
                "X-Forwarded-Host": "transcribe.example.com:443",
            },
            files={"file": ("clip.wav", wav_bytes, "audio/wav")},
        )
        assert ok_req.status_code == 200

        # Logout enforces CSRF too
        bad_logout = client.post("/api/auth/logout")
        assert bad_logout.status_code == 403

        ok_logout = client.post(
            "/api/auth/logout",
            headers={"X-Requested-With": CSRF_HEADER_VALUE},
        )
        assert ok_logout.status_code == 200

        # Tampered / expired cookie rejected
        client.cookies.set(SESSION_COOKIE_NAME, "tampered.token")
        tampered = client.post(
            "/api/transcribe",
            headers={"X-Requested-With": CSRF_HEADER_VALUE},
            files={"file": ("clip.wav", wav_bytes, "audio/wav")},
        )
        assert tampered.status_code == 401

        expired_token = create_session_token("admin", settings.effective_session_secret, -10)
        client.cookies.set(SESSION_COOKIE_NAME, expired_token)
        expired_resp = client.post(
            "/api/transcribe",
            headers={"X-Requested-With": CSRF_HEADER_VALUE},
            files={"file": ("clip.wav", wav_bytes, "audio/wav")},
        )
        assert expired_resp.status_code == 401


def test_login_rate_limiter_triggers_429() -> None:
    app = create_app(make_settings())
    with TestClient(app) as client:
        for _ in range(5):
            r = client.post(
                "/api/auth/login",
                json={"username": "admin", "password": "bad"},
            )
            assert r.status_code == 401

        blocked = client.post(
            "/api/auth/login",
            json={"username": "admin", "password": "super-secret-password"},
        )
        assert blocked.status_code == 429
        assert int(blocked.headers.get("Retry-After", "0")) >= 1


def test_enable_test_ui_false_disables_ui_and_cookie_auth() -> None:
    wav_bytes = make_silent_wav_bytes()
    settings = make_settings(enable_test_ui=False, internal_api_key="prod-key")
    app = create_app(settings)

    with TestClient(app) as client:
        assert client.get("/").status_code == 404
        assert client.get("/api/auth/session").status_code == 404
        assert client.post("/api/auth/login", json={"username": "admin", "password": "x"}).status_code == 404

        forged = create_session_token("admin", settings.effective_session_secret, 3600)
        client.cookies.set(SESSION_COOKIE_NAME, forged)
        cookie_attempt = client.post(
            "/api/transcribe",
            headers={"X-Requested-With": CSRF_HEADER_VALUE},
            files={"file": ("clip.wav", wav_bytes, "audio/wav")},
        )
        assert cookie_attempt.status_code == 401

        api_attempt = client.post(
            "/api/transcribe",
            headers={"X-API-Key": "prod-key"},
            files={"file": ("clip.wav", wav_bytes, "audio/wav")},
        )
        assert api_attempt.status_code == 200


def test_test_ui_serves_assets_and_missing_password_returns_503() -> None:
    app = create_app(make_settings(enable_test_ui=True, test_password=""))
    with TestClient(app) as client:
        index = client.get("/")
        assert index.status_code == 200
        assert "Preplit Transcribe" in index.text

        css = client.get("/static/styles.css")
        assert css.status_code == 200
        js = client.get("/static/app.js")
        assert js.status_code == 200

        login = client.post("/api/auth/login", json={"username": "admin", "password": "any"})
        assert login.status_code == 503


def test_sec_fetch_site_same_site_blocked_and_xff_priority() -> None:
    from starlette.requests import Request

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/api/auth/session",
        "headers": [
            (b"x-real-ip", b"1.2.3.4"),
            (b"x-forwarded-for", b"9.9.9.9, 198.51.100.42"),
        ],
        "client": ("127.0.0.1", 12345),
    }
    req = Request(scope)
    assert get_client_ip(req, trust_proxy=True) == "198.51.100.42"
    assert get_client_ip(req, trust_proxy=False) == "127.0.0.1"

    wav_bytes = make_silent_wav_bytes()
    app = create_app(make_settings())
    with TestClient(app) as client:
        assert (
            client.post(
                "/api/auth/login",
                json={"username": "admin", "password": "super-secret-password"},
            ).status_code
            == 200
        )
        same_site_resp = client.post(
            "/api/transcribe",
            headers={
                "X-Requested-With": CSRF_HEADER_VALUE,
                "Sec-Fetch-Site": "same-site",
            },
            files={"file": ("clip.wav", wav_bytes, "audio/wav")},
        )
        assert same_site_resp.status_code == 403
