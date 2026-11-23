from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import secrets
import threading
import time
from collections import OrderedDict
from urllib.parse import urlsplit

from fastapi import HTTPException, Request, Response, status

from app.config import Settings, get_settings

SESSION_COOKIE_NAME = "preplit_session"
CSRF_HEADER_NAME = "x-requested-with"
CSRF_HEADER_VALUE = "PreplitTestUI"


def constant_time_equals(provided: str, expected: str) -> bool:
    # fail closed if expected secret isn't set
    if not expected:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode((data + padding).encode("ascii"))


def create_session_token(username: str, secret: str, ttl_seconds: int) -> str:
    now = int(time.time())
    payload = {
        "sub": username,
        "iat": now,
        "exp": now + ttl_seconds,
        "jti": secrets.token_hex(8),
    }
    payload_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    b64_payload = _b64url_encode(payload_bytes)
    sig = hmac.new(secret.encode("utf-8"), b64_payload.encode("ascii"), hashlib.sha256).digest()
    return f"{b64_payload}.{_b64url_encode(sig)}"


def verify_session_token(token: str, expected_username: str, secret: str) -> bool:
    if not token or not expected_username or not secret:
        return False

    parts = token.split(".")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return False

    b64_payload, b64_sig = parts
    expected_sig = hmac.new(
        secret.encode("utf-8"), b64_payload.encode("ascii"), hashlib.sha256
    ).digest()

    try:
        actual_sig = _b64url_decode(b64_sig)
    except (ValueError, UnicodeEncodeError):
        return False

    if not hmac.compare_digest(expected_sig, actual_sig):
        return False

    try:
        payload = json.loads(_b64url_decode(b64_payload).decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return False

    if not isinstance(payload, dict):
        return False

    exp = payload.get("exp")
    if not isinstance(exp, (int, float)) or exp <= time.time():
        return False

    sub = payload.get("sub")
    if not isinstance(sub, str):
        return False

    return constant_time_equals(sub, expected_username)


def is_https_request(request: Request, trust_proxy: bool) -> bool:
    if request.url.scheme.lower() == "https":
        return True
    if trust_proxy:
        proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
        if proto == "https":
            return True
    return False


def set_session_cookie(
    response: Response,
    request: Request,
    token: str,
    settings: Settings,
) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=settings.session_ttl_seconds,
        path="/",
        httponly=True,
        samesite="strict",
        secure=is_https_request(request, settings.trust_proxy_headers),
    )


def clear_session_cookie(response: Response, request: Request, settings: Settings) -> None:
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/",
        httponly=True,
        samesite="strict",
        secure=is_https_request(request, settings.trust_proxy_headers),
    )


def get_client_ip(request: Request, trust_proxy: bool) -> str:
    if trust_proxy:
        forwarded_for = request.headers.get("x-forwarded-for", "").strip()
        if forwarded_for:
            # grab the rightmost hop from the edge proxy so spoofed X-Forwarded-For prefixes can't bypass rate limiting
            hops = [hop.strip()[:64] for hop in forwarded_for.split(",") if hop.strip()]
            if hops:
                return hops[-1]
        real_ip = request.headers.get("x-real-ip", "").strip()[:64]
        if real_ip:
            return real_ip
    if request.client and request.client.host:
        return request.client.host[:64]
    return "unknown"


class LoginRateLimiter:
    def __init__(
        self,
        max_attempts: int = 5,
        window_seconds: int = 900,
        max_tracked_ips: int = 10000,
    ) -> None:
        self.max_attempts = max_attempts
        self.window_seconds = window_seconds
        self.max_tracked_ips = max_tracked_ips
        self._attempts: OrderedDict[str, list[float]] = OrderedDict()
        self._lock = threading.Lock()

    def _prune(self, ip: str, now: float) -> list[float]:
        timestamps = self._attempts.get(ip)
        if not timestamps:
            return []
        cutoff = now - self.window_seconds
        fresh = [ts for ts in timestamps if ts > cutoff]
        if fresh:
            self._attempts[ip] = fresh
        else:
            self._attempts.pop(ip, None)
        return fresh

    def check_allowed(self, ip: str) -> tuple[bool, int]:
        now = time.monotonic()
        with self._lock:
            fresh = self._prune(ip, now)
            if len(fresh) >= self.max_attempts:
                retry_after = max(1, int(math.ceil(self.window_seconds - (now - fresh[0]))))
                return False, retry_after
            return True, 0

    def record_failure(self, ip: str) -> None:
        now = time.monotonic()
        with self._lock:
            fresh = self._prune(ip, now)
            fresh.append(now)
            self._attempts[ip] = fresh
            self._attempts.move_to_end(ip)
            while len(self._attempts) > self.max_tracked_ips:
                self._attempts.popitem(last=False)

    def clear(self, ip: str) -> None:
        with self._lock:
            self._attempts.pop(ip, None)


def _normalize_host(netloc: str, scheme: str) -> str:
    host = netloc.strip().lower()
    sch = scheme.strip().lower()
    if sch == "https" and host.endswith(":443"):
        return host[:-4]
    if sch == "http" and host.endswith(":80"):
        return host[:-3]
    return host


def verify_csrf(request: Request, settings: Settings) -> None:
    if request.headers.get(CSRF_HEADER_NAME) != CSRF_HEADER_VALUE:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Missing or invalid CSRF protection header.",
        )

    sec_fetch_site = request.headers.get("sec-fetch-site", "").strip().lower()
    if sec_fetch_site and sec_fetch_site not in {"same-origin", "none"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cross-site requests are forbidden.",
        )

    origin = request.headers.get("origin", "").strip()
    if origin:
        parsed = urlsplit(origin)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid Origin header.",
            )

        expected_host = ""
        if settings.trust_proxy_headers:
            expected_host = (
                request.headers.get("x-forwarded-host", "").split(",")[0].strip().lower()
            )
        if not expected_host:
            expected_host = request.headers.get("host", "").strip().lower()

        req_scheme = "https" if is_https_request(request, settings.trust_proxy_headers) else request.url.scheme
        if expected_host and _normalize_host(parsed.netloc, parsed.scheme) != _normalize_host(expected_host, req_scheme):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Origin mismatch.",
            )


def is_session_authenticated(request: Request, settings: Settings) -> bool:
    if not settings.enable_test_ui:
        return False
    if not settings.test_username or not settings.test_password:
        return False
    token = request.cookies.get(SESSION_COOKIE_NAME, "")
    return verify_session_token(token, settings.test_username, settings.effective_session_secret)


def _authenticate_api_or_session(request: Request, *, enforce_csrf: bool) -> str:
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()

    api_key_header = request.headers.get("x-api-key", "").strip()
    auth_header = request.headers.get("authorization", "").strip()

    if api_key_header or auth_header:
        bearer_token = ""
        if auth_header.lower().startswith("bearer "):
            bearer_token = auth_header[7:].strip()

        if constant_time_equals(api_key_header, settings.internal_api_key) or constant_time_equals(
            bearer_token, settings.internal_api_key
        ):
            return "api_key"

        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API credentials.",
        )

    if is_session_authenticated(request, settings):
        if enforce_csrf:
            verify_csrf(request, settings)
        return "session"

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required.",
    )


def require_api_or_session_auth(request: Request) -> str:
    return _authenticate_api_or_session(request, enforce_csrf=True)


def require_api_or_session_read_auth(request: Request) -> str:
    # safe GET polling doesn't need the custom CSRF header
    return _authenticate_api_or_session(request, enforce_csrf=False)
