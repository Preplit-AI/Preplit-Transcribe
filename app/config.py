from __future__ import annotations

import logging
import secrets
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import Field, PrivateAttr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_VAD_MODEL_PATH = BASE_DIR / "models" / "silero_vad.onnx"
DEFAULT_OPENROUTER_MODEL = "deepseek/deepseek-v4.1-flash-1017"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # server & auth
    port: int = Field(default=8000, ge=1, le=65535)
    enable_test_ui: bool = True
    internal_api_key: str = ""
    test_username: str = "admin"
    test_password: str = ""
    session_secret: str = ""
    session_ttl_seconds: int = Field(default=43200, ge=60)
    trust_proxy_headers: bool = True

    # upload limits & local VAD
    max_upload_mb: int = Field(default=200, ge=1, le=2048)
    max_audio_duration_seconds: int = Field(default=10800, ge=1)
    max_concurrent_jobs: int = Field(default=4, ge=1, le=64)
    vad_backend: str = "fast"
    vad_threshold: float = Field(default=0.5, ge=0.05, le=0.95)
    vad_min_speech_ms: int = Field(default=250, ge=32)
    vad_min_silence_ms: int = Field(default=400, ge=32)
    vad_speech_pad_ms: int = Field(default=250, ge=0)
    vad_model_path: Path = Field(default=DEFAULT_VAD_MODEL_PATH)

    # temp audio in Cloudflare R2 (1h TTL + delete right after modal)
    r2_account_id: str = ""
    r2_endpoint_url: str = ""
    r2_access_key_id: str = ""
    r2_secret_access_key: str = ""
    r2_bucket_name: str = ""
    r2_key_prefix: str = "transcribe-temp/"
    r2_object_ttl_seconds: int = Field(default=3600, ge=60, le=86400)
    r2_sweep_interval_seconds: int = Field(default=600, ge=60)

    # in-memory test UI history (ignored when ENABLE_TEST_UI=false)
    test_history_ttl_seconds: int = Field(default=3600, ge=60)
    test_history_max_items: int = Field(default=20, ge=1, le=100)

    # Modal Whisper endpoint
    modal_endpoint_url: str = ""
    modal_proxy_key: str = ""
    modal_proxy_secret: str = ""
    modal_beam_size: int = Field(default=1, ge=1, le=10)
    modal_batch_size: int = Field(default=32, ge=1, le=128)
    modal_max_retries: int = Field(default=0, ge=0, le=10)
    modal_timeout_seconds: int = Field(default=600, ge=10)

    # OpenRouter (summary/translation)
    openrouter_api_key: str = ""
    openrouter_model: str = DEFAULT_OPENROUTER_MODEL
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_timeout_seconds: int = Field(default=180, ge=5)
    openrouter_max_retries: int = Field(default=0, ge=0, le=10)
    default_summary_language: str = "English"

    _ephemeral_session_secret: str = PrivateAttr(default="")

    @field_validator("vad_backend", mode="after")
    @classmethod
    def _validate_vad_backend(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if cleaned in {"fast", "ffmpeg", "energy"}:
            return "fast"
        if cleaned == "silero":
            return "silero"
        raise ValueError("VAD_BACKEND must be 'fast' or 'silero'.")

    @field_validator("vad_model_path", mode="before")
    @classmethod
    def _resolve_vad_path(cls, value: str | Path) -> Path:
        path = Path(value)
        if not path.is_absolute():
            return (BASE_DIR / path).resolve()
        return path

    @field_validator("openrouter_model", mode="after")
    @classmethod
    def _default_openrouter_model(cls, value: str) -> str:
        return value.strip() or DEFAULT_OPENROUTER_MODEL

    @field_validator("openrouter_base_url", mode="after")
    @classmethod
    def _strip_trailing_slash(cls, value: str) -> str:
        return value.rstrip("/")

    @field_validator("modal_endpoint_url", mode="after")
    @classmethod
    def _validate_modal_endpoint_url(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            return ""
        parsed = urlsplit(cleaned)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
            raise ValueError("MODAL_ENDPOINT_URL must be a valid http:// or https:// URL.")
        return cleaned

    @field_validator("r2_endpoint_url", mode="after")
    @classmethod
    def _validate_r2_endpoint_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not cleaned:
            return ""
        parsed = urlsplit(cleaned)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
            raise ValueError("R2_ENDPOINT_URL must be a valid http:// or https:// URL.")
        return cleaned

    @field_validator("r2_key_prefix", mode="after")
    @classmethod
    def _normalize_r2_key_prefix(cls, value: str) -> str:
        cleaned = value.strip().lstrip("/")
        if not cleaned:
            return "transcribe-temp/"
        if not cleaned.endswith("/"):
            cleaned += "/"
        return cleaned

    @property
    def effective_r2_endpoint_url(self) -> str:
        if self.r2_endpoint_url:
            return self.r2_endpoint_url
        account_id = self.r2_account_id.strip()
        if account_id:
            return f"https://{account_id}.r2.cloudflarestorage.com"
        return ""

    def model_post_init(self, __context: object) -> None:
        if not self.session_secret.strip():
            self._ephemeral_session_secret = secrets.token_hex(32)
            if self.enable_test_ui:
                logger.warning(
                    "SESSION_SECRET is not set; generated an ephemeral in-memory secret. "
                    "Test UI sessions will reset on container restart."
                )

    @property
    def effective_session_secret(self) -> str:
        secret = self.session_secret.strip()
        if secret:
            return secret
        if not self._ephemeral_session_secret:
            self._ephemeral_session_secret = secrets.token_hex(32)
        return self._ephemeral_session_secret

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
