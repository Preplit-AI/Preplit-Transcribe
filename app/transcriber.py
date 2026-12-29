from __future__ import annotations

import asyncio
import logging
import math
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx

from app.config import Settings
from app.storage import redact_url_secrets

logger = logging.getLogger(__name__)

_REDIRECT_STATUS_CODES = {301, 302, 303, 307, 308}
_RETRYABLE_STATUS_CODES = {429, 502, 503, 504}
_MAX_REDIRECT_HOPS = 20
_RETRY_ELAPSED_CUTOFF_SECONDS = 8.0
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")

# Modal list rates ($/sec): GPU + physical CPU cores + GiB RAM
_GPU_ONLY_RATES_PER_SEC: tuple[tuple[str, float], ...] = (
    ("B300", 0.002497),
    ("B200", 0.002081),
    ("H200", 0.001386),
    ("H100", 0.001192),
    ("RTX PRO 6000", 0.000942),
    ("PRO 6000", 0.000942),
    ("A100-80", 0.000747),
    ("A100 80", 0.000747),
    ("80GB", 0.000747),
    ("80 GB", 0.000747),
    ("A100", 0.000608),
    ("L40S", 0.000553),
    ("A10", 0.000275),
    ("L4", 0.000206),
    ("T4", 0.000150),
)
_DEFAULT_GPU_ONLY_RATE_PER_SEC = 0.000206
_MODAL_CPU_RATE_PER_CORE_SEC = 0.0000131
_MODAL_MEM_RATE_PER_GIB_SEC = 0.00000222
_DEFAULT_MODAL_CPU_CORES = 2.0
_DEFAULT_MODAL_MEM_GIB = 10.0
# realistic-to-worst-case container lifecycle overhead: ~6s snapshot restore/warmup + ~2s idle gap + 5s scaledown tail
_MODAL_LIFECYCLE_OVERHEAD_SECONDS = 13.0


def _finite_float_or_none(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        fval = float(value)
        if math.isfinite(fval):
            return fval
    return None


def _finite_nonneg_float_or_none(value: Any) -> float | None:
    fval = _finite_float_or_none(value)
    if fval is None or fval < 0.0:
        return None
    return fval


def _estimate_modal_cost_usd(
    gpu: str | None,
    processing_sec: float,
    *,
    cpu_cores: float | None = None,
    memory_gib: float | None = None,
    lifecycle_overhead_sec: float = _MODAL_LIFECYCLE_OVERHEAD_SECONDS,
) -> float:
    if processing_sec <= 0.0:
        return 0.0
    upper = (gpu or "").upper()
    gpu_rate = _DEFAULT_GPU_ONLY_RATE_PER_SEC
    for token, token_rate in _GPU_ONLY_RATES_PER_SEC:
        if token in upper:
            gpu_rate = token_rate
            break
    eff_cpu = _DEFAULT_MODAL_CPU_CORES if cpu_cores is None else max(0.0, cpu_cores)
    eff_mem = _DEFAULT_MODAL_MEM_GIB if memory_gib is None else max(0.0, memory_gib)
    total_rate = gpu_rate + eff_cpu * _MODAL_CPU_RATE_PER_CORE_SEC + eff_mem * _MODAL_MEM_RATE_PER_GIB_SEC
    billed_sec = processing_sec + max(0.0, lifecycle_overhead_sec)
    return round(billed_sec * total_rate, 5)


class TranscriptionError(Exception):
    pass


class TranscriptionConfigurationError(TranscriptionError):
    pass


class NonRetryableTranscriptionError(TranscriptionError):
    # don't retry when it'll just fail the same way or burn GPU credits twice
    pass


@dataclass
class RawTranscriptionResult:
    segments: list[dict[str, Any]]
    text: str | None = None
    gpu: str | None = None
    language: str | None = None
    language_probability: float | None = None
    duration_sec: float | None = None
    processing_sec: float | None = None
    estimated_cost_usd: float | None = None
    provider: str = "modal:lecture-transcriber"


class TranscriberProvider(ABC):
    name: str

    @abstractmethod
    async def transcribe(
        self,
        audio_url: str,
        *,
        audio_path: Path | None = None,
        course_keywords: str | None = None,
        language_mode: str = "auto",
    ) -> RawTranscriptionResult:
        ...


class ModalWhisperTranscriber(TranscriberProvider):
    name = "modal:lecture-transcriber"

    def __init__(self, settings: Settings, http_client: httpx.AsyncClient) -> None:
        self.endpoint_url = settings.modal_endpoint_url.strip()
        self.proxy_key = settings.modal_proxy_key.strip()
        self.proxy_secret = settings.modal_proxy_secret.strip()
        self.beam_size = settings.modal_beam_size
        self.batch_size = settings.modal_batch_size
        self.timeout_seconds = settings.modal_timeout_seconds
        self.http_client = http_client

    def _ensure_credentials(self) -> None:
        if not (self.endpoint_url and self.proxy_key and self.proxy_secret):
            raise TranscriptionConfigurationError(
                "Modal endpoint credentials are not configured "
                "(set MODAL_ENDPOINT_URL, MODAL_PROXY_KEY, and MODAL_PROXY_SECRET)."
            )

    async def _send_with_modal_redirects(
        self,
        payload: dict[str, Any],
        deadline: float,
    ) -> httpx.Response:
        auth_headers = {
            "Modal-Key": self.proxy_key,
            "Modal-Secret": self.proxy_secret,
        }
        post_headers = {
            **auth_headers,
            "Content-Type": "application/json",
        }
        base_parts = urlsplit(self.endpoint_url)

        remaining = max(1.0, deadline - time.monotonic())
        response = await self.http_client.post(
            self.endpoint_url,
            json=payload,
            headers=post_headers,
            follow_redirects=False,
            timeout=remaining,
        )

        hops = 0
        while response.status_code in _REDIRECT_STATUS_CODES:
            hops += 1
            if hops > _MAX_REDIRECT_HOPS:
                raise NonRetryableTranscriptionError(
                    "Exceeded maximum Modal redirect hops while polling result."
                )

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise httpx.TimeoutException("Timed out waiting for Modal redirect result.")

            location = response.headers.get("location", "").strip()
            if not location:
                break

            next_url = urljoin(str(response.url), location)
            next_parts = urlsplit(next_url)
            if (
                next_parts.scheme.lower() != base_parts.scheme.lower()
                or next_parts.netloc.lower() != base_parts.netloc.lower()
            ):
                raise NonRetryableTranscriptionError(
                    "Modal redirected to an unexpected origin; refusing to forward credentials."
                )

            if response.status_code in {301, 302, 303}:
                response = await self.http_client.get(
                    next_url,
                    headers=auth_headers,
                    follow_redirects=False,
                    timeout=remaining,
                )
            else:
                response = await self.http_client.post(
                    next_url,
                    json=payload,
                    headers=post_headers,
                    follow_redirects=False,
                    timeout=remaining,
                )

        return response

    async def transcribe(
        self,
        audio_url: str,
        *,
        audio_path: Path | None = None,
        course_keywords: str | None = None,
        language_mode: str = "auto",
    ) -> RawTranscriptionResult:
        self._ensure_credentials()

        payload: dict[str, Any] = {
            "audio_url": audio_url,
            "course_keywords": course_keywords or "",
            "language_mode": language_mode,
            "beam_size": self.beam_size,
            "batch_size": self.batch_size,
        }

        started = time.monotonic()
        deadline = started + self.timeout_seconds

        try:
            response = await self._send_with_modal_redirects(payload, deadline)
        except NonRetryableTranscriptionError:
            raise
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            elapsed = time.monotonic() - started
            safe_msg = redact_url_secrets(str(exc))
            if elapsed >= _RETRY_ELAPSED_CUTOFF_SECONDS:
                raise NonRetryableTranscriptionError(
                    f"Modal request failed after {elapsed:.1f}s (skipping retry to prevent duplicate billing): {safe_msg}"
                ) from exc
            raise TranscriptionError(f"Network error calling Modal endpoint: {safe_msg}") from exc

        wall_elapsed = round(max(0.0, time.monotonic() - started), 2)

        if response.status_code in (401, 403):
            raise TranscriptionConfigurationError(
                f"Modal proxy auth rejected (HTTP {response.status_code}). "
                "Check MODAL_PROXY_KEY and MODAL_PROXY_SECRET."
            )

        if response.status_code in _RETRYABLE_STATUS_CODES:
            safe_body = redact_url_secrets(response.text[:300])
            if wall_elapsed >= _RETRY_ELAPSED_CUTOFF_SECONDS:
                raise NonRetryableTranscriptionError(
                    f"Modal endpoint HTTP {response.status_code} after {wall_elapsed:.1f}s "
                    f"(skipping retry to prevent duplicate billing): {safe_body}"
                )
            raise TranscriptionError(f"Modal endpoint HTTP {response.status_code}: {safe_body}")

        if response.status_code >= 400:
            safe_body = redact_url_secrets(response.text[:300])
            raise NonRetryableTranscriptionError(
                f"Modal endpoint HTTP {response.status_code}: {safe_body}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise NonRetryableTranscriptionError(
                f"Modal returned non-JSON response: {exc}"
            ) from exc

        if not isinstance(data, dict) or data.get("ok") is False or "segments" not in data:
            raise NonRetryableTranscriptionError(
                "Modal returned an unexpected transcription payload."
            )

        raw_segments = data.get("segments")
        if raw_segments is not None and not isinstance(raw_segments, list):
            raise NonRetryableTranscriptionError(
                "Modal returned an invalid segments field."
            )

        clean_segments: list[dict[str, Any]] = []
        for item in raw_segments or []:
            if not isinstance(item, dict):
                continue
            seg_text = str(item.get("text") or "").strip()
            if not seg_text:
                continue
            seg_start = _finite_nonneg_float_or_none(item.get("start"))
            if seg_start is None:
                seg_start = 0.0
            seg_end = _finite_nonneg_float_or_none(item.get("end"))
            if seg_end is None or seg_end < seg_start:
                seg_end = seg_start
            clean_segments.append(
                {
                    "start": seg_start,
                    "end": seg_end,
                    "text": seg_text,
                }
            )

        gpu_raw = data.get("gpu")
        gpu = (
            _CONTROL_CHARS_RE.sub(" ", gpu_raw).strip()[:64]
            if isinstance(gpu_raw, str) and gpu_raw.strip()
            else None
        )

        lang_raw = data.get("language")
        language = (
            _CONTROL_CHARS_RE.sub("", lang_raw).strip()[:16]
            if isinstance(lang_raw, str) and lang_raw.strip()
            else None
        )

        prob = _finite_float_or_none(data.get("language_probability"))
        if prob is not None:
            prob = min(1.0, max(0.0, prob))

        dur_raw = data.get("duration") if "duration" in data else data.get("duration_sec")
        duration_sec = _finite_nonneg_float_or_none(dur_raw)

        proc_sec = _finite_nonneg_float_or_none(data.get("processing_sec"))
        if proc_sec is None:
            proc_sec = wall_elapsed

        cpu_cores = _finite_nonneg_float_or_none(data.get("cpu_cores"))
        memory_gib = _finite_nonneg_float_or_none(data.get("memory_gib"))
        cost_usd = _finite_nonneg_float_or_none(data.get("estimated_cost_usd"))
        if cost_usd is None and proc_sec is not None:
            cost_usd = _estimate_modal_cost_usd(
                gpu,
                proc_sec,
                cpu_cores=cpu_cores,
                memory_gib=memory_gib,
            )

        raw_text = data.get("text")
        text_val = str(raw_text).strip() if isinstance(raw_text, str) and raw_text.strip() else None

        return RawTranscriptionResult(
            segments=clean_segments,
            text=text_val,
            gpu=gpu,
            language=language,
            language_probability=prob,
            duration_sec=duration_sec,
            processing_sec=proc_sec,
            estimated_cost_usd=cost_usd,
            provider=self.name,
        )


class TranscriptionOrchestrator:
    def __init__(
        self,
        providers: list[TranscriberProvider],
        *,
        max_retries_per_provider: int = 2,
        base_backoff_seconds: float = 1.0,
    ) -> None:
        if not providers:
            raise ValueError("At least one TranscriberProvider must be configured.")
        self.providers = providers
        self.max_retries_per_provider = max_retries_per_provider
        self.base_backoff_seconds = base_backoff_seconds

    async def transcribe(
        self,
        audio_url: str,
        *,
        audio_path: Path | None = None,
        course_keywords: str | None = None,
        language_mode: str = "auto",
    ) -> RawTranscriptionResult:
        errors: list[str] = []
        saw_transient_failure = False

        for provider in self.providers:
            for attempt in range(self.max_retries_per_provider + 1):
                try:
                    return await provider.transcribe(
                        audio_url,
                        audio_path=audio_path,
                        course_keywords=course_keywords,
                        language_mode=language_mode,
                    )
                except TranscriptionConfigurationError as exc:
                    safe_err = redact_url_secrets(str(exc))
                    logger.error("Provider %s misconfigured: %s", provider.name, safe_err)
                    errors.append(f"{provider.name}: {safe_err}")
                    break
                except NonRetryableTranscriptionError as exc:
                    saw_transient_failure = True
                    safe_err = redact_url_secrets(str(exc))
                    logger.error("Provider %s non-retryable failure: %s", provider.name, safe_err)
                    errors.append(f"{provider.name}: {safe_err}")
                    break
                except Exception as exc:
                    saw_transient_failure = True
                    msg = f"{provider.name} attempt {attempt + 1} failed: {redact_url_secrets(str(exc))}"
                    logger.warning(msg)
                    errors.append(msg)
                    if attempt < self.max_retries_per_provider:
                        delay = self.base_backoff_seconds * (2**attempt)
                        await asyncio.sleep(delay)

        if not saw_transient_failure:
            raise TranscriptionConfigurationError("; ".join(errors))
        raise TranscriptionError("; ".join(errors))


# ping modal early so the GPU container/snapshot warms up while we finish encoding & uploading
async def send_modal_warmup(settings: Settings, http_client: httpx.AsyncClient) -> str:
    endpoint = settings.modal_endpoint_url.strip()
    key = settings.modal_proxy_key.strip()
    secret = settings.modal_proxy_secret.strip()
    if not (endpoint and key and secret):
        return "unconfigured"

    try:
        resp = await http_client.post(
            endpoint,
            json={"warmup": True},
            headers={
                "Modal-Key": key,
                "Modal-Secret": secret,
                "Content-Type": "application/json",
            },
            follow_redirects=False,
            timeout=15.0,
        )
        return f"http_{resp.status_code}"
    except Exception as exc:
        return f"err:{redact_url_secrets(str(exc))[:80]}"
