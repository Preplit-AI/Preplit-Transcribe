from __future__ import annotations

import asyncio
import contextlib
import logging
import shutil
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.audio import (
    AudioProcessingError,
    FastEnergyVAD,
    InvalidAudioError,
    SileroVADOnnx,
    UploadTooLargeError,
    probe_audio_duration_seconds,
    process_audio_for_transcription,
    save_upload_safely,
)
from app.auth import (
    LoginRateLimiter,
    clear_session_cookie,
    constant_time_equals,
    create_session_token,
    get_client_ip,
    is_session_authenticated,
    require_api_or_session_auth,
    require_api_or_session_read_auth,
    set_session_cookie,
    verify_csrf,
)
from app.config import BASE_DIR, Settings, get_settings
from app.history import TestHistoryStore
from app.jobs import JobQueueFullError, JobStore
from app.schemas import (
    AudioStats,
    JobCreateResponse,
    JobStatusResponse,
    LoginRequest,
    TranscribeResponse,
    TranscriptSegment,
)
from app.storage import R2AudioStorage, StorageConfigurationError, StorageError
from app.summarizer import (
    SUPPORTED_LANGUAGES,
    InvalidCourseKeywordsError,
    InvalidLanguageModeError,
    InvalidSummaryLanguageError,
    OpenRouterSummarizer,
    sanitize_course_keywords,
    validate_language_mode,
    validate_summary_language,
)
from app.transcriber import (
    ModalWhisperTranscriber,
    TranscriptionConfigurationError,
    TranscriptionError,
    TranscriptionOrchestrator,
    send_modal_warmup,
)

logger = logging.getLogger(__name__)
STATIC_DIR = BASE_DIR / "static"

_app_logger = logging.getLogger("app")
if not _app_logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s: %(name)s - %(message)s"))
    _app_logger.addHandler(_handler)
    _app_logger.setLevel(logging.INFO)
    _app_logger.propagate = False

CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data:; "
    "media-src 'self' blob:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'; "
    "form-action 'self'"
)


def _short_model_label(model_id: str) -> str:
    cleaned = model_id.strip()
    if not cleaned:
        return "OpenRouter"
    return cleaned.rsplit("/", 1)[-1] or cleaned


async def _cleanup_r2_object(storage: R2AudioStorage, key: str) -> bool:
    # shield deletion so a client disconnect can't leave orphan files in R2
    try:
        return await asyncio.wait_for(asyncio.shield(storage.delete_object(key)), timeout=15.0)
    except BaseException as exc:
        logger.warning("Interrupted while deleting R2 object %s: %s", key, exc)
        return False


def _validate_transcribe_params(
    settings: Settings,
    *,
    summary_language: str | None,
    output_language: str | None,
    language_mode: str,
    course_keywords: str | None,
) -> tuple[str, str, str | None]:
    if output_language is not None and output_language.strip():
        requested_lang = output_language
    elif summary_language is not None and summary_language.strip():
        requested_lang = summary_language
    else:
        requested_lang = settings.default_summary_language

    target_summary_language = validate_summary_language(requested_lang)
    valid_language_mode = validate_language_mode(language_mode)
    clean_keywords = sanitize_course_keywords(course_keywords)
    return target_summary_language, valid_language_mode, clean_keywords


def _build_paragraph_hinted_transcript(
    segments: list[TranscriptSegment],
    fallback_text: str,
) -> str:
    # split into paragraphs on >=2s pauses
    if not segments:
        return fallback_text

    paragraphs: list[list[str]] = []
    current: list[str] = []
    prev_end: float | None = None

    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        if prev_end is not None and current and (seg.start - prev_end) >= 2.0:
            paragraphs.append(current)
            current = [text]
        else:
            current.append(text)
        prev_end = seg.end

    if current:
        paragraphs.append(current)
    if not paragraphs:
        return fallback_text
    return "\n\n".join(" ".join(chunk) for chunk in paragraphs)


async def _execute_pipeline_from_saved_file(
    app_state: Any,
    settings: Settings,
    *,
    raw_path: Path,
    work_dir: Path,
    upload_filename: str,
    auth_mode: str,
    target_summary_language: str,
    valid_language_mode: str,
    clean_keywords: str | None,
    skip_summary: bool,
    translate_transcript: bool,
    job_id: str | None = None,
) -> TranscribeResponse:
    semaphore: asyncio.Semaphore = app_state.job_semaphore
    vad: FastEnergyVAD | SileroVADOnnx = app_state.vad
    storage: R2AudioStorage = app_state.storage
    orchestrator: TranscriptionOrchestrator = app_state.orchestrator
    summarizer: OpenRouterSummarizer = app_state.summarizer
    jobs: JobStore | None = getattr(app_state, "jobs", None)

    def _stage(stage_text: str, *, audio_stats: AudioStats | None = None) -> None:
        if job_id is not None and jobs is not None:
            jobs.update_stage(job_id, stage_text, audio_stats=audio_stats)

    r2_key: str | None = None
    r2_cleanup_task: asyncio.Task[bool] | None = None
    r2_deleted = True
    audio_deleted = False

    loop = asyncio.get_running_loop()
    http_client: httpx.AsyncClient = app_state.http_client
    vad_label = "Fast VAD" if isinstance(vad, FastEnergyVAD) else "Silero VAD"
    warmup_task: asyncio.Task[None] | None = None
    warmup_scheduled = False
    pipeline_closed = False
    vad_phase_active = True
    warmup_info: dict[str, Any] = {
        "status": "skipped",
        "delay": 0.0,
        "sent_at": None,
        "done_at": None,
    }

    async def _run_warmup(delay_sec: float) -> None:
        if delay_sec > 0.0:
            await asyncio.sleep(delay_sec)
        warmup_info["sent_at"] = time.perf_counter()
        warmup_info["status"] = await send_modal_warmup(settings, http_client)
        warmup_info["done_at"] = time.perf_counter()

    def _schedule_warmup(
        orig_dur_sec: float,
        *,
        pre_decode: bool,
        is_direct_pcm: bool = False,
    ) -> None:
        nonlocal warmup_task, warmup_scheduled
        if pipeline_closed or warmup_scheduled:
            return
        if orig_dur_sec <= 0.0 or orig_dur_sec > settings.max_audio_duration_seconds + 2.0:
            return
        if not (
            settings.modal_endpoint_url.strip()
            and settings.modal_proxy_key.strip()
            and settings.modal_proxy_secret.strip()
        ):
            warmup_info["status"] = "unconfigured"
            return
        if pre_decode:
            rate = 4.8 if is_direct_pcm else 8.5
            est_remaining = 0.5 + (orig_dur_sec / 3600.0) * rate
        else:
            est_remaining = 0.5 + (orig_dur_sec / 3600.0) * 5.0
        # time warmup so GPU snapshot restore (~6.8-7s) finishes just before R2 upload ends
        delay_sec = round(max(0.0, est_remaining - 7.0), 2)
        warmup_scheduled = True
        warmup_info["delay"] = delay_sec
        warmup_info["status"] = "scheduled"
        warmup_task = asyncio.create_task(_run_warmup(delay_sec))

    async def _cancel_warmup() -> None:
        nonlocal pipeline_closed
        pipeline_closed = True
        if warmup_task is not None and not warmup_task.done():
            warmup_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await warmup_task

    def _handle_decoded(orig_dur_sec: float) -> None:
        if vad_phase_active:
            _stage(f"Trimming silence locally ({vad_label}) & compressing audio...")
        _schedule_warmup(orig_dur_sec, pre_decode=False)

    def _on_decoded(orig_dur_sec: float) -> None:
        loop.call_soon_threadsafe(_handle_decoded, orig_dur_sec)

    def _format_warmup_log(enc_done_at: float | None, r2_done_at: float | None) -> str:
        sent_at = warmup_info.get("sent_at")
        done_at = warmup_info.get("done_at")
        status_str = str(warmup_info.get("status", "skipped"))
        delay_val = float(warmup_info.get("delay", 0.0))
        if sent_at is None:
            return f"{status_str}(delay={delay_val:.2f}s)"
        enc_lead = (
            f"{enc_done_at - sent_at:+.2f}s" if enc_done_at is not None else "n/a"
        )
        modal_lead = (
            f"{r2_done_at - sent_at:+.2f}s" if r2_done_at is not None else "n/a"
        )
        rt = f"{done_at - sent_at:.2f}s" if done_at is not None else "pending"
        return (
            f"{status_str}(delay={delay_val:.2f}s, "
            f"lead_to_enc_end={enc_lead}, lead_to_modal={modal_lead}, ping_rt={rt})"
        )

    t_enc_done: float | None = None
    t_r2_done: float | None = None

    try:
        async with semaphore:
            t_vad_start = time.perf_counter()
            probed = await asyncio.to_thread(probe_audio_duration_seconds, raw_path)
            if probed is not None:
                _schedule_warmup(probed[0], pre_decode=True, is_direct_pcm=probed[1])
            _stage("Decoding audio (ffmpeg)...")
            try:
                processed = await asyncio.to_thread(
                    process_audio_for_transcription,
                    raw_path,
                    work_dir,
                    vad,
                    max_duration_seconds=settings.max_audio_duration_seconds,
                    vad_threshold=settings.vad_threshold,
                    vad_min_speech_ms=settings.vad_min_speech_ms,
                    vad_min_silence_ms=settings.vad_min_silence_ms,
                    vad_speech_pad_ms=settings.vad_speech_pad_ms,
                    on_decoded=_on_decoded,
                )
            except InvalidAudioError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=str(exc),
                ) from exc
            except AudioProcessingError as exc:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=str(exc),
                ) from exc
            finally:
                vad_phase_active = False
            t_enc_done = time.perf_counter()
            vad_elapsed = t_enc_done - t_vad_start

        if processed.no_speech or processed.trimmed_path is None:
            await _cancel_warmup()
            shutil.rmtree(work_dir, ignore_errors=True)
            audio_deleted = not work_dir.exists()
            logger.info(
                "Pipeline finished (no speech): vad=%.2fs, orig=%.1fs",
                vad_elapsed,
                processed.stats.original_duration_seconds,
            )
            return TranscribeResponse(
                detected_language=None,
                language_probability=None,
                summary_language=target_summary_language,
                no_speech_detected=True,
                full_text="",
                segments=[],
                summary=None,
                audio_stats=processed.stats,
                audio_deleted=audio_deleted,
                r2_deleted=True,
                provider="vad:no-speech",
                warnings=["No speech detected in audio after VAD silence removal."],
            )

        t_r2_start = time.perf_counter()
        _stage(
            "Uploading trimmed audio to Cloudflare R2 (1hr expiry)...",
            audio_stats=processed.stats,
        )
        try:
            r2_obj = await storage.upload_and_presign(processed.trimmed_path)
            r2_key = r2_obj.key
            r2_deleted = False
        except StorageConfigurationError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except StorageError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc
        t_r2_done = time.perf_counter()
        r2_upload_elapsed = t_r2_done - t_r2_start

        t_modal_start = t_r2_done
        _stage(
            "Transcribing on Modal GPU (Qwen3-ASR-1.7B)...",
            audio_stats=processed.stats,
        )
        transcribe_succeeded = False
        try:
            try:
                raw_result = await orchestrator.transcribe(
                    r2_obj.presigned_url,
                    audio_path=processed.trimmed_path,
                    course_keywords=clean_keywords,
                    language_mode=valid_language_mode,
                )
                transcribe_succeeded = True
            except TranscriptionConfigurationError as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=str(exc),
                ) from exc
            except TranscriptionError as exc:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"Transcription failed: {exc}",
                ) from exc
        finally:
            processed.trimmed_path.unlink(missing_ok=True)
            shutil.rmtree(work_dir, ignore_errors=True)
            if r2_key is not None:
                if transcribe_succeeded:
                    r2_cleanup_task = asyncio.create_task(_cleanup_r2_object(storage, r2_key))
                    r2_key = None
                else:
                    r2_deleted = await _cleanup_r2_object(storage, r2_key)
                    r2_key = None
            audio_deleted = (not work_dir.exists()) and r2_deleted
        if r2_cleanup_task is not None:
            # yield once so fast cleanups finish right away and R2 deletion runs concurrently with OpenRouter
            await asyncio.sleep(0)
        modal_elapsed = time.perf_counter() - t_modal_start
    finally:
        await _cancel_warmup()
        if r2_key is not None:
            r2_deleted = await _cleanup_r2_object(storage, r2_key)
            r2_key = None
        if r2_cleanup_task is not None and not transcribe_succeeded:
            with contextlib.suppress(Exception):
                r2_deleted = await r2_cleanup_task
            r2_cleanup_task = None
        shutil.rmtree(work_dir, ignore_errors=True)
        audio_deleted = (not work_dir.exists()) and r2_deleted

    segments = processed.timestamp_map.map_segments(raw_result.segments)
    full_text = (
        " ".join(seg.text for seg in segments).strip()
        or (raw_result.text or "").strip()
    )

    warnings: list[str] = []
    if not full_text:
        warnings.append("No transcribable speech words returned by transcriber.")
    summary = None
    translated_text: str | None = None

    want_summary = not skip_summary and bool(full_text)
    want_translation = translate_transcript and bool(full_text)
    openrouter_elapsed = 0.0

    try:
        if want_summary or want_translation:
            t_or_start = time.perf_counter()
            model_label = _short_model_label(getattr(summarizer, "model", settings.openrouter_model))
            if want_summary and want_translation:
                or_stage = f"Generating summary & translation ({model_label})..."
            elif want_translation:
                or_stage = f"Translating full transcript ({model_label})..."
            else:
                or_stage = f"Generating summary ({model_label})..."
            _stage(or_stage, audio_stats=processed.stats)
            tasks = []
            task_keys = []
            if want_summary:
                task_keys.append("summary")
                tasks.append(
                    summarizer.summarize(
                        full_text,
                        target_summary_language,
                        raw_result.language,
                        course_keywords=clean_keywords,
                    )
                )
            if want_translation:
                translation_input = _build_paragraph_hinted_transcript(segments, full_text)
                task_keys.append("translation")
                tasks.append(
                    summarizer.translate_transcript(
                        translation_input,
                        target_summary_language,
                        course_keywords=clean_keywords,
                    )
                )

            results = await asyncio.gather(*tasks, return_exceptions=True)
            for key, res in zip(task_keys, results):
                if isinstance(res, BaseException):
                    if key == "summary":
                        logger.warning("OpenRouter summarization failed: %s", res)
                        warnings.append(f"Summary generation failed: {res}")
                    else:
                        logger.warning("OpenRouter transcript translation failed: %s", res)
                        warnings.append(f"Transcript translation failed: {res}")
                elif key == "summary":
                    summary = res
                else:
                    translated_text = str(res) or None
            openrouter_elapsed = time.perf_counter() - t_or_start
    finally:
        if r2_cleanup_task is not None:
            try:
                r2_deleted = await r2_cleanup_task
            except Exception as exc:
                logger.warning("Failed to delete R2 object cleanly: %s", exc)
                r2_deleted = False
            r2_cleanup_task = None
        audio_deleted = (not work_dir.exists()) and r2_deleted

    response_payload = TranscribeResponse(
        detected_language=raw_result.language,
        language_probability=raw_result.language_probability,
        summary_language=target_summary_language,
        no_speech_detected=False,
        full_text=full_text,
        translated_text=translated_text,
        segments=segments,
        summary=summary,
        audio_stats=processed.stats,
        audio_deleted=audio_deleted,
        r2_deleted=r2_deleted,
        provider=raw_result.provider,
        modal_gpu=raw_result.gpu,
        modal_processing_seconds=raw_result.processing_sec,
        estimated_modal_cost_usd=raw_result.estimated_cost_usd,
        warnings=warnings,
    )

    # only cache recent runs in memory for test UI logins, never API-key prod traffic
    if settings.enable_test_ui and auth_mode == "session":
        history_store: TestHistoryStore | None = getattr(app_state, "test_history", None)
        if history_store is not None:
            history_store.add(upload_filename, response_payload)

    logger.info(
        "Pipeline complete: orig=%.1fs trimmed=%.1fs vad+enc=%.2fs (dec=%.2fs vad=%.2fs enc=%.2fs) "
        "r2_up=%.2fs modal=%.2fs openrouter=%.2fs gpu=%s warmup=%s",
        processed.stats.original_duration_seconds,
        processed.stats.trimmed_duration_seconds,
        vad_elapsed,
        processed.decode_seconds,
        processed.vad_seconds,
        processed.encode_seconds,
        r2_upload_elapsed,
        modal_elapsed,
        openrouter_elapsed,
        raw_result.gpu or "default",
        _format_warmup_log(t_enc_done, t_r2_done),
    )

    return response_payload


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    settings = custom_settings or get_settings()

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.openrouter_timeout_seconds)
        )
        vad: FastEnergyVAD | SileroVADOnnx = (
            SileroVADOnnx(settings.vad_model_path)
            if settings.vad_backend == "silero"
            else FastEnergyVAD()
        )
        storage = R2AudioStorage(settings)
        orchestrator = TranscriptionOrchestrator(
            providers=[ModalWhisperTranscriber(settings, http_client)],
            max_retries_per_provider=settings.modal_max_retries,
        )
        summarizer = OpenRouterSummarizer(settings, http_client)

        fastapi_app.state.settings = settings
        fastapi_app.state.http_client = http_client
        fastapi_app.state.vad = vad
        fastapi_app.state.storage = storage
        fastapi_app.state.rate_limiter = LoginRateLimiter()
        fastapi_app.state.orchestrator = orchestrator
        fastapi_app.state.summarizer = summarizer
        fastapi_app.state.job_semaphore = asyncio.Semaphore(settings.max_concurrent_jobs)
        fastapi_app.state.jobs = JobStore(ttl_seconds=settings.r2_object_ttl_seconds)
        fastapi_app.state.active_tasks = set()
        fastapi_app.state.test_history = (
            TestHistoryStore(
                ttl_seconds=settings.test_history_ttl_seconds,
                max_items=settings.test_history_max_items,
            )
            if settings.enable_test_ui
            else None
        )

        async def _r2_sweeper_loop() -> None:
            while True:
                try:
                    await storage.sweep_expired_objects()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning("Periodic R2 expiry sweep failed: %s", exc)
                await asyncio.sleep(settings.r2_sweep_interval_seconds)

        sweeper_task: asyncio.Task[None] | None = None
        if storage.is_configured:
            sweeper_task = asyncio.create_task(_r2_sweeper_loop())

        try:
            yield
        finally:
            if sweeper_task is not None:
                sweeper_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await sweeper_task

            active_tasks: set[asyncio.Task[None]] = fastapi_app.state.active_tasks
            if active_tasks:
                for task in list(active_tasks):
                    task.cancel()
                await asyncio.gather(*list(active_tasks), return_exceptions=True)

            await http_client.aclose()

    fastapi_app = FastAPI(
        title="Preplit Transcribe",
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs" if settings.enable_test_ui else None,
        redoc_url=None,
        openapi_url="/openapi.json" if settings.enable_test_ui else None,
    )
    fastapi_app.state.settings = settings

    @fastapi_app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Permissions-Policy", "camera=(), geolocation=(), microphone=(self)")
        response.headers.setdefault("Content-Security-Policy", CSP_POLICY)
        if request.url.path.startswith("/api/") and request.url.path != "/api/languages":
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    @fastapi_app.get("/health")
    async def health(request: Request) -> dict[str, object]:
        vad_loaded = getattr(request.app.state, "vad", None) is not None
        storage_obj: R2AudioStorage | None = getattr(request.app.state, "storage", None)
        return {
            "status": "ok",
            "vad_loaded": vad_loaded,
            "r2_configured": bool(storage_obj and storage_obj.is_configured),
        }

    @fastapi_app.get("/api/languages")
    async def list_languages() -> dict[str, object]:
        return {
            "default": settings.default_summary_language,
            "languages": [lang.model_dump() for lang in SUPPORTED_LANGUAGES],
        }

    if settings.enable_test_ui:
        if STATIC_DIR.is_dir():
            fastapi_app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

        @fastapi_app.get("/", include_in_schema=False)
        async def test_page() -> FileResponse:
            index_path = STATIC_DIR / "index.html"
            if not index_path.is_file():
                raise HTTPException(status_code=404, detail="Test UI not found.")
            return FileResponse(index_path, media_type="text/html; charset=utf-8")

        @fastapi_app.get("/api/auth/session")
        async def auth_session(request: Request) -> dict[str, object]:
            authenticated = is_session_authenticated(request, settings)
            return {
                "authenticated": authenticated,
                "username": settings.test_username if authenticated else None,
                "openrouter_model": settings.openrouter_model if authenticated else None,
            }

        @fastapi_app.post("/api/auth/login")
        async def auth_login(
            body: LoginRequest,
            request: Request,
            response: Response,
        ) -> dict[str, object]:
            if not settings.test_password:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Test UI login is disabled because TEST_PASSWORD is not configured.",
                )

            rate_limiter: LoginRateLimiter = request.app.state.rate_limiter
            client_ip = get_client_ip(request, settings.trust_proxy_headers)
            allowed, retry_after = rate_limiter.check_allowed(client_ip)
            if not allowed:
                return JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={"detail": "Too many failed login attempts. Try again later."},
                    headers={"Retry-After": str(retry_after)},
                )

            username_ok = constant_time_equals(body.username, settings.test_username)
            password_ok = constant_time_equals(body.password, settings.test_password)
            if not (username_ok and password_ok):
                rate_limiter.record_failure(client_ip)
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid username or password.",
                )

            rate_limiter.clear(client_ip)
            token = create_session_token(
                settings.test_username,
                settings.effective_session_secret,
                settings.session_ttl_seconds,
            )
            set_session_cookie(response, request, token, settings)
            return {
                "authenticated": True,
                "username": settings.test_username,
                "openrouter_model": settings.openrouter_model,
            }

        @fastapi_app.post("/api/auth/logout")
        async def auth_logout(request: Request, response: Response) -> dict[str, bool]:
            verify_csrf(request, settings)
            clear_session_cookie(response, request, settings)
            return {"authenticated": False}

        @fastapi_app.get("/api/test-history")
        async def get_test_history(request: Request) -> dict[str, object]:
            if not is_session_authenticated(request, settings):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Authentication required.",
                )
            history_store: TestHistoryStore | None = request.app.state.test_history
            items = history_store.list_recent() if history_store is not None else []
            return {"items": [item.model_dump() for item in items]}

        @fastapi_app.delete("/api/test-history")
        async def clear_test_history(request: Request) -> dict[str, bool]:
            if not is_session_authenticated(request, settings):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Authentication required.",
                )
            verify_csrf(request, settings)
            history_store: TestHistoryStore | None = request.app.state.test_history
            if history_store is not None:
                history_store.clear()
            return {"cleared": True}

    @fastapi_app.post("/api/transcribe", response_model=TranscribeResponse)
    async def transcribe_endpoint(
        request: Request,
        file: UploadFile = File(...),
        summary_language: str | None = Form(default=None),
        output_language: str | None = Form(default=None),
        skip_summary: bool = Form(default=False),
        translate_transcript: bool = Form(default=False),
        course_keywords: str | None = Form(default=None),
        language_mode: str = Form(default="auto"),
        auth_mode: str = Depends(require_api_or_session_auth),
    ) -> TranscribeResponse:
        try:
            target_summary_language, valid_language_mode, clean_keywords = (
                _validate_transcribe_params(
                    settings,
                    summary_language=summary_language,
                    output_language=output_language,
                    language_mode=language_mode,
                    course_keywords=course_keywords,
                )
            )
        except (
            InvalidSummaryLanguageError,
            InvalidLanguageModeError,
            InvalidCourseKeywordsError,
        ) as exc:
            await file.close()
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        upload_filename = file.filename or "audio"
        work_dir = Path(tempfile.mkdtemp(prefix="preplit_"))
        try:
            raw_path = await save_upload_safely(file, work_dir, settings.max_upload_bytes)
        except UploadTooLargeError as exc:
            shutil.rmtree(work_dir, ignore_errors=True)
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except InvalidAudioError as exc:
            shutil.rmtree(work_dir, ignore_errors=True)
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except BaseException:
            shutil.rmtree(work_dir, ignore_errors=True)
            raise

        return await _execute_pipeline_from_saved_file(
            request.app.state,
            settings,
            raw_path=raw_path,
            work_dir=work_dir,
            upload_filename=upload_filename,
            auth_mode=auth_mode,
            target_summary_language=target_summary_language,
            valid_language_mode=valid_language_mode,
            clean_keywords=clean_keywords,
            skip_summary=skip_summary,
            translate_transcript=translate_transcript,
        )

    @fastapi_app.post(
        "/api/transcribe/jobs",
        status_code=status.HTTP_202_ACCEPTED,
        response_model=JobCreateResponse,
    )
    async def create_transcribe_job(
        request: Request,
        file: UploadFile = File(...),
        summary_language: str | None = Form(default=None),
        output_language: str | None = Form(default=None),
        skip_summary: bool = Form(default=False),
        translate_transcript: bool = Form(default=False),
        course_keywords: str | None = Form(default=None),
        language_mode: str = Form(default="auto"),
        auth_mode: str = Depends(require_api_or_session_auth),
    ) -> JobCreateResponse:
        try:
            target_summary_language, valid_language_mode, clean_keywords = (
                _validate_transcribe_params(
                    settings,
                    summary_language=summary_language,
                    output_language=output_language,
                    language_mode=language_mode,
                    course_keywords=course_keywords,
                )
            )
        except (
            InvalidSummaryLanguageError,
            InvalidLanguageModeError,
            InvalidCourseKeywordsError,
        ) as exc:
            await file.close()
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        jobs: JobStore = request.app.state.jobs
        if not jobs.has_capacity():
            await file.close()
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many active transcription jobs in queue. Please retry shortly.",
            )

        upload_filename = file.filename or "audio"
        work_dir = Path(tempfile.mkdtemp(prefix="preplit_"))
        try:
            raw_path = await save_upload_safely(file, work_dir, settings.max_upload_bytes)
        except UploadTooLargeError as exc:
            shutil.rmtree(work_dir, ignore_errors=True)
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except InvalidAudioError as exc:
            shutil.rmtree(work_dir, ignore_errors=True)
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except BaseException:
            shutil.rmtree(work_dir, ignore_errors=True)
            raise

        try:
            job = jobs.create_job(auth_mode, upload_filename)
        except JobQueueFullError as exc:
            shutil.rmtree(work_dir, ignore_errors=True)
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=str(exc),
            ) from exc

        app_state = request.app.state

        async def _run_job() -> None:
            try:
                result = await _execute_pipeline_from_saved_file(
                    app_state,
                    settings,
                    raw_path=raw_path,
                    work_dir=work_dir,
                    upload_filename=upload_filename,
                    auth_mode=auth_mode,
                    target_summary_language=target_summary_language,
                    valid_language_mode=valid_language_mode,
                    clean_keywords=clean_keywords,
                    skip_summary=skip_summary,
                    translate_transcript=translate_transcript,
                    job_id=job.job_id,
                )
                jobs.complete_job(job.job_id, result)
            except HTTPException as exc:
                jobs.fail_job(job.job_id, str(exc.detail))
            except asyncio.CancelledError:
                jobs.fail_job(job.job_id, "Job cancelled due to server shutdown.")
                raise
            except Exception:
                logger.exception("Async transcription job %s failed", job.job_id)
                jobs.fail_job(job.job_id, "Internal server error during transcription.")
            finally:
                shutil.rmtree(work_dir, ignore_errors=True)

        active_tasks: set[asyncio.Task[None]] = app_state.active_tasks
        task = asyncio.create_task(_run_job())
        active_tasks.add(task)
        task.add_done_callback(active_tasks.discard)

        return JobCreateResponse(job_id=job.job_id, status=job.status, stage=job.stage)

    @fastapi_app.get(
        "/api/transcribe/jobs/{job_id}",
        response_model=JobStatusResponse,
    )
    async def get_transcribe_job(
        job_id: str,
        request: Request,
        consume: bool = False,
        auth_mode: str = Depends(require_api_or_session_read_auth),
    ) -> JobStatusResponse:
        jobs: JobStore = request.app.state.jobs
        rec = jobs.get_job(job_id, auth_mode, consume=consume)
        if rec is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Transcription job not found.",
            )
        return JobStatusResponse(
            job_id=rec.job_id,
            status=rec.status,
            stage=rec.stage,
            created_at=rec.created_at,
            updated_at=rec.updated_at,
            audio_stats=rec.audio_stats,
            result=rec.result,
            error=rec.error,
        )

    return fastapi_app


app = create_app()
