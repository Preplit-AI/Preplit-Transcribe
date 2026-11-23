from __future__ import annotations

import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path

from app.schemas import AudioStats, TranscribeResponse


class JobQueueFullError(Exception):
    pass


@dataclass
class JobRecord:
    job_id: str
    owner: str
    filename: str
    status: str
    stage: str
    created_at: float
    updated_at: float
    audio_stats: AudioStats | None = None
    result: TranscribeResponse | None = None
    error: str | None = None


class JobStore:
    def __init__(
        self,
        *,
        ttl_seconds: int = 3600,
        max_completed_jobs: int = 100,
        max_active_jobs: int = 32,
    ) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_completed_jobs = max_completed_jobs
        self.max_active_jobs = max_active_jobs
        self._jobs: OrderedDict[str, JobRecord] = OrderedDict()
        self._lock = threading.Lock()

    def _prune_locked(self, now: float) -> None:
        expired = [
            jid
            for jid, rec in self._jobs.items()
            if rec.status in {"completed", "failed"}
            and (now - rec.updated_at) >= self.ttl_seconds
        ]
        for jid in expired:
            self._jobs.pop(jid, None)

        finished_ids = [
            jid
            for jid, rec in self._jobs.items()
            if rec.status in {"completed", "failed"}
        ]
        excess = len(finished_ids) - self.max_completed_jobs
        for jid in finished_ids[: max(0, excess)]:
            self._jobs.pop(jid, None)

    def has_capacity(self) -> bool:
        now = time.time()
        with self._lock:
            self._prune_locked(now)
            active_count = sum(
                1 for rec in self._jobs.values() if rec.status in {"queued", "processing"}
            )
            return active_count < self.max_active_jobs

    def create_job(self, owner: str, filename: str) -> JobRecord:
        now = time.time()
        safe_name = Path(filename or "audio").name[:120] or "audio"
        with self._lock:
            self._prune_locked(now)
            active_count = sum(
                1 for rec in self._jobs.values() if rec.status in {"queued", "processing"}
            )
            if active_count >= self.max_active_jobs:
                raise JobQueueFullError(
                    "Too many active transcription jobs in queue. Please retry shortly."
                )
            rec = JobRecord(
                job_id=secrets.token_urlsafe(18),
                owner=owner,
                filename=safe_name,
                status="queued",
                stage="Queued for audio processing...",
                created_at=now,
                updated_at=now,
            )
            self._jobs[rec.job_id] = rec
            return replace(rec)

    def update_stage(
        self,
        job_id: str,
        stage: str,
        *,
        status: str = "processing",
        audio_stats: AudioStats | None = None,
    ) -> None:
        now = time.time()
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return
            rec.status = status
            rec.stage = stage
            rec.updated_at = now
            if audio_stats is not None:
                rec.audio_stats = audio_stats

    def complete_job(self, job_id: str, result: TranscribeResponse) -> None:
        now = time.time()
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return
            rec.status = "completed"
            rec.stage = "Complete"
            rec.updated_at = now
            rec.audio_stats = result.audio_stats
            rec.result = result
            rec.error = None
            self._jobs.move_to_end(job_id)
            self._prune_locked(now)

    def fail_job(self, job_id: str, error: str) -> None:
        now = time.time()
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return
            rec.status = "failed"
            rec.stage = "Failed"
            rec.updated_at = now
            rec.error = error
            self._jobs.move_to_end(job_id)
            self._prune_locked(now)

    def get_job(
        self,
        job_id: str,
        owner: str,
        *,
        consume: bool = False,
    ) -> JobRecord | None:
        if not job_id or len(job_id) > 64:
            return None
        now = time.time()
        with self._lock:
            self._prune_locked(now)
            rec = self._jobs.get(job_id)
            if rec is None or rec.owner != owner:
                return None
            snapshot = replace(rec)
            if consume and rec.status in {"completed", "failed"}:
                self._jobs.pop(job_id, None)
            return snapshot
