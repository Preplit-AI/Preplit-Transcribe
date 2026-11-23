from __future__ import annotations

import asyncio
import logging
import re
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config

from app.config import Settings

logger = logging.getLogger(__name__)

_URL_QUERY_PATTERN = re.compile(r"(https?://[^\s\"'<>?]+)\?[^\s\"'<>]+")
_MIME_BY_SUFFIX = {
    ".ogg": "audio/ogg",
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".webm": "audio/webm",
}


class StorageConfigurationError(Exception):
    pass


class StorageError(Exception):
    pass


@dataclass(frozen=True)
class UploadedAudioObject:
    key: str
    presigned_url: str
    expires_at_epoch: int


def redact_url_secrets(text: str) -> str:
    return _URL_QUERY_PATTERN.sub(r"\1?[REDACTED]", text)


def _build_r2_client(settings: Settings) -> Any:
    try:
        cfg = Config(
            signature_version="s3v4",
            connect_timeout=15,
            read_timeout=120,
            retries={"max_attempts": 1, "mode": "standard"},
            s3={"addressing_style": "path"},
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        )
    except TypeError:
        cfg = Config(
            signature_version="s3v4",
            connect_timeout=15,
            read_timeout=120,
            retries={"max_attempts": 1, "mode": "standard"},
            s3={"addressing_style": "path"},
        )

    return boto3.client(
        service_name="s3",
        endpoint_url=settings.effective_r2_endpoint_url,
        aws_access_key_id=settings.r2_access_key_id.strip(),
        aws_secret_access_key=settings.r2_secret_access_key.strip(),
        region_name="auto",
        config=cfg,
    )


class R2AudioStorage:
    # temp audio expires after 1h via R2 lifecycle rules, plus we delete right after modal finishes
    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self.settings = settings
        self.bucket_name = settings.r2_bucket_name.strip()
        self.key_prefix = settings.r2_key_prefix
        self.ttl_seconds = settings.r2_object_ttl_seconds
        self._client = client
        self._client_lock = threading.Lock()

    @property
    def is_configured(self) -> bool:
        if self._client is not None and self.bucket_name:
            return True
        return bool(
            self.settings.effective_r2_endpoint_url
            and self.settings.r2_access_key_id.strip()
            and self.settings.r2_secret_access_key.strip()
            and self.bucket_name
        )

    def _get_client(self) -> Any:
        if not self.is_configured:
            raise StorageConfigurationError(
                "Cloudflare R2 storage is not configured "
                "(set R2_ACCOUNT_ID or R2_ENDPOINT_URL, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, and R2_BUCKET_NAME)."
            )
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    self._client = _build_r2_client(self.settings)
        return self._client

    def _upload_and_presign_sync(self, file_path: Path) -> UploadedAudioObject:
        client = self._get_client()
        ext = file_path.suffix.lower() or ".bin"
        key = f"{self.key_prefix}{uuid.uuid4().hex}{ext}"
        content_type = _MIME_BY_SUFFIX.get(ext, "application/octet-stream")
        expires_dt = datetime.now(timezone.utc) + timedelta(seconds=self.ttl_seconds)
        expires_epoch = int(expires_dt.timestamp())

        uploaded = False
        try:
            with file_path.open("rb") as fh:
                client.put_object(
                    Bucket=self.bucket_name,
                    Key=key,
                    Body=fh,
                    ContentType=content_type,
                    Expires=expires_dt,
                    Metadata={"expires-at": str(expires_epoch)},
                )
            uploaded = True
            presigned_url = client.generate_presigned_url(
                ClientMethod="get_object",
                Params={"Bucket": self.bucket_name, "Key": key},
                ExpiresIn=self.ttl_seconds,
            )
            return UploadedAudioObject(
                key=key,
                presigned_url=presigned_url,
                expires_at_epoch=expires_epoch,
            )
        except Exception as exc:
            if uploaded:
                try:
                    client.delete_object(Bucket=self.bucket_name, Key=key)
                except Exception:
                    pass
            raise StorageError(
                f"Failed to upload audio to Cloudflare R2: {redact_url_secrets(str(exc))}"
            ) from exc

    async def upload_and_presign(self, file_path: Path) -> UploadedAudioObject:
        if not self.is_configured:
            raise StorageConfigurationError(
                "Cloudflare R2 storage is not configured "
                "(set R2_ACCOUNT_ID or R2_ENDPOINT_URL, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, and R2_BUCKET_NAME)."
            )
        return await asyncio.to_thread(self._upload_and_presign_sync, file_path)

    def _delete_object_sync(self, key: str) -> bool:
        try:
            client = self._get_client()
            client.delete_object(Bucket=self.bucket_name, Key=key)
            return True
        except Exception as exc:
            logger.warning(
                "Failed to delete R2 object %s: %s",
                key,
                redact_url_secrets(str(exc)),
            )
            return False

    async def delete_object(self, key: str) -> bool:
        if not key or not self.is_configured:
            return False
        return await asyncio.to_thread(self._delete_object_sync, key)

    def _sweep_expired_sync(self) -> int:
        if not self.is_configured or not self.key_prefix:
            return 0

        client = self._get_client()
        now = datetime.now(timezone.utc)
        expired_keys: list[dict[str, str]] = []
        continuation_token: str | None = None

        while True:
            kwargs: dict[str, Any] = {
                "Bucket": self.bucket_name,
                "Prefix": self.key_prefix,
            }
            if continuation_token:
                kwargs["ContinuationToken"] = continuation_token

            resp = client.list_objects_v2(**kwargs)
            for item in resp.get("Contents", []) or []:
                key = item.get("Key")
                last_modified = item.get("LastModified")
                if not key or not isinstance(last_modified, datetime):
                    continue
                if last_modified.tzinfo is None:
                    last_modified = last_modified.replace(tzinfo=timezone.utc)
                age_seconds = (now - last_modified).total_seconds()
                if age_seconds >= self.ttl_seconds:
                    expired_keys.append({"Key": key})

            if not resp.get("IsTruncated"):
                break
            continuation_token = resp.get("NextContinuationToken")
            if not continuation_token:
                break

        deleted = 0
        for idx in range(0, len(expired_keys), 1000):
            batch = expired_keys[idx : idx + 1000]
            client.delete_objects(
                Bucket=self.bucket_name,
                Delete={"Objects": batch, "Quiet": True},
            )
            deleted += len(batch)

        if deleted > 0:
            logger.info("Swept %d expired R2 audio object(s) under %s", deleted, self.key_prefix)
        return deleted

    async def sweep_expired_objects(self) -> int:
        return await asyncio.to_thread(self._sweep_expired_sync)
