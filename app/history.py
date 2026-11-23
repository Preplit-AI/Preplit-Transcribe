from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

from app.schemas import TestRunItem, TranscribeResponse


class TestHistoryStore:
    # only used by the test UI (turned off in prod API mode)
    __test__ = False  # stop pytest from trying to run this class as tests

    def __init__(self, ttl_seconds: int = 3600, max_items: int = 20) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_items = max_items
        self._items: OrderedDict[str, TestRunItem] = OrderedDict()
        self._lock = threading.Lock()

    def _prune_locked(self, now: float) -> None:
        expired_keys = [
            key
            for key, item in self._items.items()
            if (now - item.created_at) >= self.ttl_seconds
        ]
        for key in expired_keys:
            self._items.pop(key, None)

    def add(self, filename: str, result: TranscribeResponse) -> TestRunItem:
        now = time.time()
        safe_name = Path(filename or "audio").name[:120] or "audio"
        item = TestRunItem(
            id=uuid.uuid4().hex[:12],
            created_at=now,
            filename=safe_name,
            result=result,
        )
        with self._lock:
            self._prune_locked(now)
            self._items[item.id] = item
            while len(self._items) > self.max_items:
                self._items.popitem(last=False)
        return item

    def list_recent(self) -> list[TestRunItem]:
        now = time.time()
        with self._lock:
            self._prune_locked(now)
            return list(reversed(self._items.values()))

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
