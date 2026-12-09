"""Asynchronous background job queue for batch multi-view annotation pipelines."""

from __future__ import annotations

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional


class BackgroundJobManager:
    """ThreadPool-backed job tracker for non-blocking annotation runs."""

    def __init__(self, max_workers: int = 2) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}

    def submit(self, fn: Callable[..., Dict[str, Any]], *args: Any, **kwargs: Any) -> str:
        job_id = uuid.uuid4().hex[:12]
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._jobs[job_id] = {
                "job_id": job_id,
                "status": "queued",
                "created_at": now,
                "updated_at": now,
                "result": None,
                "error": None,
            }

        def _runner() -> None:
            self._update(job_id, status="running")
            try:
                res = fn(*args, **kwargs)
                self._update(job_id, status="completed", result=res)
            except Exception as exc:  # pragma: no cover - defensive path
                self._update(job_id, status="failed", error=str(exc))

        self._executor.submit(_runner)
        return job_id

    def _update(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(fields)
                self._jobs[job_id]["updated_at"] = datetime.now(timezone.utc).isoformat()

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            item = self._jobs.get(job_id)
            return dict(item) if item is not None else None

    def list_jobs(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return {k: dict(v) for k, v in self._jobs.items()}
