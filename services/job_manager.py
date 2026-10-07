"""In-process asynchronous job runner with durable job state.

The Streamlit process is a single, trusted unit: the heavy analysis pipeline
(parsing, profiling, LLM summarization) is dispatched to a small thread pool
while the UI thread returns immediately and polls a persistent ``jobs`` row.
This keeps large analyses from blocking the UI without introducing
distributed infrastructure that this deployment has no evidence it needs.
"""

from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Optional

from persistence.database import Database, get_database
from persistence.repositories import JobRepository

Task = Callable[[Callable[[float, str], None]], Any]

JOB_TERMINAL_STATUSES = ("succeeded", "failed")


def _owner_id(owner: Any) -> Optional[str]:
    if owner is None:
        return None
    if hasattr(owner, "user_id"):
        return owner.user_id
    return str(owner)


class JobManager:
    """Submit callable tasks to a bounded worker pool and persist their state.

    The durable row in ``jobs`` is the source of truth the UI polls. A job's
    rich result object (which may hold a pandas DataFrame) is retained in
    memory only; the relational row stores compact, JSON-safe result metadata
    so recovery after a restart is a reload, never a lost answer.
    """

    def __init__(
        self,
        database: Database | None = None,
        max_workers: int = 2,
    ) -> None:
        self.database = database or get_database()
        self.repository = JobRepository(self.database)
        self.database.create_all()
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="analyst-job")
        self._results: Dict[str, Any] = {}
        self._lock = threading.Lock()

    def submit(
        self,
        kind: str,
        task: Task,
        *,
        input_metadata: Optional[Dict[str, Any]] = None,
        owner: Any = None,
        tenant_id: Optional[str] = None,
    ) -> str:
        job_id = uuid.uuid4().hex[:16]
        self.repository.create(
            job_id,
            kind=kind,
            input_metadata=input_metadata,
            owner=_owner_id(owner),
            tenant_id=tenant_id,
        )
        self._executor.submit(self._run, job_id, kind, task, owner, tenant_id)
        return job_id

    def status(
        self,
        job_id: str,
        *,
        tenant_id: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Return the current job row merged with any in-memory result.

        When ``tenant_id``/``created_by`` are supplied the row must belong to
        that scope or ``None`` is returned (the caller is denied the job).
        """
        row = self.repository.get(job_id, tenant_id=tenant_id, created_by=created_by)
        if row is None:
            return None
        with self._lock:
            result = self._results.get(job_id)
        merged = dict(row)
        merged["result"] = result
        return merged

    def wait_for(
        self,
        job_id: str,
        timeout: float = 30.0,
        *,
        tenant_id: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Block until a job reaches a terminal state or ``timeout`` elapses."""
        deadline = time.monotonic() + timeout
        while True:
            status = self.status(job_id, tenant_id=tenant_id, created_by=created_by)
            if status is None or status["status"] in JOB_TERMINAL_STATUSES:
                return status
            if time.monotonic() >= deadline:
                return status
            time.sleep(0.05)

    def shutdown(self, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait)

    # -- internals ---------------------------------------------------------

    def _run(self, job_id: str, kind: str, task: Task, owner: Any, tenant_id: Optional[str]) -> None:
        self.repository.start(job_id, tenant_id=tenant_id, created_by=_owner_id(owner))

        def progress(fraction: float, message: str = "") -> None:
            self.repository.set_progress(job_id, fraction, message, tenant_id=tenant_id, created_by=_owner_id(owner))

        try:
            result = task(progress)
            with self._lock:
                self._results[job_id] = result
            result_metadata = self._result_metadata(result)
            self.repository.succeed(job_id, result_metadata=result_metadata, tenant_id=tenant_id, created_by=_owner_id(owner))
        except Exception as exc:
            self.repository.fail(job_id, f"{type(exc).__name__}: {exc}", tenant_id=tenant_id, created_by=_owner_id(owner))

    @staticmethod
    def _result_metadata(result: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(result, dict):
            return None
        keys = (
            "file_key",
            "project_id",
            "dataset_id",
            "rows",
            "columns",
            "insights",
            "filename",
        )
        return {key: value for key, value in result.items() if key in keys and value is not None}


__all__ = ["JobManager", "JOB_TERMINAL_STATUSES", "Task"]