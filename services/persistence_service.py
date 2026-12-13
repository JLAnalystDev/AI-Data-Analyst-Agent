from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from persistence.database import Database, get_database
from persistence.models import DatasetRecord
from persistence.repositories import (
    DatasetRepository,
    ProjectRepository,
    ReportRepository,
    RunRepository,
)
from persistence.retention import enforce_retention, resolve_retention_days
from persistence.storage import DatasetStore, LocalDatasetStore


class PersistenceService:
    """Production-ready persistence facade over relational metadata + object storage.

    Callers interact with this single service; it owns the database, the local
    object store for large dataset files, and every repository that maps the
    agent's run artifacts into relational rows.
    """

    def __init__(
        self,
        database: Database | None = None,
        store: DatasetStore | None = None,
        *,
        retention_days: Optional[int] = None,
    ) -> None:
        self.database = database or get_database()
        self.store = store or LocalDatasetStore()
        self.retention_days = resolve_retention_days(retention_days)

        self.projects = ProjectRepository(self.database)
        self.datasets = DatasetRepository(self.database)
        self.runs = RunRepository(self.database)
        self.reports = ReportRepository(self.database)

        self.database.create_all()

    # --- Analysis projects -------------------------------------------------

    def save_project(
        self,
        project: Dict[str, Any],
        *,
        owner: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> str:
        return self.projects.create(project, owner=owner, tenant_id=tenant_id)

    # --- Dataset objects + metadata ---------------------------------------

    def save_dataset(
        self,
        dataset_id: str,
        filename: str,
        payload: bytes,
        *,
        rows: int = 0,
        columns: int = 0,
        file_type: str = "csv",
        metadata: Optional[Dict[str, Any]] = None,
        retention_days: Optional[int] = None,
        owner: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> str:
        """Persist raw dataset bytes in object storage and a bounded metadata row."""
        if not isinstance(payload, (bytes, bytearray)):
            raise TypeError("dataset payload must be bytes")
        suffix = ".csv" if file_type in {"csv", "tsv"} else ".xlsx" if file_type in {"xlsx", "xls"} else ".csv"
        storage_key = self.store.save(dataset_id, bytes(payload), suffix=suffix, tenant_id=tenant_id)
        record = DatasetRecord(
            dataset_id=dataset_id,
            filename=filename,
            rows=int(rows),
            columns=int(columns),
            file_type=file_type,
            checksum=hashlib.sha256(bytes(payload)).hexdigest(),
            size_bytes=len(payload),
            storage_key=storage_key,
            storage_backend=self.store.backend,
            retention_expires_at=self._expiry(retention_days),
            created_at=self._now(),
            created_by=owner,
            tenant_id=tenant_id or "default",
            metadata_json=metadata or {},
        )
        return self.datasets.save(dataset_id, record)

    def _expiry(self, retention_days: Optional[int]) -> Optional[str]:
        days = resolve_retention_days(self.retention_days if retention_days is None else retention_days)
        if days <= 0:
            return None
        return (datetime.now(timezone.utc) + timedelta(days=days)).isoformat()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    # --- Analysis runs ------------------------------------------------------

    def save_run(
        self,
        run: Dict[str, Any],
        insights: Optional[List[Dict[str, Any]]] = None,
        *,
        owner: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> str:
        return self.runs.save(run, insights=insights, owner=owner, tenant_id=tenant_id)

    # --- Reports -------------------------------------------------------------

    def save_report(
        self,
        report: Dict[str, Any],
        *,
        owner: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> str:
        return self.reports.save(report, owner=owner, tenant_id=tenant_id)

    # --- Retention -----------------------------------------------------------

    def enforce_retention(self) -> List[str]:
        return enforce_retention(self.database, self.store, self.retention_days)