from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import List, Optional

from .database import Database, get_database
from .repositories import DatasetRepository
from .storage import DatasetStore, LocalDatasetStore

DEFAULT_RETENTION_DAYS = 30


def resolve_retention_days(retention_days: Optional[int] = None) -> Optional[int]:
    """Resolve the raw-data retention window in days, or None to keep indefinitely."""
    if retention_days is not None:
        return max(0, int(retention_days))
    env_days = os.getenv("DATASET_RETENTION_DAYS")
    if env_days:
        try:
            return max(0, int(env_days))
        except (TypeError, ValueError):
            return DEFAULT_RETENTION_DAYS
    return DEFAULT_RETENTION_DAYS


def enforce_retention(
    database: Database | None = None,
    store: DatasetStore | None = None,
    retention_days: Optional[int] = None,
    *,
    tenant_id: Optional[str] = None,
) -> List[str]:
    """Delete dataset objects and metadata whose retention window has lapsed.

    When ``tenant_id`` is given only datasets of that tenant are eligible, so
    retention can be run per-tenant without crossing isolation boundaries.
    Returns the dataset_ids that were purged. Objects backing datasets without
    a retention deadline are never touched.
    """
    db = database or get_database()
    storage = store or LocalDatasetStore()
    days = resolve_retention_days(retention_days)
    if days <= 0:
        return []
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()

    repo = DatasetRepository(db)
    expired = repo.list_expired(cutoff, tenant_id=tenant_id)
    purged: List[str] = []
    for item in expired:
        dataset_id = item["dataset_id"]
        try:
            storage.delete(dataset_id, tenant_id=item.get("tenant_id"))
        except Exception:
            pass
        repo.delete(dataset_id, tenant_id=item.get("tenant_id"))
        purged.append(dataset_id)
    return purged


__all__ = ["DEFAULT_RETENTION_DAYS", "enforce_retention", "resolve_retention_days"]