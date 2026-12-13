from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Optional, Protocol, Union

DEFAULT_STORAGE_DIR = "data/raw"


def resolve_storage_dir(storage_dir: Optional[Union[str, Path]] = None) -> Path:
    """Return the local object-storage root (default: ``data/raw``)."""
    if storage_dir is not None:
        return Path(storage_dir)
    env_dir = os.getenv("DATASET_STORAGE_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(DEFAULT_STORAGE_DIR)


def _safe_tenant(tenant_id: Optional[str]) -> Optional[str]:
    """Return a filesystem-safe tenant folder name, or None for legacy layout."""
    if not tenant_id:
        return None
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(tenant_id))
    return cleaned or None


class DatasetStore(Protocol):
    """Interface for dataset object storage. Backends may be local or remote."""

    def save(
        self,
        dataset_id: str,
        payload: bytes,
        suffix: str = ".csv",
        *,
        tenant_id: Optional[str] = None,
    ) -> str:
        """Persist raw bytes for ``dataset_id`` and return a storage key."""

    def load(self, dataset_id: str, *, tenant_id: Optional[str] = None) -> Optional[bytes]:
        """Return the stored bytes for ``dataset_id`` or ``None``."""

    def delete(self, dataset_id: str, *, tenant_id: Optional[str] = None) -> bool:
        """Remove the stored object; return True if something was removed."""

    def exists(self, dataset_id: str, *, tenant_id: Optional[str] = None) -> bool:
        """Whether a stored object exists for ``dataset_id``."""


class LocalDatasetStore:
    """Flat-file object store under a local directory.

    Layout is ``<root>/<tenant_id>/<dataset_id>/dataset.<ext>`` so uploads are
    separated by organization. When ``tenant_id`` is omitted the legacy flat
    layout ``<root>/<dataset_id>/`` is used, keeping pre-existing objects
    reachable.
    """

    backend = "local"

    def __init__(self, storage_dir: Optional[Union[str, Path]] = None) -> None:
        self.root = resolve_storage_dir(storage_dir)

    def _object_dirs(self, dataset_id: str, tenant_id: Optional[str] = None) -> list[Path]:
        """Candidate object dirs, most specific first.

        With ``tenant_id`` only that organization's folder is searched. Without
        it the legacy flat layout is checked first, then every tenant folder,
        so pre-tenancy callers still resolve stored objects.
        """
        tenant = _safe_tenant(tenant_id)
        if tenant:
            # Tenant folder first, then the legacy flat layout as fallback.
            return [self.root / tenant / dataset_id, self.root / dataset_id]
        dirs = [self.root / dataset_id]
        if self.root.exists():
            dirs.extend(sorted(self.root.glob(f"*/{dataset_id}")))
        return dirs

    def _candidates(self, obj_dir: Path) -> list[Path]:
        return [obj_dir / "dataset.csv", obj_dir / "dataset.xlsx", obj_dir / "dataset.xls"]

    def _find_path(self, dataset_id: str, tenant_id: Optional[str] = None) -> Optional[Path]:
        for obj_dir in self._object_dirs(dataset_id, tenant_id):
            path = next((c for c in self._candidates(obj_dir) if c.exists()), None)
            if path is not None:
                return path
        return None

    def save(
        self,
        dataset_id: str,
        payload: bytes,
        suffix: str = ".csv",
        *,
        tenant_id: Optional[str] = None,
    ) -> str:
        obj_dir = self._object_dirs(dataset_id, tenant_id)[0]
        obj_dir.mkdir(parents=True, exist_ok=True)
        target = obj_dir / ("dataset" + suffix)
        target.write_bytes(payload)
        return str(target)

    def load(self, dataset_id: str, *, tenant_id: Optional[str] = None) -> Optional[bytes]:
        path = self._find_path(dataset_id, tenant_id)
        if path is None:
            return None
        return path.read_bytes()

    def read_csv(self, dataset_id: str, *, tenant_id: Optional[str] = None) -> Optional[Path]:
        """Return the path to the stored CSV object, or None."""
        if not self.exists(dataset_id, tenant_id=tenant_id):
            return None
        return self.path_to(dataset_id, tenant_id=tenant_id)

    def path_to(self, dataset_id: str, *, tenant_id: Optional[str] = None) -> Optional[Path]:
        """Return the path of the stored object for ``dataset_id``, or None."""
        return self._find_path(dataset_id, tenant_id)

    def delete(self, dataset_id: str, *, tenant_id: Optional[str] = None) -> bool:
        removed = False
        for obj_dir in self._object_dirs(dataset_id, tenant_id):
            if obj_dir.exists():
                shutil.rmtree(obj_dir, ignore_errors=True)
                removed = True
        return removed

    def exists(self, dataset_id: str, *, tenant_id: Optional[str] = None) -> bool:
        return self._find_path(dataset_id, tenant_id) is not None
