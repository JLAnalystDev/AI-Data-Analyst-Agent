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


class DatasetStore(Protocol):
    """Interface for dataset object storage. Backends may be local or remote."""

    def save(self, dataset_id: str, payload: bytes, suffix: str = ".csv") -> str:
        """Persist raw bytes for ``dataset_id`` and return a storage key."""

    def load(self, dataset_id: str) -> Optional[bytes]:
        """Return the stored bytes for ``dataset_id`` or ``None``."""

    def delete(self, dataset_id: str) -> bool:
        """Remove the stored object; return True if something was removed."""

    def exists(self, dataset_id: str) -> bool:
        """Whether a stored object exists for ``dataset_id``."""


class LocalDatasetStore:
    """Flat-file object store under a local directory, one folder per dataset."""

    backend = "local"

    def __init__(self, storage_dir: Optional[Union[str, Path]] = None) -> None:
        self.root = resolve_storage_dir(storage_dir)

    def _object_path(self, dataset_id: str) -> Path:
        return self.root / dataset_id

    def save(self, dataset_id: str, payload: bytes, suffix: str = ".csv") -> str:
        obj_dir = self._object_path(dataset_id)
        obj_dir.mkdir(parents=True, exist_ok=True)
        target = obj_dir / ("dataset" + suffix)
        target.write_bytes(payload)
        return str(target)

    def load(self, dataset_id: str) -> Optional[bytes]:
        obj_dir = self._object_path(dataset_id)
        if not obj_dir.exists():
            return None
        candidates = [obj_dir / "dataset.csv", obj_dir / "dataset.xlsx", obj_dir / "dataset.xls"]
        path = next((candidate for candidate in candidates if candidate.exists()), None)
        if path is None:
            return None
        return path.read_bytes()

    def read_csv(self, dataset_id: str) -> Optional[Path]:
        """Return the path to the stored CSV object, or None."""
        if not self.exists(dataset_id):
            return None
        return self.path_to(dataset_id)

    def path_to(self, dataset_id: str) -> Optional[Path]:
        """Return the path of the stored object for ``dataset_id``, or None."""
        obj_dir = self._object_path(dataset_id)
        if not obj_dir.exists():
            return None
        candidates = [obj_dir / "dataset.csv", obj_dir / "dataset.xlsx", obj_dir / "dataset.xls"]
        return next((candidate for candidate in candidates if candidate.exists()), None)

    def delete(self, dataset_id: str) -> bool:
        obj_dir = self._object_path(dataset_id)
        if not obj_dir.exists():
            return False
        shutil.rmtree(obj_dir, ignore_errors=True)
        return True

    def exists(self, dataset_id: str) -> bool:
        return self.path_to(dataset_id) is not None