"""User-scoped caching for dataset loading, profiling, and Excel conversion.

Everything here is keyed by ``(scope, content digest)`` where ``scope`` is
``"<tenant_id>:<user_id>"`` — two users or organizations can never share a
cache entry even when they upload byte-identical files.

Each content digest gets its own ``st.cache_data`` partition (the decorated
function's ``__qualname__`` embeds the digest), so deleting one analysis can
evict exactly that file's cached frame, analysis, and Parquet bytes without
touching anyone else's entries. ``max_entries`` bounds memory per partition.

Excel workbooks are converted to Parquet exactly once per content digest and
the Parquet bytes are stored under ``data/processed/`` so later loads (and
later app restarts) read the compact columnar file instead of re-parsing the
workbook.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any, Callable, Dict

import pandas as pd
import streamlit as st

from analyzer.loader import finalize_dataset, load_dataset, read_excel_frame
from services.analysis_service import SAFETY_CONFIG, analyze_dataframe

_PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

_MAX_FRAME_ENTRIES = 10
_MAX_PARQUET_ENTRIES = 50


class _BytesUpload:
    """File-like wrapper so ``load_dataset`` can consume raw upload bytes."""

    def __init__(self, filename: str, content: bytes) -> None:
        self.name = filename
        self._content = content

    def read(self) -> bytes:
        return self._content

    def seek(self, *args: Any) -> None:
        pass


def content_digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def cache_scope(principal: Any) -> str:
    """Isolation key for caches: tenant + user, never shared across orgs."""
    tenant = getattr(principal, "tenant_id", None) or "local"
    user = getattr(principal, "user_id", None) or getattr(principal, "username", None) or "local"
    return f"{tenant}:{user}"


def _parquet_path(digest: str) -> Path:
    return _PROCESSED_DIR / f"{digest}.parquet"


# kind -> digest -> CachedFunc. One cache partition per (kind, digest) so a
# single file's entries can be cleared without flushing the whole cache.
_REGISTRY: Dict[str, Dict[str, Any]] = {}


def _per_digest(kind: str, digest: str, max_entries: int, builder: Callable[..., Any]) -> Any:
    registry = _REGISTRY.setdefault(kind, {})
    fn = registry.get(digest)
    if fn is None:
        def raw(scope: str, digest: str, filename: str, payload: bytes) -> Any:
            return builder(scope, digest, filename, payload)

        raw.__module__ = __name__
        raw.__qualname__ = f"{kind}_{digest[:24]}"
        raw.__name__ = raw.__qualname__
        fn = st.cache_data(show_spinner=False, max_entries=max_entries)(raw)
        registry[digest] = fn
    return fn


def _build_parquet(scope: str, digest: str, filename: str, payload: bytes) -> bytes:
    """Return Parquet bytes for an Excel upload, converting once per digest."""
    path = _parquet_path(digest)
    if path.exists():
        return path.read_bytes()
    raw = read_excel_frame(payload, filename)
    buffer = io.BytesIO()
    raw.to_parquet(buffer, index=False)
    data = buffer.getvalue()
    _PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return data


def _build_frame(scope: str, digest: str, filename: str, payload: bytes) -> pd.DataFrame:
    """Load an uploaded dataset (CSV direct, Excel via the Parquet cache)."""
    if Path(filename).suffix.lower() == ".csv":
        return load_dataset(_BytesUpload(filename, payload), config=SAFETY_CONFIG)
    parquet_bytes = _per_digest("parquet", digest, _MAX_PARQUET_ENTRIES, _build_parquet)(
        scope, digest, filename, payload
    )
    df = pd.read_parquet(io.BytesIO(parquet_bytes))
    return finalize_dataset(df, filename, SAFETY_CONFIG)


def _build_analysis(scope: str, digest: str, filename: str, payload: bytes) -> Dict[str, Any]:
    """Load + profile + quality + stats + charts in one cached step."""
    df = _per_digest("frame", digest, _MAX_FRAME_ENTRIES, _build_frame)(scope, digest, filename, payload)
    analysis = analyze_dataframe(df, config=SAFETY_CONFIG)
    return {"df": df, "analysis": analysis}


def cached_frame(scope: str, digest: str, filename: str, payload: bytes) -> pd.DataFrame:
    """Load an uploaded dataset, cached per user scope and content digest."""
    return _per_digest("frame", digest, _MAX_FRAME_ENTRIES, _build_frame)(scope, digest, filename, payload)


def cached_analysis(scope: str, digest: str, filename: str, payload: bytes) -> Dict[str, Any]:
    """Load + profile + quality + stats + charts in one cached step."""
    return _per_digest("analysis", digest, _MAX_FRAME_ENTRIES, _build_analysis)(scope, digest, filename, payload)


def release_dataset_artifacts(project: Dict[str, Any], referenced: bool = False) -> None:
    """Remove the Parquet copy and cached results for a deleted analysis.

    ``referenced`` must be True when another saved analysis (for any user in
    the tenant) points at the same file content — the shared Parquet file and
    cache entries are kept in that case. Projects saved before the checksum
    was recorded simply skip cleanup.
    """
    digest = project.get("dataset_checksum")
    if not digest or referenced:
        return
    try:
        _parquet_path(digest).unlink(missing_ok=True)
    except OSError:
        pass
    for kind in ("frame", "analysis", "parquet"):
        fn = _REGISTRY.get(kind, {}).get(digest)
        if fn is not None:
            try:
                fn.clear()
            except Exception:
                pass


__all__ = [
    "cache_scope",
    "cached_analysis",
    "cached_frame",
    "content_digest",
    "release_dataset_artifacts",
]
