from __future__ import annotations

from typing import Any, Dict, List, Optional

from sqlalchemy import Boolean, Float, Integer, JSON, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Declarative base shared by every persistence model."""


DEFAULT_TENANT_ID = "default"


class Tenant(Base):
    """An organization that groups users and isolates their data (Phase 19)."""

    __tablename__ = "tenants"

    tenant_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(256), nullable=False, default="")
    created_at: Mapped[str] = mapped_column(String(64), nullable=False)


class UserRecord(Base):
    """An authenticated user with a role, scoped to exactly one tenant."""

    __tablename__ = "users"

    user_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True, default=DEFAULT_TENANT_ID)
    username: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    display_name: Mapped[str] = mapped_column(String(256), nullable=False, default="")
    password_hash: Mapped[str] = mapped_column(String(512), nullable=False, default="")
    role: Mapped[str] = mapped_column(String(32), nullable=False, default="viewer")
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[str] = mapped_column(String(64), nullable=False)
    last_login_at: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)


class AnalysisProject(Base):
    """Relational record for one saved analysis project (formerly the analyses table).

    The table name and column layout intentionally match the pre-existing
    ``analyses`` table so existing databases open and migrate without a rebuild.
    """

    __tablename__ = "analyses"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(512), nullable=False)
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    created_at: Mapped[str] = mapped_column(String(64), nullable=False)
    rows: Mapped[int] = mapped_column(Integer, nullable=False)
    columns_count: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(64), nullable=False)
    payload: Mapped[str] = mapped_column(Text, nullable=False)
    pinned: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    archived: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_by: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    tenant_id: Mapped[str] = mapped_column(String(64), nullable=False, default=DEFAULT_TENANT_ID, index=True)


class DatasetRecord(Base):
    """Metadata for one uploaded dataset; raw cell values live in the object store."""

    __tablename__ = "datasets"

    dataset_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    columns: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    file_type: Mapped[str] = mapped_column(String(32), nullable=False, default="csv")
    checksum: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    storage_key: Mapped[str] = mapped_column(String(512), nullable=False, default="")
    storage_backend: Mapped[str] = mapped_column(String(64), nullable=False, default="local")
    retention_expires_at: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    created_at: Mapped[str] = mapped_column(String(64), nullable=False)
    metadata_json: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_by: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    tenant_id: Mapped[str] = mapped_column(String(64), nullable=False, default=DEFAULT_TENANT_ID, index=True)


class AnalysisRun(Base):
    """One completed analysis run plus bounded orchestration metadata."""

    __tablename__ = "analysis_runs"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    goal: Mapped[str] = mapped_column(Text, nullable=False, default="")
    status: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    kind: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    created_at: Mapped[str] = mapped_column(String(64), nullable=False)
    elapsed: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    metadata_json: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_by: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    tenant_id: Mapped[str] = mapped_column(String(64), nullable=False, default=DEFAULT_TENANT_ID, index=True)


class PlanStepRecord(Base):
    """One step of a persisted analysis plan."""

    __tablename__ = "plan_steps"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    position: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    step_id: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    tool: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    rationale: Mapped[str] = mapped_column(Text, nullable=False, default="")
    optional: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    depends_on: Mapped[List[str]] = mapped_column(JSON, nullable=False, default=list)


class ToolCallRecord(Base):
    """One tool execution observed during a run."""

    __tablename__ = "tool_calls"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    position: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    step_id: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    tool: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    arguments: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    status: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    execution_time: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    errors: Mapped[List[str]] = mapped_column(JSON, nullable=False, default=list)
    result_summary: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)


class EvidenceRecord(Base):
    """One deterministic claim/evidence pair from a run's evidence ledger."""

    __tablename__ = "evidence_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    dataset_id: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    tool: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    claim: Mapped[str] = mapped_column(Text, nullable=False, default="")
    parameters: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    columns: Mapped[List[str]] = mapped_column(JSON, nullable=False, default=list)
    rows_analyzed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    result: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    statistics: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    timestamp: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    limitations: Mapped[List[str]] = mapped_column(JSON, nullable=False, default=list)
    source: Mapped[str] = mapped_column(String(64), nullable=False, default="deterministic_python")
    step_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)


class InsightRecord(Base):
    """One persisted insight with its evidence text and ranking metadata."""

    __tablename__ = "insights"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    dataset_id: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    title: Mapped[str] = mapped_column(String(512), nullable=False, default="")
    finding: Mapped[str] = mapped_column(Text, nullable=False, default="")
    evidence: Mapped[str] = mapped_column(Text, nullable=False, default="")
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    recommendation: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[str] = mapped_column(String(64), nullable=False)


class JobRecord(Base):
    """Lifecycle state for one asynchronous analysis job.

    Status transitions: ``pending`` -> ``running`` -> ``succeeded``/``failed``.
    The relational row is the durable source of truth; a background worker
    updates it so the Streamlit UI can poll without blocking on the pipeline.
    """

    __tablename__ = "jobs"

    job_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    kind: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    status: Mapped[str] = mapped_column(String(64), nullable=False, default="pending")
    progress: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    progress_message: Mapped[str] = mapped_column(String(512), nullable=False, default="")
    input_metadata: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    result_metadata: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    error: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[str] = mapped_column(String(64), nullable=False)
    started_at: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    finished_at: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    created_by: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    tenant_id: Mapped[str] = mapped_column(String(64), nullable=False, default=DEFAULT_TENANT_ID, index=True)


class ReportRecord(Base):
    """Record of a generated HTML/PDF report and where its files live."""

    __tablename__ = "reports"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    project_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    title: Mapped[str] = mapped_column(String(512), nullable=False, default="")
    dataset_name: Mapped[str] = mapped_column(String(512), nullable=False, default="")
    html_path: Mapped[str] = mapped_column(String(1024), nullable=False, default="")
    pdf_path: Mapped[str] = mapped_column(String(1024), nullable=False, default="")
    created_at: Mapped[str] = mapped_column(String(64), nullable=False)
    metadata_json: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_by: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    tenant_id: Mapped[str] = mapped_column(String(64), nullable=False, default=DEFAULT_TENANT_ID, index=True)