from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy import and_, delete, select

from auth.rbac import AccessDenied
from .database import Database, get_database
from .models import (
    DEFAULT_TENANT_ID,
    AnalysisProject,
    AnalysisRun,
    DatasetRecord,
    EvidenceRecord,
    InsightRecord,
    JobRecord,
    PlanStepRecord,
    ReportRecord,
    Tenant,
    ToolCallRecord,
    UserRecord,
)
from logs.telemetry import redact_value

_EVIDENCE_BOUND = dict(max_string=2000, max_items=50)
_ARGUMENT_BOUND = dict(max_string=500, max_items=20)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_safe(value: Any) -> Any:
    """Force any value into plain Python so it round-trips through the JSON column."""
    try:
        return json.loads(json.dumps(value, default=str))
    except (TypeError, ValueError):
        return str(value)


def _assert_in_scope(row: Any, *, tenant_id: Optional[str], created_by: Optional[str]) -> None:
    """Raise AccessDenied when a row lies outside the caller's tenant/ownership scope."""
    if row is None:
        raise AccessDenied("resource not found or not readable")
    if tenant_id is not None and row.tenant_id != tenant_id:
        raise AccessDenied("cross-tenant access is forbidden")
    if created_by is not None and row.created_by != created_by:
        raise AccessDenied("resource belongs to another user")


class ProjectRepository:
    """Relational storage for saved analysis projects (the ``analyses`` table).

    Mirrors the semantics of the original sqlite-only ``HistoryManager`` so the
    pre-existing database remains open readable with no data migration.
    """

    def __init__(self, database: Database | None = None) -> None:
        self.database = database or get_database()

    def create(
        self,
        project: Dict[str, Any],
        *,
        owner: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> str:
        project_id = project.get("id") or uuid.uuid4().hex
        created_at = project.get("created_at") or _utc_now()

        pinned = project.get("pinned")
        archived = project.get("archived")
        if pinned is None or archived is None:
            with self.database.session_scope() as session:
                existing = session.get(AnalysisProject, project_id)
            if existing is not None:
                pinned = existing.pinned if pinned is None else pinned
                archived = existing.archived if archived is None else archived
        pinned = bool(pinned)
        archived = bool(archived)

        with self.database.session_scope() as session:
            row = session.get(AnalysisProject, project_id)
            if row is None:
                row = AnalysisProject(id=project_id)
                session.add(row)
            row.name = project.get("name") or _readable_name(project.get("filename", "dataset"))
            row.filename = project.get("filename", "dataset")
            row.created_at = created_at
            row.rows = int(project.get("rows", 0))
            row.columns_count = int(project.get("columns", 0))
            row.status = project.get("status", "complete")
            row.payload = json.dumps(project, default=str)
            row.pinned = pinned
            row.archived = archived
            if row.created_by is None and owner is not None:
                row.created_by = owner
            if tenant_id is not None:
                row.tenant_id = tenant_id
            elif not row.tenant_id:
                row.tenant_id = DEFAULT_TENANT_ID
        return project_id

    def get(
        self,
        project_id: str,
        *,
        tenant_id: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        with self.database.session_scope() as session:
            row = session.get(AnalysisProject, project_id)
        if row is None:
            return None
        if tenant_id is not None and row.tenant_id != tenant_id:
            return None
        if created_by is not None and row.created_by != created_by:
            return None
        return json.loads(row.payload)

    def list(
        self,
        include_archived: bool = False,
        *,
        tenant_id: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        stmt = select(AnalysisProject)
        if not include_archived:
            stmt = stmt.where(AnalysisProject.archived.is_(False))
        if tenant_id is not None:
            stmt = stmt.where(AnalysisProject.tenant_id == tenant_id)
        if created_by is not None:
            stmt = stmt.where(AnalysisProject.created_by == created_by)
        stmt = stmt.order_by(AnalysisProject.pinned.desc(), AnalysisProject.created_at.desc())
        with self.database.session_scope() as session:
            rows = session.execute(stmt).scalars().all()
        return [
            {
                "id": row.id,
                "name": row.name,
                "filename": row.filename,
                "created_at": row.created_at,
                "rows": row.rows,
                "columns_count": row.columns_count,
                "status": row.status,
                "pinned": bool(row.pinned),
                "archived": bool(row.archived),
                "created_by": row.created_by,
                "tenant_id": row.tenant_id,
            }
            for row in rows
        ]

    def set_pinned(
        self,
        project_id: str,
        pinned: bool,
        *,
        tenant_id: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> None:
        with self.database.session_scope() as session:
            row = session.get(AnalysisProject, project_id)
            if row is not None:
                _assert_in_scope(row, tenant_id=tenant_id, created_by=created_by)
                row.pinned = bool(pinned)

    def set_archived(
        self,
        project_id: str,
        archived: bool,
        *,
        tenant_id: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> None:
        with self.database.session_scope() as session:
            row = session.get(AnalysisProject, project_id)
            if row is not None:
                _assert_in_scope(row, tenant_id=tenant_id, created_by=created_by)
                row.archived = bool(archived)

    def rename(
        self,
        project_id: str,
        name: str,
        *,
        tenant_id: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> None:
        with self.database.session_scope() as session:
            row = session.get(AnalysisProject, project_id)
            if row is not None:
                _assert_in_scope(row, tenant_id=tenant_id, created_by=created_by)
                row.name = name

    def delete(
        self,
        project_id: str,
        *,
        tenant_id: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> None:
        with self.database.session_scope() as session:
            if tenant_id is not None or created_by is not None:
                row = session.get(AnalysisProject, project_id)
                if row is not None:
                    _assert_in_scope(row, tenant_id=tenant_id, created_by=created_by)
                else:
                    return
            session.execute(delete(AnalysisProject).where(AnalysisProject.id == project_id))

    def clear(
        self,
        *,
        tenant_id: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> None:
        stmt = delete(AnalysisProject)
        if created_by is not None:
            stmt = stmt.where(AnalysisProject.created_by == created_by)
        if tenant_id is not None:
            stmt = stmt.where(AnalysisProject.tenant_id == tenant_id)
        with self.database.session_scope() as session:
            session.execute(stmt)


class DatasetRepository:
    """Metadata records for uploaded datasets; raw values stay in object storage."""

    def __init__(self, database: Database | None = None) -> None:
        self.database = database or get_database()

    def save(self, dataset_id: str, record: DatasetRecord) -> str:
        tenant = record.tenant_id or DEFAULT_TENANT_ID
        with self.database.session_scope() as session:
            row = session.get(DatasetRecord, (tenant, dataset_id))
            if row is None:
                row = DatasetRecord(tenant_id=tenant, dataset_id=dataset_id)
                session.add(row)
            for field in (
                "filename", "rows", "columns", "file_type", "checksum",
                "size_bytes", "storage_key", "storage_backend",
                "retention_expires_at", "created_at", "metadata_json",
                "created_by", "tenant_id",
            ):
                setattr(row, field, getattr(record, field))
            row.tenant_id = tenant
        return dataset_id

    def get(
        self,
        dataset_id: str,
        *,
        tenant_id: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        with self.database.session_scope() as session:
            if tenant_id is not None:
                row = session.get(DatasetRecord, (tenant_id, dataset_id))
            else:
                row = session.execute(
                    select(DatasetRecord)
                    .where(DatasetRecord.dataset_id == dataset_id)
                    .limit(1)
                ).scalar_one_or_none()
        if row is None:
            return None
        if tenant_id is not None and row.tenant_id != tenant_id:
            return None
        if created_by is not None and row.created_by != created_by:
            return None
        return {
            "dataset_id": row.dataset_id,
            "filename": row.filename,
            "rows": row.rows,
            "columns": row.columns,
            "file_type": row.file_type,
            "checksum": row.checksum,
            "size_bytes": row.size_bytes,
            "storage_key": row.storage_key,
            "storage_backend": row.storage_backend,
            "retention_expires_at": row.retention_expires_at,
            "created_at": row.created_at,
            "created_by": row.created_by,
            "tenant_id": row.tenant_id,
            "metadata": row.metadata_json,
        }

    def delete(
        self,
        dataset_id: str,
        *,
        tenant_id: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> None:
        with self.database.session_scope() as session:
            rows = session.execute(
                select(DatasetRecord).where(DatasetRecord.dataset_id == dataset_id)
            ).scalars().all()
            in_scope = [
                row
                for row in rows
                if (tenant_id is None or row.tenant_id == tenant_id)
                and (created_by is None or row.created_by == created_by)
            ]
            if (tenant_id is not None or created_by is not None) and rows and not in_scope:
                _assert_in_scope(rows[0], tenant_id=tenant_id, created_by=created_by)
            for row in in_scope:
                session.delete(row)

    def list_expired(
        self,
        cutoff: str,
        *,
        tenant_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        stmt = (
            select(DatasetRecord)
            .where(DatasetRecord.retention_expires_at.is_not(None))
            .where(DatasetRecord.retention_expires_at < cutoff)
        )
        if tenant_id is not None:
            stmt = stmt.where(DatasetRecord.tenant_id == tenant_id)
        with self.database.session_scope() as session:
            rows = session.execute(stmt).scalars().all()
        return [{"dataset_id": row.dataset_id, "storage_key": row.storage_key, "tenant_id": row.tenant_id} for row in rows]

    def list(
        self,
        limit: int = 50,
        *,
        tenant_id: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        stmt = select(DatasetRecord)
        if tenant_id is not None:
            stmt = stmt.where(DatasetRecord.tenant_id == tenant_id)
        if created_by is not None:
            stmt = stmt.where(DatasetRecord.created_by == created_by)
        stmt = stmt.order_by(DatasetRecord.created_at.desc()).limit(int(limit))
        with self.database.session_scope() as session:
            rows = session.execute(stmt).scalars().all()
        return [
            {
                "dataset_id": row.dataset_id,
                "filename": row.filename,
                "rows": row.rows,
                "columns": row.columns,
                "file_type": row.file_type,
                "created_at": row.created_at,
                "created_by": row.created_by,
                "tenant_id": row.tenant_id,
            }
            for row in rows
        ]


class RunRepository:
    """Persist completed analysis runs with plans, tool calls, and evidence."""

    def __init__(self, database: Database | None = None) -> None:
        self.database = database or get_database()

    def save(
        self,
        run: Dict[str, Any],
        insights: List[Dict[str, Any]] | None = None,
        *,
        owner: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> str:
        run_id = run.get("run_id") or uuid.uuid4().hex[:12]
        dataset_identifier = run.get("dataset_id") or ""
        plan = run.get("plan") or {}
        steps: List[Dict[str, Any]] = run.get("steps") or []
        metadata: Dict[str, Any] = run.get("metadata") or {}
        status = run.get("status") or "success"
        plan_kind = plan.get("kind") if isinstance(plan, dict) else None
        kind = run.get("kind") or plan_kind or "single"
        elapsed = float(metadata.get("elapsed") or run.get("elapsed") or 0.0)

        run_meta = {
            "steps_executed": metadata.get("steps_executed"),
            "max_steps": metadata.get("max_steps"),
            "truncated": bool(metadata.get("truncated")),
            "errors": list(metadata.get("errors") or []),
            "skipped": list(metadata.get("skipped") or []),
            "metric": metadata.get("metric"),
            "tool": metadata.get("tool") or run.get("tool"),
        }
        run_meta = {key: value for key, value in run_meta.items() if value not in (None, [], {})}

        with self.database.session_scope() as session:
            run_row = AnalysisRun(
                run_id=run_id,
                dataset_id=dataset_identifier,
                goal=redact_value(run.get("goal") or "", max_string=2000),
                status=status,
                kind=str(kind or "single"),
                created_at=run.get("created_at") or _utc_now(),
                elapsed=elapsed,
                created_by=owner,
                tenant_id=tenant_id or DEFAULT_TENANT_ID,
                metadata_json=_json_safe(redact_value(run_meta)),
            )
            session.add(run_row)

            plan_step_rows = plan.get("steps") or []
            for position, step in enumerate(plan_step_rows, start=1):
                session.add(
                    PlanStepRecord(
                        run_id=run_id,
                        position=position,
                        step_id=str(step.get("step_id") or ""),
                        tool=str(step.get("tool") or ""),
                        rationale=redact_value(step.get("rationale") or "", max_string=2000),
                        optional=bool(step.get("optional")),
                        depends_on=list(step.get("depends_on") or []) if not isinstance(step.get("depends_on"), str) else [step.get("depends_on")],
                    )
                )

            for position, step in enumerate(steps, start=1):
                observed = step.get("evidence")
                result_summary: Optional[Dict[str, Any]] = None
                if isinstance(observed, dict):
                    result_summary = {
                        "evidence_summary": observed.get("summary"),
                        "evidence_tool": observed.get("tool"),
                        "details": observed.get("details"),
                    }
                session.add(
                    ToolCallRecord(
                        run_id=run_id,
                        position=position,
                        step_id=str(step.get("step_id") or ""),
                        tool=str(step.get("tool") or ""),
                        arguments=_json_safe(redact_value(step.get("arguments") or {}, **_ARGUMENT_BOUND)),
                        status=str(step.get("status") or "error"),
                        execution_time=float(step.get("execution_time") or 0.0),
                        errors=[str(error) for error in (step.get("errors") or [])],
                        result_summary=_json_safe(redact_value(result_summary, **_EVIDENCE_BOUND)) if result_summary is not None else None,
                    )
                )

            for record in (run.get("evidence_ledger") or []):
                if not isinstance(record, dict):
                    continue
                session.add(
                    EvidenceRecord(
                        run_id=record.get("run_id") or run_id,
                        dataset_id=record.get("dataset_id") or dataset_identifier,
                        tool=str(record.get("tool") or ""),
                        claim=redact_value(record.get("claim") or "", max_string=2000),
                        parameters=_json_safe(redact_value(record.get("parameters") or {}, **_ARGUMENT_BOUND)),
                        columns=[str(column) for column in (record.get("columns") or [])],
                        rows_analyzed=int(record.get("rows_analyzed") or 0),
                        result=_json_safe(redact_value(record.get("result") or {}, **_EVIDENCE_BOUND)),
                        statistics=_json_safe(redact_value(record.get("statistics") or {}, **_EVIDENCE_BOUND)),
                        timestamp=record.get("timestamp") or _utc_now(),
                        limitations=[str(limit) for limit in (record.get("limitations") or [])],
                        source=str(record.get("source") or "deterministic_python"),
                        step_id=record.get("step_id"),
                    )
                )

            for insight in (insights or []):
                session.add(self._insight_record(insight, run_id, dataset_identifier))

        return run_id

    @staticmethod
    def _insight_record(insight: Dict[str, Any], run_id: str, dataset_identifier: str) -> InsightRecord:
        factors = insight.get("factors") or {}
        confidence = factors.get("confidence")
        if confidence is None:
            confidence = insight.get("confidence")
        try:
            confidence = float(confidence or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        return InsightRecord(
            run_id=run_id,
            dataset_id=dataset_identifier,
            title=redact_value(insight.get("title") or "", max_string=500),
            finding=redact_value(insight.get("finding") or "", max_string=2000),
            evidence=redact_value(str(insight.get("evidence") or ""), max_string=2000),
            confidence=min(1.0, max(0.0, confidence)),
            recommendation=redact_value(insight.get("recommendation") or "", max_string=2000),
            created_at=_utc_now(),
        )

    def get(
        self,
        run_id: str,
        *,
        tenant_id: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        with self.database.session_scope() as session:
            row = session.get(AnalysisRun, run_id)
            if row is None:
                return None
            if tenant_id is not None and row.tenant_id != tenant_id:
                return None
            if created_by is not None and row.created_by != created_by:
                return None
            plan_steps = session.execute(
                select(PlanStepRecord).where(PlanStepRecord.run_id == run_id).order_by(PlanStepRecord.position)
            ).scalars().all()
            tool_calls = session.execute(
                select(ToolCallRecord).where(ToolCallRecord.run_id == run_id).order_by(ToolCallRecord.position)
            ).scalars().all()
            evidence = session.execute(
                select(EvidenceRecord).where(EvidenceRecord.run_id == run_id)
            ).scalars().all()
            insights = session.execute(
                select(InsightRecord).where(InsightRecord.run_id == run_id)
            ).scalars().all()

        def _att(model_inst, fields: tuple) -> Dict[str, Any]:
            return {field: getattr(model_inst, field) for field in fields}

        return {
            "run_id": row.run_id,
            "dataset_id": row.dataset_id,
            "goal": row.goal,
            "status": row.status,
            "kind": row.kind,
            "created_at": row.created_at,
            "elapsed": row.elapsed,
            "metadata": row.metadata,
            "plan": {"kind": row.kind, "steps": [_att(p, ("position", "step_id", "tool", "rationale", "optional", "depends_on")) for p in plan_steps]},
            "tool_calls": [_att(t, ("position", "step_id", "tool", "arguments", "status", "execution_time", "errors", "result_summary")) for t in tool_calls],
            "evidence": [_att(e, ("tool", "claim", "parameters", "columns", "rows_analyzed", "result", "statistics", "limitations", "source", "step_id")) for e in evidence],
            "insights": [_att(i, ("title", "finding", "evidence", "confidence", "recommendation")) for i in insights],
        }


class JobRepository:
    """Durable lifecycle state for asynchronous analysis jobs."""

    STATUSES = ("pending", "running", "succeeded", "failed")

    def __init__(self, database: Database | None = None) -> None:
        self.database = database or get_database()

    def create(
        self,
        job_id: str,
        kind: str = "",
        input_metadata: Optional[Dict[str, Any]] = None,
        *,
        owner: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> str:
        with self.database.session_scope() as session:
            row = session.get(JobRecord, job_id)
            if row is None:
                row = JobRecord(job_id=job_id)
                session.add(row)
            row.kind = str(kind)
            row.status = "pending"
            row.progress = 0.0
            row.progress_message = ""
            row.input_metadata = _json_safe(redact_value(input_metadata or {}, **_ARGUMENT_BOUND))
            row.result_metadata = None
            row.error = ""
            row.created_at = _utc_now()
            row.started_at = None
            row.finished_at = None
            row.created_by = owner
            row.tenant_id = tenant_id or DEFAULT_TENANT_ID
        return job_id

    def get(
        self,
        job_id: str,
        *,
        tenant_id: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        with self.database.session_scope() as session:
            row = session.get(JobRecord, job_id)
        if row is None:
            return None
        if tenant_id is not None and row.tenant_id != tenant_id:
            return None
        if created_by is not None and row.created_by != created_by:
            return None
        return {
            "job_id": row.job_id,
            "kind": row.kind,
            "status": row.status,
            "progress": row.progress,
            "progress_message": row.progress_message,
            "input_metadata": row.input_metadata,
            "result_metadata": row.result_metadata,
            "error": row.error,
            "created_at": row.created_at,
            "started_at": row.started_at,
            "finished_at": row.finished_at,
        }

    def list_recent(
        self,
        limit: int = 25,
        kind: str = "",
        *,
        tenant_id: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        stmt = select(JobRecord)
        if kind:
            stmt = stmt.where(JobRecord.kind == kind)
        if tenant_id is not None:
            stmt = stmt.where(JobRecord.tenant_id == tenant_id)
        if created_by is not None:
            stmt = stmt.where(JobRecord.created_by == created_by)
        stmt = stmt.order_by(JobRecord.created_at.desc()).limit(int(limit))
        with self.database.session_scope() as session:
            rows = session.execute(stmt).scalars().all()
        return [
            {
                "job_id": row.job_id,
                "kind": row.kind,
                "status": row.status,
                "progress": row.progress,
                "progress_message": row.progress_message,
                "error": row.error,
                "created_at": row.created_at,
                "created_by": row.created_by,
                "tenant_id": row.tenant_id,
            }
            for row in rows
        ]

    def start(
        self,
        job_id: str,
        *,
        tenant_id: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> None:
        self._update(job_id, tenant_id=tenant_id, created_by=created_by, status="running", started_at=_utc_now())

    def set_progress(
        self,
        job_id: str,
        progress: float,
        message: str = "",
        *,
        tenant_id: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> None:
        self._update(
            job_id,
            tenant_id=tenant_id,
            created_by=created_by,
            progress=min(1.0, max(0.0, float(progress))),
            progress_message=str(message)[:510],
        )

    def succeed(
        self,
        job_id: str,
        result_metadata: Optional[Dict[str, Any]] = None,
        *,
        tenant_id: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> None:
        self._update(
            job_id,
            tenant_id=tenant_id,
            created_by=created_by,
            status="succeeded",
            progress=1.0,
            result_metadata=_json_safe(redact_value(result_metadata or {}, **_EVIDENCE_BOUND)),
            finished_at=_utc_now(),
        )

    def fail(
        self,
        job_id: str,
        error: str,
        *,
        tenant_id: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> None:
        self._update(
            job_id,
            tenant_id=tenant_id,
            created_by=created_by,
            status="failed",
            error=str(error)[:4000],
            finished_at=_utc_now(),
        )

    def delete(self, job_id: str) -> None:
        with self.database.session_scope() as session:
            session.execute(delete(JobRecord).where(JobRecord.job_id == job_id))

    def clear(self, *, tenant_id: Optional[str] = None, created_by: Optional[str] = None) -> None:
        stmt = delete(JobRecord)
        if tenant_id is not None:
            stmt = stmt.where(JobRecord.tenant_id == tenant_id)
        if created_by is not None:
            stmt = stmt.where(JobRecord.created_by == created_by)
        with self.database.session_scope() as session:
            session.execute(stmt)

    def _update(self, job_id: str, *, tenant_id: Optional[str] = None, created_by: Optional[str] = None, **fields: Any) -> None:
        with self.database.session_scope() as session:
            row = session.get(JobRecord, job_id)
            if row is None:
                return
            _assert_in_scope(row, tenant_id=tenant_id, created_by=created_by)
            for key, value in fields.items():
                if getattr(row, key) != value:
                    setattr(row, key, value)


class ReportRepository:
    """Records of generated HTML/PDF reports and their artifact paths."""

    def __init__(self, database: Database | None = None) -> None:
        self.database = database or get_database()

    def save(
        self,
        report: Dict[str, Any],
        *,
        owner: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> str:
        report_id = report.get("id") or uuid.uuid4().hex
        with self.database.session_scope() as session:
            row = session.get(ReportRecord, report_id)
            if row is None:
                row = ReportRecord(id=report_id)
                session.add(row)
            row.project_id = report.get("project_id")
            row.title = report.get("title") or "AI Data Analysis Report"
            row.dataset_name = report.get("dataset_name") or ""
            row.html_path = report.get("html_path") or ""
            row.pdf_path = report.get("pdf_path") or ""
            row.created_at = report.get("created_at") or _utc_now()
            row.created_by = owner
            row.tenant_id = tenant_id or DEFAULT_TENANT_ID
            row.metadata_json = redact_value(report.get("metadata") or {}, **_EVIDENCE_BOUND)
        return report_id

    def get(
        self,
        report_id: str,
        *,
        tenant_id: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        with self.database.session_scope() as session:
            row = session.get(ReportRecord, report_id)
        if row is None:
            return None
        if tenant_id is not None and row.tenant_id != tenant_id:
            return None
        if created_by is not None and row.created_by != created_by:
            return None
        return {
            "id": row.id,
            "project_id": row.project_id,
            "title": row.title,
            "dataset_name": row.dataset_name,
            "html_path": row.html_path,
            "pdf_path": row.pdf_path,
            "created_at": row.created_at,
            "created_by": row.created_by,
            "tenant_id": row.tenant_id,
            "metadata": row.metadata_json,
        }

    def list(
        self,
        limit: int = 50,
        *,
        tenant_id: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        stmt = select(ReportRecord)
        if tenant_id is not None:
            stmt = stmt.where(ReportRecord.tenant_id == tenant_id)
        if created_by is not None:
            stmt = stmt.where(ReportRecord.created_by == created_by)
        stmt = stmt.order_by(ReportRecord.created_at.desc()).limit(int(limit))
        with self.database.session_scope() as session:
            rows = session.execute(stmt).scalars().all()
        return [
            {
                "id": row.id,
                "project_id": row.project_id,
                "title": row.title,
                "dataset_name": row.dataset_name,
                "html_path": row.html_path,
                "pdf_path": row.pdf_path,
                "created_at": row.created_at,
                "created_by": row.created_by,
                "tenant_id": row.tenant_id,
            }
            for row in rows
        ]

    def delete(self, report_id: str, *, tenant_id: Optional[str] = None, created_by: Optional[str] = None) -> None:
        with self.database.session_scope() as session:
            if tenant_id is not None or created_by is not None:
                row = session.get(ReportRecord, report_id)
                if row is not None:
                    _assert_in_scope(row, tenant_id=tenant_id, created_by=created_by)
                else:
                    return
            session.execute(delete(ReportRecord).where(ReportRecord.id == report_id))


def _readable_name(filename: str) -> str:
    stem = Path(filename).stem.replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", stem).strip().title() or "Untitled Analysis"


class TenantRepository:
    """Organizations that own users and give tenancy its isolation boundary."""

    def __init__(self, database: Database | None = None) -> None:
        self.database = database or get_database()

    def get_or_create(self, tenant_id: str, name: str = "") -> str:
        with self.database.session_scope() as session:
            row = session.get(Tenant, tenant_id)
            if row is None:
                row = Tenant(tenant_id=tenant_id, name=name or "", created_at=_utc_now())
                session.add(row)
        return tenant_id

    def get(self, tenant_id: str) -> Optional[Dict[str, Any]]:
        with self.database.session_scope() as session:
            row = session.get(Tenant, tenant_id)
        if row is None:
            return None
        return {"tenant_id": row.tenant_id, "name": row.name, "created_at": row.created_at}

    def list(self) -> List[Dict[str, Any]]:
        with self.database.session_scope() as session:
            rows = session.execute(select(Tenant).order_by(Tenant.created_at)).scalars().all()
        return [{"tenant_id": row.tenant_id, "name": row.name, "created_at": row.created_at} for row in rows]


class UserRepository:
    """Authenticated users, their roles, and their tenant membership.

    ``get``/``list`` deliberately omit the password hash; the hash is exposed
    only through ``get_credentials`` used by the authentication boundary.
    """

    def __init__(self, database: Database | None = None) -> None:
        self.database = database or get_database()

    def create(
        self,
        *,
        username: str,
        password_hash: str,
        role: str,
        tenant_id: str = DEFAULT_TENANT_ID,
        display_name: str = "",
        user_id: Optional[str] = None,
    ) -> str:
        final_user_id = user_id or uuid.uuid4().hex
        with self.database.session_scope() as session:
            existing = session.execute(
                select(UserRecord).where(UserRecord.username == username)
            ).scalars().first()
            if existing is not None:
                raise ValueError(f"username already exists: {username}")
            session.add(UserRecord(
                user_id=final_user_id,
                tenant_id=tenant_id or DEFAULT_TENANT_ID,
                username=username,
                display_name=display_name or username,
                password_hash=password_hash,
                role=role,
                enabled=True,
                created_at=_utc_now(),
                last_login_at=None,
            ))
        return final_user_id

    def get(self, user_id: str) -> Optional[Dict[str, Any]]:
        with self.database.session_scope() as session:
            row = session.get(UserRecord, user_id)
        return self._public(row)

    def get_by_username(self, username: str) -> Optional[Dict[str, Any]]:
        with self.database.session_scope() as session:
            row = session.execute(
                select(UserRecord).where(UserRecord.username == username)
            ).scalars().first()
        return self._public(row)

    def get_credentials(self, username: str) -> Optional[Dict[str, Any]]:
        """Return credentials (including the password hash) for authentication only."""
        with self.database.session_scope() as session:
            row = session.execute(
                select(UserRecord).where(UserRecord.username == username)
            ).scalars().first()
        if row is None:
            return None
        return {
            "user_id": row.user_id,
            "tenant_id": row.tenant_id,
            "username": row.username,
            "display_name": row.display_name,
            "password_hash": row.password_hash,
            "role": row.role,
            "enabled": bool(row.enabled),
        }

    def list(self, *, tenant_id: Optional[str] = None) -> List[Dict[str, Any]]:
        stmt = select(UserRecord).order_by(UserRecord.username)
        if tenant_id is not None:
            stmt = stmt.where(UserRecord.tenant_id == tenant_id)
        with self.database.session_scope() as session:
            rows = session.execute(stmt).scalars().all()
        return [self._public(row) for row in rows]

    def touch_login(self, user_id: str) -> None:
        with self.database.session_scope() as session:
            row = session.get(UserRecord, user_id)
            if row is not None:
                row.last_login_at = _utc_now()

    def set_role(self, user_id: str, role: str) -> None:
        with self.database.session_scope() as session:
            row = session.get(UserRecord, user_id)
            if row is not None:
                row.role = role

    def set_enabled(self, user_id: str, enabled: bool) -> None:
        with self.database.session_scope() as session:
            row = session.get(UserRecord, user_id)
            if row is not None:
                row.enabled = bool(enabled)

    def delete(self, user_id: str) -> None:
        with self.database.session_scope() as session:
            session.execute(delete(UserRecord).where(UserRecord.user_id == user_id))

    @staticmethod
    def _public(row: Optional[UserRecord]) -> Optional[Dict[str, Any]]:
        if row is None:
            return None
        return {
            "user_id": row.user_id,
            "tenant_id": row.tenant_id,
            "username": row.username,
            "display_name": row.display_name,
            "role": row.role,
            "enabled": bool(row.enabled),
            "created_at": row.created_at,
            "last_login_at": row.last_login_at,
        }


__all__ = [
    "DatasetRepository",
    "JobRepository",
    "ProjectRepository",
    "ReportRepository",
    "RunRepository",
    "TenantRepository",
    "UserRepository",
]