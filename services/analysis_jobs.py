"""Dataset analysis, packaged as a background job.

The pipeline mirrors the synchronous upload flow exactly (bounded dataset
loading, profile/quality/stats/charts, AI insight summarization, project and
dataset persistence) but runs on a worker thread through :class:`JobManager`
so the Streamlit UI stays responsive while the analysis runs.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from agent.evidence import dataset_id
from agent.insights import InsightEngine
from agent.validation import ClaimValidator
from agent.llm_client import parse_ai_response
from analyzer.loader import DatasetSafetyConfig, build_ai_context
from services.analysis_service import SAFETY_CONFIG, analyze_dataframe, create_analysis_project, load_dataset_file
from services.dataset_cache import cache_scope, cached_analysis, content_digest

Progress = Callable[[float, str], None]


class JobUpload:
    """Minimal file-like wrapper around raw upload bytes for the loader."""

    def __init__(self, filename: str, content: bytes) -> None:
        self.name = filename
        self._content = content

    def read(self) -> bytes:
        return self._content


def file_key(filename: str, content: bytes) -> str:
    import hashlib

    return hashlib.sha256((filename + str(len(content))).encode() + content).hexdigest()


def build_analysis_job(
    filename: str,
    content: bytes,
    *,
    history: Any,
    persistence: Any,
    insights_client: Any,
    config: Optional[DatasetSafetyConfig] = None,
    owner: Any = None,
) -> Callable[[Progress], Dict[str, Any]]:
    """Return a callable that runs the full upload pipeline with progress updates.

    The returned task's result contains the parsed dataframe (kept in memory),
    the JSON-safe ``analysis`` dict, the AI insights text, and the created
    project/dataset identifiers used by the UI to recover after a restart.
    When ``owner`` (a :class:`auth.Principal`) is given, the created project
    and dataset rows are attributed to that user and tenant so isolation is
    enforced in the background worker exactly as in-session.
    """
    safety_config = config or SAFETY_CONFIG
    key = file_key(filename, content)
    owner_id = owner.user_id if owner is not None and hasattr(owner, "user_id") else owner
    tenant_id = owner.tenant_id if owner is not None and hasattr(owner, "tenant_id") else None

    scope = cache_scope(owner) if owner is not None else "local:local"
    digest = content_digest(content)

    def _task(progress: Progress) -> Dict[str, Any]:
        progress(0.10, "Validating dataset...")
        if safety_config is SAFETY_CONFIG:
            cached = cached_analysis(scope, digest, filename, content)
            df = cached["df"]
            analysis = cached["analysis"]
        else:
            df = load_dataset_file(JobUpload(filename, content), config=safety_config)
            progress(0.30, "Profiling dataset structure...")
            analysis = analyze_dataframe(df, config=safety_config)
        progress(0.50, "Building AI context...")
        context = build_ai_context(
            df,
            analysis.profile,
            {"issues": analysis.issues},
            analysis.stats,
            analysis.charts,
        )
        progress(0.60, "Discovering deterministic insights...")
        insight_engine = InsightEngine(top_k=10)
        insight_result = insight_engine.discover(df)
        deterministic_insights = insight_result.get("insights", [])
        evidence_ledger = insight_result.get("evidence_ledger", [])
        # Generate narrative summary from deterministic insights
        deterministic_summary = insight_result.get("summary", "")
        
        progress(0.70, "Generating AI narrative...")
        llm_insights_text = insights_client.summarize_analysis(context)
        
        # Try to parse LLM insights as structured claims for validation
        llm_claims = []
        validation_report = None
        try:
            parsed_cards = parse_ai_response(llm_insights_text)
            if parsed_cards:
                llm_claims = [
                    {
                        "finding": card.finding,
                        "title": card.title,
                        "evidence": card.evidence,
                        "confidence": card.confidence,
                    }
                    for card in parsed_cards
                ]
                # Validate LLM claims against deterministic evidence
                validator = ClaimValidator()
                validation_report = validator.validate_claims(llm_claims, evidence_ledger)
        except Exception:
            # If parsing fails, treat as unstructured narrative
            pass
        
        # Use deterministic insights as primary, LLM as supplementary narrative
        combined_insights = deterministic_summary if deterministic_summary else llm_insights_text
        
        progress(0.85, "Saving analysis and dataset...")
        payload_id = dataset_id(df)
        project = create_analysis_project(filename, df, analysis, combined_insights)
        project["dataset_checksum"] = digest
        project["dataset_id"] = payload_id
        project_id = history.create_analysis(project, owner=owner_id, tenant_id=tenant_id)
        persistence.save_dataset(
            dataset_id=payload_id,
            filename=filename,
            payload=content,
            rows=int(analysis.profile.get("rows", len(df))),
            columns=int(analysis.profile.get("columns", len(df.columns))),
            file_type=Path(filename).suffix.lstrip(".").lower() or "csv",
            owner=owner_id,
            tenant_id=tenant_id,
        )
        progress(1.00, "Analysis complete")
        return {
            "file_key": key,
            "filename": filename,
            "df": df,
            "analysis": {
                "profile": analysis.profile,
                "issues": analysis.issues,
                "stats": analysis.stats,
                "charts": analysis.charts,
            },
            "insights": combined_insights,
            "deterministic_insights": deterministic_insights,
            "evidence_ledger": evidence_ledger,
            "llm_claims": llm_claims,
            "claim_validation": validation_report.as_dicts() if validation_report else [],
            "project_id": project_id,
            "dataset_id": payload_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

    return _task


__all__ = [
    "JobUpload",
    "build_analysis_job",
    "file_key",
]