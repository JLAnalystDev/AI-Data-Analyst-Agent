"""Stage runner and pipeline instrumentations for the Phase 22 benchmarks.

Each stage is timed with ``time.perf_counter`` and its peak working-set growth
tracked with :class:`MemorySampler`. Stages mirror the exact functions the
production app calls (loader, profiler, quality, statistics + inference,
visualization, report payload + generation, LLM gate, agent background job).
Memory is the max per-stage peak; total run time is the sum of stage times.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

STAGE_ORDER = (
    "load",
    "profile",
    "quality",
    "statistics",
    "inference",
    "visualization",
    "context",
    "report_payload",
    "report_pdf",
    "llm",
    "agent",
)


def measure_stage(name: str, fn: Callable[[], Any], sampler_interval: float = 0.02) -> Dict[str, Any]:
    """Run ``fn`` once, timing it and sampling its peak memory growth."""
    gc.collect()
    from benchmarks.memory import MemorySampler

    sampler = MemorySampler(interval=sampler_interval)
    sampler.start()
    started = time.perf_counter()
    result = fn()
    elapsed = time.perf_counter() - started
    peak_bytes = sampler.stop()
    return {"stage": name, "elapsed_seconds": elapsed, "peak_memory_delta_bytes": peak_bytes, "result": result}


class StubInsightsClient:
    """Deterministic stand-in for the LLM summarizer used in agent benchmarks.

    The real ``OpenAIAnalysisClient`` is only exercised when ``--live-llm`` is
    used with an ``OPENAI_API_KEY`` configured; live LLM latency is dominated
    by network round-trips and is constant relative to row count.
    """

    def summarize_analysis(self, context: Any) -> str:
        return (
            "Benchmark insight summary. The deterministic pipeline completed and "
            "generated a verifiable report; live LLM latency is reported separately."
        )


def run_all_stages(
    df: Any,
    csv_path: Path,
    workdir: Path,
    insights_client: Any = None,
    include_agent: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Run every measurable stage once against ``df`` and return the timings."""
    from analyzer.inferential import correlation_significance, discover_statistical_opportunities
    from analyzer.loader import build_ai_context
    from analyzer.profiler import profile_dataset
    from analyzer.quality import run_quality_checks
    from analyzer.statistics import build_stats_table, describe_numeric_columns, profit_metrics
    from analyzer.visualization import build_visualizations
    from benchmarks.datagen import read_csv
    from reports.generator import ReportGenerator
    from services.reporting_service import build_report_payload

    stages: Dict[str, Dict[str, Any]] = {}

    stages["load"] = measure_stage("load", lambda: read_csv(csv_path))
    df = stages["load"]["result"]

    stages["profile"] = measure_stage("profile", lambda: profile_dataset(df))
    profile = stages["profile"]["result"]

    stages["quality"] = measure_stage("quality", lambda: run_quality_checks(df))
    issues = stages["quality"]["result"]

    def _statistics():
        result_stats = describe_numeric_columns(df)
        result_stats.update(profit_metrics(df))
        return {"stats": result_stats, "table": build_stats_table(df)}

    stages["statistics"] = measure_stage("statistics", _statistics)
    stats = stages["statistics"]["result"]["stats"]

    numeric_subset = df.select_dtypes(include="number").iloc[:, :6]
    stages["inference"] = measure_stage(
        "inference",
        lambda: (correlation_significance(numeric_subset), discover_statistical_opportunities(df)),
    )

    stages["visualization"] = measure_stage("visualization", lambda: build_visualizations(df))
    charts = stages["visualization"]["result"]

    stages["context"] = measure_stage(
        "context", lambda: build_ai_context(df, profile, {"issues": issues}, stats, charts)
    )
    context = stages["context"]["result"]

    stages["report_payload"] = measure_stage(
        "report_payload",
        lambda: build_report_payload(
            df=df,
            dataset_name=csv_path.name,
            profile=profile,
            issues=issues,
            stats=stats,
            insights="Stub narrative used by the benchmark report.",
        ),
    )
    payload = stages["report_payload"]["result"]
    stages["report_pdf"] = measure_stage(
        "report_pdf", lambda: ReportGenerator(output_dir=workdir / "reports").generate(payload)
    )

    # The production pipeline (services/analysis_jobs.py) builds the AI context
    # ONCE and passes it to the summarizer; the LLM stage must therefore time
    # only the summarizer call, not rebuild context (that would double-count).
    def _llm():
        client = insights_client or StubInsightsClient()
        return client.summarize_analysis(context)

    stages["llm"] = measure_stage("llm", _llm)

    if include_agent:
        content = csv_path.read_bytes()
        from services.analysis_service import SAFETY_CONFIG

        size_mb = len(content) / 1_000_000
        if size_mb > SAFETY_CONFIG.max_file_size_mb:
            stages["agent"] = {
                "stage": "agent",
                "elapsed_seconds": None,
                "peak_memory_delta_bytes": None,
                "result": None,
                "skipped": f"file size {size_mb:.1f} MB exceeds the {SAFETY_CONFIG.max_file_size_mb} MB product upload cap",
            }
            return stages

        def _agent():
            from history import HistoryManager
            from persistence.database import Database
            from persistence.storage import LocalDatasetStore
            from services.analysis_jobs import build_analysis_job
            from services.persistence_service import PersistenceService

            database = Database(f"sqlite:///{workdir / f'agent_{len(df)}_bench.db'}")
            persistence = PersistenceService(database=database, store=LocalDatasetStore(workdir / "raw"))
            history = HistoryManager(database=persistence.database)
            task = build_analysis_job(
                csv_path.name,
                content,
                history=history,
                persistence=persistence,
                insights_client=insights_client or StubInsightsClient(),
            )
            return task(lambda progress, message: None)

        stages["agent"] = measure_stage("agent", _agent)

    return stages


def totals(stages: Dict[str, Dict[str, Any]]) -> Dict[str, float]:
    """Derive total run time (sum of measured stages) and peak memory (max over stages).

    Stages marked ``skipped`` (e.g. the agent at data volumes the production
    upload cap rejects) are excluded: a skipped stage is not an execution.
    """
    measured = [stage for stage in stages.values() if not stage.get("skipped")]
    elapsed = sum(stage["elapsed_seconds"] for stage in measured if stage.get("elapsed_seconds") is not None)
    peak_bytes = max(
        (stage["peak_memory_delta_bytes"] for stage in measured if stage["peak_memory_delta_bytes"] is not None),
        default=0,
    )
    return {"total_run_seconds": elapsed, "peak_memory_delta_bytes": peak_bytes}