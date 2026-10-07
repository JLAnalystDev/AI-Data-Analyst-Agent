"""One-pass sub-step profiler for the heavyweight benchmark stages.

Loads a generated CSV and times, per sub-step, the exact functions the
report/context/quality/inference stages invoke (without editing any analyzer
code). Output is printed live (flushed), saved to
``<workdir>/profile_<scale>.json``, and printed as a sorted table.

Mitigations for the 10M-row workload: results are discarded as they are timed
(no accumulation of heavyweight objects), ``gc.collect()`` runs between groups,
and ``--only <group>`` limits a run to a single group so each 10M probe keeps a
small memory footprint. CSV files already present in ``<workdir>`` are reused.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

TIMINGS: List[Dict[str, Any]] = []


def _out(label: str, elapsed: float) -> None:
    TIMINGS.append({"label": label, "elapsed_seconds": elapsed})
    print(f"  done {label}: {elapsed:.3f}s", flush=True)


def _timed(label: str, fn: Callable[[], Any]) -> Any:
    started = time.perf_counter()
    try:
        return fn()
    finally:
        _out(label, time.perf_counter() - started)


def _gc() -> None:
    gc.collect()


def _cprofile(label: str, fn: Callable[[], Any]) -> Any:
    """Run one sub-step under cProfile and persist the top cumulative-time entries.

    Wall-clock sub-step timing says *which* call is slow; only cProfile says
    *which line inside it* is slow. That distinction is what turned "the segment
    scan is heavy" into "the segment scan builds one dict per group and then
    throws away all but two".
    """
    import cProfile
    import io
    import pstats

    profiler = cProfile.Profile()
    result = profiler.runcall(fn)
    buffer = io.StringIO()
    stats = pstats.Stats(profiler, stream=buffer)
    stats.sort_stats("cumulative")
    stats.print_stats(30)

    out_path = WORKDIR / f"cprofile_{SCALE}_{label.replace('.', '_')}.json"
    entries = []
    for func, (cc, nc, tt, ct, _callers) in stats.stats.items():
        entries.append(
            {
                "file": func[0],
                "line": func[1],
                "function": func[2],
                "primitive_calls": nc,
                "total_calls": cc,
                "tottime": round(tt, 4),
                "cumtime": round(ct, 4),
            }
        )
    entries.sort(key=lambda item: item["cumtime"], reverse=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"scale": SCALE, "substep": label, "top_cumulative": entries[:40]}, indent=2),
        encoding="utf-8",
    )
    print(f"\ncProfile for {label}:\n{buffer.getvalue()}", flush=True)
    print(f"Written to {out_path}", flush=True)
    return result


# Populated in main() so _cprofile can name its artifact without threading state.
SCALE = 0
WORKDIR = Path(".")


def main(argv: List[str] | None = None) -> int:
    global SCALE, WORKDIR

    parser = argparse.ArgumentParser(description="Sub-step profiler for heavy benchmark stages")
    parser.add_argument("--scale", type=int, default=10_000_000)
    parser.add_argument("--workdir", type=Path, default=Path("benchmarks/work"))
    parser.add_argument("--force", action="store_true", help="regenerate the CSV even if it exists")
    parser.add_argument(
        "--only",
        choices=["load", "profile", "quality", "stats", "inference", "context", "report", "visualization"],
        action="append",
        help="run only this group (repeatable); default is all groups",
    )
    parser.add_argument(
        "--cprofile",
        metavar="SUBSTEP",
        help=(
            "run the named sub-step under cProfile and write the top cumulative-time "
            "entries to <workdir>/cprofile_<scale>_<substep>.json; e.g. "
            "--only report --cprofile report.build_report_payload. This is the tool "
            "that localized the _scan_segments contribution-dict tail (O4)."
        ),
    )
    args = parser.parse_args(argv)

    workdir = args.workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    SCALE, WORKDIR = args.scale, workdir
    csv_path = workdir / f"rows_{args.scale}.csv"
    if args.force or not csv_path.exists():
        from benchmarks.datagen import synthesize_df, write_csv

        print(f"Generating {args.scale:,} rows…", flush=True)
        synthetic = synthesize_df(args.scale)
        write_csv(synthetic, csv_path)
        del synthetic
        _gc()

    from analyzer.inferential import correlation_significance, discover_statistical_opportunities
    from analyzer.loader import build_ai_context, detect_pii_like_fields
    from analyzer.profiler import profile_dataset
    from analyzer.quality import check_duplicates, generate_duplicate_quality_checks, run_quality_checks
    from analyzer.statistics import build_stats_table, describe_numeric_columns, profit_metrics
    from reports.generator import ReportGenerator
    from services.reporting_service import build_report_payload
    from benchmarks.datagen import read_csv

    only = set(args.only or [])
    cprofile_label = args.cprofile
    cprofiled: List[str] = []

    def step(label: str, fn: Callable[[], Any]) -> Any:
        """Time a sub-step, optionally under cProfile when it is the target."""
        if cprofile_label == label:
            cprofiled.append(label)
            return _cprofile(label, fn)
        return _timed(label, fn)

    df = step("load", lambda: read_csv(csv_path))

    profile: Dict[str, Any] = {}
    issues: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {}
    charts: List[Dict[str, Any]] = []

    if "profile" in only or not only:
        profile = _timed("profile_dataset", lambda: profile_dataset(df))
    _gc()

    if "quality" in only or not only:
        issues = _timed("quality.run_quality_checks", lambda: run_quality_checks(df))
        _timed("quality.missing.isna_sum", lambda: df.isna().sum().to_dict())
        _timed("quality.check_duplicates", lambda: check_duplicates(df))
        _timed("quality.generate_duplicate_quality_checks", lambda: generate_duplicate_quality_checks(df))
        _timed("quality.columns.duplicated", lambda: df.columns.duplicated().any())
    _gc()

    if "stats" in only or not only:
        describe = _timed("statistics.describe_numeric_columns", lambda: describe_numeric_columns(df))
        profits = _timed("statistics.profit_metrics", lambda: profit_metrics(df))
        stats = {**describe, **profits}
        _timed("statistics.build_stats_table", lambda: build_stats_table(df))
    _gc()

    if "inference" in only or not only:
        numeric_subset = df.select_dtypes(include="number").iloc[:, :6]
        _timed("inference.correlation_significance", lambda: correlation_significance(numeric_subset))
        _timed("inference.discover_statistical_opportunities", lambda: discover_statistical_opportunities(df))
    _gc()

    if "visualization" in only or not only:
        from analyzer.visualization import build_visualizations

        charts = _timed("visualization.build_visualizations", lambda: build_visualizations(df))
    _gc()

    if "context" in only or not only:
        if not profile:
            profile = profile_dataset(df)
        _timed("context.column_nunique_loop", lambda: [int(df[c].nunique(dropna=True)) for c in df.columns])
        _timed("context.detect_pii_like_fields", lambda: detect_pii_like_fields(df))
        _timed(
            "context.build_ai_context",
            lambda: build_ai_context(df, profile, {"issues": issues}, stats, charts),
        )
    _gc()

    if "report" in only or not only:
        from analyzer.insights import (
            _scan_associations,
            _scan_distributions,
            _scan_missingness,
            _scan_movements,
            _scan_outliers,
            _scan_quality,
            _scan_segments,
        )

        if not profile:
            profile = profile_dataset(df)
        if not issues:
            issues = run_quality_checks(df)
        if not stats:
            describe = describe_numeric_columns(df)
            stats = {**describe, **profit_metrics(df)}

        step("report.scan_movements", lambda: _scan_movements(df))
        _gc()
        step("report.scan_associations", lambda: _scan_associations(df))
        _gc()
        step("report.scan_outliers", lambda: _scan_outliers(df))
        _gc()
        step("report.scan_missingness", lambda: _scan_missingness(df))
        _gc()
        step("report.scan_segments", lambda: _scan_segments(df))
        _gc()
        step("report.scan_distributions", lambda: _scan_distributions(df))
        _gc()
        step("report.scan_quality", lambda: _scan_quality(df))
        _gc()

        payload = step(
            "report.build_report_payload",
            lambda: build_report_payload(
                df=df,
                dataset_name=csv_path.name,
                profile=profile,
                issues=issues,
                stats=stats,
                insights="Profiler stub narrative.",
            ),
        )
        _gc()
        step(
            "report.reportlab_generate",
            lambda: ReportGenerator(output_dir=workdir / "reports").generate(payload),
        )
        _gc()

    if cprofile_label and cprofile_label not in cprofiled:
        print(
            f"--cprofile {cprofile_label!r} did not match a sub-step executed by this run. "
            f"Valid targets with --only report: "
            f"report.scan_movements, report.scan_associations, report.scan_outliers, "
            f"report.scan_missingness, report.scan_segments, report.scan_distributions, "
            f"report.scan_quality, report.build_report_payload, report.reportlab_generate.",
            flush=True,
        )
        return 2

    sorted_timings = sorted(TIMINGS, key=lambda item: item["elapsed_seconds"], reverse=True)
    print("\nSorted timings:", flush=True)
    for item in sorted_timings:
        print(f"{item['elapsed_seconds']:>10.3f}s  {item['label']}", flush=True)

    output = {"scale": args.scale, "csv": str(csv_path), "timings": TIMINGS}
    out_path = workdir / f"profile_{args.scale}.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Written to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())