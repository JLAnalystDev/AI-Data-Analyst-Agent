"""Algorithm A/B micro-benchmark for the Phase 22 report-payload optimization.

Times the PRE-optimization segment scan (kept verbatim below as the "A" variant)
against the current one ("B") on the same in-memory DataFrame, alternating order
(A,B,B,A) so per-process drift and machine load cannot skew the ratio. The whole
report payload is then measured the same way, with the "A" implementation injected
by patching the module attribute ``analyzer.insights`` looks up at call time, so
no application file is modified and the "before" payload is produced by the real
``build_report_payload``.

Bottleneck: ``_scan_segments`` materialised one contribution dict per group even
though only the two largest groups are ever read. On the benchmark schema the
"Order ID" dimension holds one group per row, so a 10M-row pass built 10M dicts
per metric.

Outputs are asserted equal (wall-clock timestamps excluded) *before* anything is
timed, so a timing number is only ever reported for a behaviour-preserving change.

Usage:
    python -m benchmarks.ab_report --scale 1000000
    python -m benchmarks.ab_report --scale 10000000

Output is written to ``<workdir>/phase22_ab_report.json``.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

import analyzer.insights as insights  # noqa: E402
from benchmarks.datagen import read_csv  # noqa: E402


def _scan_segments_before(df: pd.DataFrame) -> List[insights.InsightCandidate]:
    """Verbatim pre-optimization segment scan (one contribution dict per group)."""
    candidates: List[insights.InsightCandidate] = []
    dimensions = insights._categorical_cols(df)[: insights.MAX_DIMENSIONS]
    metrics = insights._numeric_cols(df)[: insights.MAX_METRICS]
    for dimension in dimensions:
        if not metrics:
            break
        try:
            grouped = df.groupby(dimension, dropna=False)[metrics].sum()
        except Exception:
            continue
        for metric in metrics:
            try:
                series = grouped[metric].sort_values(ascending=False)
                total = float(series.sum())
                contributions = [
                    {
                        "group": str(group),
                        "value": float(value),
                        "contribution_pct": (float(value) / total * 100) if total else 0.0,
                    }
                    for group, value in series.items()
                ]
            except Exception:
                continue
            if not contributions:
                continue
            top = contributions[0]
            second = contributions[1] if len(contributions) > 1 else None
            top_share = float(top["contribution_pct"])
            second_share = float(second["contribution_pct"]) if second else 0.0
            if top_share >= insights.CONCENTRATION_MIN_SHARE:
                candidates.append(
                    insights.InsightCandidate(
                        class_="concentration", metric=metric, dimension=dimension, period=None,
                        title=f"{top['group']} alone holds {top_share:.1f}% of total {metric}",
                        finding=(
                            f"{dimension} is concentrated: {top['group']} accounts for "
                            f"{top_share:.1f}% of total {metric} "
                            f"({round(second_share, 1):.1f}% for the next largest group)."
                        ),
                        evidence={"dimension": dimension, "metric": metric, "top_group": str(top["group"]),
                                  "top_share_pct": round(top_share, 2),
                                  "second_group": str(second["group"]) if second else None,
                                  "second_share_pct": round(second_share, 2), "basis": "total_share"},
                        magnitude=insights._clamp(top_share / 100.0),
                    )
                )
            gap = top_share - second_share
            if gap >= insights.SEGMENT_MIN_GAP:
                candidates.append(
                    insights.InsightCandidate(
                        class_="segment_difference", metric=metric, dimension=dimension, period=None,
                        title=f"{top['group']} leads {dimension} for {metric} by {gap:.1f} points",
                        finding=(
                            f"Across {dimension}, {top['group']} drives {top_share:.1f}% of {metric} "
                            f"versus {second_share:.1f}% for {second['group'] if second else 'the next group'} "
                            f"({gap:.1f} percentage-point gap)."
                        ),
                        evidence={"dimension": dimension, "metric": metric, "top_group": str(top["group"]),
                                  "top_share_pct": round(top_share, 2),
                                  "second_group": str(second["group"]) if second else None,
                                  "second_share_pct": round(second_share, 2), "gap_pct": round(gap, 2),
                                  "basis": "total_share"},
                        magnitude=insights._clamp(gap / 100.0),
                    )
                )
    return candidates


@contextlib.contextmanager
def before_segment_scan() -> Iterator[None]:
    previous = insights._scan_segments
    insights._scan_segments = _scan_segments_before
    try:
        yield
    finally:
        insights._scan_segments = previous


def _time(fn, *args) -> Dict[str, Any]:
    """Time one call and sample the peak working-set growth it caused."""
    from benchmarks.memory import MemorySampler

    gc.collect()
    sampler = MemorySampler(interval=0.02)
    sampler.start()
    started = time.perf_counter()
    fn(*args)
    elapsed = time.perf_counter() - started
    peak = sampler.stop()
    return {"seconds": elapsed, "peak_bytes": peak}


def _time_before(fn, *args) -> Dict[str, Any]:
    with before_segment_scan():
        return _time(fn, *args)


def _pair(fn, *args) -> Dict[str, Any]:
    a1, b1, b2, a2 = _time_before(fn, *args), _time(fn, *args), _time(fn, *args), _time_before(fn, *args)
    a_avg = (a1["seconds"] + a2["seconds"]) / 2
    b_avg = (b1["seconds"] + b2["seconds"]) / 2
    return {
        "order_a_b_b_a": [round(a1["seconds"], 3), round(b1["seconds"], 3), round(b2["seconds"], 3), round(a2["seconds"], 3)],
        "before_avg_seconds": round(a_avg, 3),
        "after_avg_seconds": round(b_avg, 3),
        "speedup_x": round(a_avg / b_avg, 3) if b_avg else None,
        "reduction_pct": round((a_avg - b_avg) / a_avg * 100, 2) if a_avg else None,
        "before_peak_bytes": max(a1["peak_bytes"] or 0, a2["peak_bytes"] or 0),
        "after_peak_bytes": max(b1["peak_bytes"] or 0, b2["peak_bytes"] or 0),
    }


def _same(a: Any, b: Any) -> bool:
    """Structural equality that treats NaN as equal to NaN."""
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (math.isnan(a) and math.isnan(b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


_VOLATILE_KEYS = {"generated_at"}


def _strip_volatile(value: Any) -> Any:
    """Drop wall-clock timestamps so two payloads can be compared for equality.

    ``build_report_payload`` stamps ``generated_at`` on the payload and on every
    provenance record; those are the only intentionally time-varying values.
    """
    if isinstance(value, dict):
        return {k: _strip_volatile(v) for k, v in value.items() if k not in _VOLATILE_KEYS}
    if isinstance(value, list):
        return [_strip_volatile(v) for v in value]
    return value


def _as_dicts(candidates: List[insights.InsightCandidate]) -> List[Dict[str, Any]]:
    return [candidate.as_dict() for candidate in candidates]


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="A/B for the Phase 22 report-payload optimization")
    parser.add_argument("--scale", type=int, default=1_000_000)
    parser.add_argument("--workdir", type=Path, default=Path("benchmarks/work"))
    parser.add_argument("--csv", type=Path)
    parser.add_argument(
        "--skip-report-payload",
        action="store_true",
        help="only measure the segment scan (the payload A/B is 4 extra full report passes)",
    )
    args = parser.parse_args(argv)

    workdir = args.workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    csv_path = args.csv or (workdir / f"rows_{args.scale}.csv")

    started = time.perf_counter()
    df = read_csv(csv_path)
    print(f"frame rows={len(df):,} load={time.perf_counter() - started:.1f}s", flush=True)

    from analyzer.profiler import profile_dataset
    from analyzer.quality import run_quality_checks
    from analyzer.statistics import describe_numeric_columns, profit_metrics
    from services.reporting_service import build_report_payload

    profile = profile_dataset(df)
    issues = run_quality_checks(df)
    stats = {**describe_numeric_columns(df), **profit_metrics(df)}
    payload_args = (df, csv_path.name, profile, issues, stats, "A/B stub narrative.")

    evidence: Dict[str, Any] = {"scale": args.scale, "csv": str(csv_path), "checks": {}}

    def _record(name: str, fn, *call_args, normalise=None) -> None:
        with before_segment_scan():
            before = fn(*call_args)
        after = fn(*call_args)
        if normalise is not None:
            before, after = normalise(before), normalise(after)
        identical = _same(before, after)
        evidence["checks"][f"{name}_identical"] = identical
        candidates = f" ({len(before)} candidates)" if isinstance(before, list) else ""
        print(f"{name} identical: {identical}{candidates}", flush=True)
        if not identical:
            if isinstance(before, dict) and isinstance(after, dict):
                differing = [k for k in before if not _same(before[k], after.get(k))]
                print(f"  differing keys: {differing}", flush=True)
            return
        item = _pair(fn, *call_args)
        evidence[name] = item
        print(f"  A(before) B(after) B(after) A(before): {item['order_a_b_b_a']}", flush=True)
        print(
            f"  before {item['before_avg_seconds']}s -> after {item['after_avg_seconds']}s "
            f"({item['speedup_x']}x, -{item['reduction_pct']}%)",
            flush=True,
        )
        print(
            f"  peak working set: before {item['before_peak_bytes'] / 1e6:.1f} MB -> "
            f"after {item['after_peak_bytes'] / 1e6:.1f} MB",
            flush=True,
        )

    _record("scan_segments", lambda frame: _as_dicts(insights._scan_segments(frame)), df)

    if not args.skip_report_payload:
        _record("report_payload", build_report_payload, *payload_args, normalise=_strip_volatile)

    out_path = workdir / "phase22_ab_report.json"
    out_path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(f"Written to {out_path}", flush=True)
    return 0 if all(evidence["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
