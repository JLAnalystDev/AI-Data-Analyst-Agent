"""Phase 22 benchmark runner.

Usage:
    python -m benchmarks.run_benchmarks                    # 10K, 100K, 1M, 10M
    python -m benchmarks.run_benchmarks --scales 10000 100000
    python -m benchmarks.run_benchmarks --workdir path --live-llm

Results are printed as a table and written to ``<workdir>/phase22_results.json``
(next to the per-scale SQLite databases used only by the isolated agent stage).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmarks.datagen import synthesize_df, write_csv  # noqa: E402
from benchmarks.environment import capture_environment  # noqa: E402
from benchmarks.harness import STAGE_ORDER, run_all_stages, totals  # noqa: E402

DEFAULT_SCALES = [10_000, 100_000, 1_000_000, 10_000_000]
WARMUP_ROWS = 2_000


def _human(n: float) -> str:
    if n is None:
        return "n/a"
    if n >= 1e9:
        return f"{n / 1e9:.2f} GB"
    if n >= 1e6:
        return f"{n / 1e6:.2f} MB"
    if n >= 1e3:
        return f"{n / 1e3:.2f} KB"
    return f"{n:.0f} B"


def _seconds(n: float) -> str:
    if n is None:
        return "n/a"
    if n >= 60:
        return f"{n / 60:.1f} min"
    return f"{n:.3f} s"


def _build_live_client():
    if not os.getenv("OPENAI_API_KEY"):
        return None
    from agent.llm_client import OpenAIAnalysisClient

    return OpenAIAnalysisClient()


def run_scale(scale: int, workdir: Path, *, include_agent: bool, insights_client: Any) -> Dict[str, Any]:
    csv_path = workdir / f"rows_{scale}.csv"

    started = time.perf_counter()
    synthetic = synthesize_df(scale)
    write_csv(synthetic, csv_path)
    del synthetic
    setup_seconds = time.perf_counter() - started

    stages = run_all_stages(
        df=None,
        csv_path=csv_path,
        workdir=workdir,
        insights_client=insights_client,
        include_agent=include_agent,
    )
    derived = totals(stages)

    llm_live: Dict[str, Any] = {"configured": False}
    if insights_client is not None:
        from benchmarks.harness import measure_stage

        context = stages["context"]["result"]
        llm_live = {
            "configured": True,
            "stage": measure_stage("llm_live", lambda: insights_client.summarize_analysis(context)),
        }

    return {
        "scale": scale,
        "setup_file_seconds": setup_seconds,
        "stages": {
            stage: {
                "elapsed_seconds": s.get("elapsed_seconds"),
                "peak_memory_delta_bytes": s.get("peak_memory_delta_bytes"),
                **({"skipped": s["skipped"]} if s.get("skipped") else {}),
            }
            for stage, s in stages.items()
        },
        "total_run_seconds": derived["total_run_seconds"],
        "peak_memory_delta_bytes": derived["peak_memory_delta_bytes"],
        "llm_live": llm_live,
    }


def _print_table(all_results: List[Dict[str, Any]]) -> None:
    headers = ["stage", *[f"{r['scale']:,}" for r in all_results]]
    name_width = max(10, max(len(h) for h in headers))
    print()
    print(" " * name_width + " | " + " | ".join(h.rjust(len(h)) for h in headers[1:]))
    print("-" * (name_width + 4 + sum(len(h) + 3 for h in headers[1:])))
    stage_names = STAGE_ORDER
    for stage in stage_names:
        row = [stage.ljust(name_width)]
        for result in all_results:
            entry = result["stages"].get(stage)
            if entry is None:
                row.append("n/a".rjust(len(stage)))
                continue
            if entry.get("skipped"):
                row.append("SKIPPED".rjust(len(stage)))
                continue
            cell = _seconds(entry["elapsed_seconds"])
            row.append(cell.rjust(len(stage)))
        print(" | ".join(row))
    totals_row = ["total run".ljust(name_width)]
    for result in all_results:
        totals_row.append(_seconds(result["total_run_seconds"]).rjust(len("total run")))
    print(" | ".join(totals_row))
    mem_row = ["peak mem".ljust(name_width)]
    for result in all_results:
        mem_row.append(_human(result["peak_memory_delta_bytes"]).rjust(len("peak mem")))
    print(" | ".join(mem_row))
    print()


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 22 pipeline benchmarks")
    parser.add_argument("--scales", type=int, nargs="+", default=DEFAULT_SCALES, help="row counts to benchmark")
    parser.add_argument("--workdir", type=Path, default=Path("benchmarks/work"), help="scratch directory")
    parser.add_argument("--no-agent", action="store_true", help="skip the background agent job stage")
    parser.add_argument("--live-llm", action="store_true", help="measure a live LLM call (requires OPENAI_API_KEY)")
    args = parser.parse_args(argv)

    workdir = args.workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)

    environment = capture_environment()
    print("Environment:", json.dumps({k: v for k, v in environment.items()}, indent=2))

    insights_client = _build_live_client() if args.live_llm else None

    print(f"\nWarm-up pass at {WARMUP_ROWS:,} rows (absorbs imports/compilation)…")
    run_scale(WARMUP_ROWS, workdir, include_agent=False, insights_client=insights_client)

    results: List[Dict[str, Any]] = []
    for scale in args.scales:
        print(f"\nBenchmarking {scale:,} rows…")
        result = run_scale(scale, workdir, include_agent=not args.no_agent, insights_client=insights_client)
        results.append(result)
        print(f"  {scale:,} rows: total run {_seconds(result['total_run_seconds'])}, "
              f"peak mem {_human(result['peak_memory_delta_bytes'])}")

    _print_table(results)

    payload = {
        "benchmark": "phase22",
        "environment": environment,
        "results": results,
    }
    output_path = workdir / "phase22_results.json"
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Results written to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())