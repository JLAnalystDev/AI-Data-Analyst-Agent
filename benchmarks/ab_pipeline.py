"""End-to-end pipeline A/B: full benchmark suite with the pre-optimization
AI-context implementation swapped in.

``benchmarks/ab_context.py`` isolates the change in-process; this driver runs the
*whole* stage suite (profile, quality, statistics, inference, visualization,
context, report, PDF, LLM stub, agent) twice over the same generated dataset —
once with the pre-optimization ``build_ai_context``/PII scan and once with the
current code — so the end-to-end before/after is measured on one machine state
instead of being compared across sessions.

The "before" implementations live in :mod:`benchmarks.ab_context` and are
injected by patching the module attributes that ``benchmarks.harness`` looks up
at call time, so no application file is modified.

Usage:
    python -m benchmarks.ab_pipeline --scales 1000000
    python -m benchmarks.ab_pipeline --scales 1000000 10000000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import analyzer.loader as loader  # noqa: E402
from benchmarks import ab_context  # noqa: E402
from benchmarks.run_benchmarks import main as run_suite  # noqa: E402

BEFORE_ATTRS = {
    "build_ai_context": ab_context.build_ai_context_before,
    "detect_pii_like_fields": ab_context.detect_pii_like_fields_before,
}
AFTER_ATTRS = {
    "build_ai_context": loader.build_ai_context,
    "detect_pii_like_fields": loader.detect_pii_like_fields,
}


def _install(attrs: Dict[str, Any]) -> Dict[str, Any]:
    previous = {name: getattr(loader, name) for name in attrs}
    for name, value in attrs.items():
        setattr(loader, name, value)
    return previous


def _restore(previous: Dict[str, Any]) -> None:
    for name, value in previous.items():
        setattr(loader, name, value)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="End-to-end pipeline A/B (before vs after AI-context scans)")
    parser.add_argument("--scales", type=int, nargs="+", default=[1_000_000])
    parser.add_argument("--workdir", type=Path, default=Path("benchmarks/work"))
    parser.add_argument("--no-agent", action="store_true")
    args = parser.parse_args(argv)

    workdir = args.workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    suite_argv = ["--scales", *[str(scale) for scale in args.scales], "--workdir", str(workdir)]
    if args.no_agent:
        suite_argv.append("--no-agent")

    results: Dict[str, Any] = {}
    for label, attrs in (("before", BEFORE_ATTRS), ("after", AFTER_ATTRS)):
        previous = _install(attrs)
        try:
            print(f"\n================ suite variant: {label} ================", flush=True)
            run_suite(suite_argv)
        finally:
            _restore(previous)
        results[label] = json.loads((workdir / "phase22_results.json").read_text(encoding="utf-8"))
        # Keep each variant's results before the next run overwrites the file.
        (workdir / f"phase22_results_{label}.json").write_text(
            json.dumps(results[label], indent=2), encoding="utf-8"
        )

    print("\n================ end-to-end comparison ================", flush=True)
    header = f"{'scale':>12} {'stage':<16} {'before':>10} {'after':>10} {'change':>10}"
    print(header, flush=True)
    for index, scale in enumerate(args.scales):
        before_stages = results["before"]["results"][index]["stages"]
        after_stages = results["after"]["results"][index]["stages"]
        for stage in before_stages:
            b = before_stages[stage].get("elapsed_seconds")
            a = after_stages.get(stage, {}).get("elapsed_seconds")
            if b is None or a is None:
                print(f"{scale:>12,} {stage:<16} {str(b):>10} {str(a):>10} {'n/a':>10}", flush=True)
                continue
            change = (a - b) / b * 100 if b else 0.0
            print(f"{scale:>12,} {stage:<16} {b:>9.2f}s {a:>9.2f}s {change:>9.1f}%", flush=True)
        bt = results["before"]["results"][index]["total_run_seconds"]
        at = results["after"]["results"][index]["total_run_seconds"]
        print(
            f"{scale:>12,} {'TOTAL':<16} {bt:>9.2f}s {at:>9.2f}s {(at - bt) / bt * 100:>9.1f}%",
            flush=True,
        )

    out_path = workdir / "phase22_ab_pipeline.json"
    out_path.write_text(
        json.dumps(
            {
                "scales": args.scales,
                "results": {label: value["results"] for label, value in results.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Written to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
