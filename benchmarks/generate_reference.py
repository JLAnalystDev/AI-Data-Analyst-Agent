"""Generate Phase 22 output-identity reference fixtures.

Runs the CURRENT (pre-optimization) analyzer code on the seeded benchmark
schema and on a tricky hand-built frame, then writes
``tests/data/phase22_reference_insights.json``. The Phase 22 regression test
asserts the optimized implementation reproduces these blobs exactly, proving
the benchmark-driven optimizations changed timing, not output.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from analyzer.insights import discover_insights
from benchmarks.datagen import read_csv, write_csv, synthesize_df


def _tricky_frame() -> pd.DataFrame:
    dates = pd.date_range("2023-01-01", periods=240, freq="D")
    sales = [100.0, 200.0, 300.0] * 80
    profit = [10.0, 20.0, 10.0] * 80
    df = pd.DataFrame(
        {
            "Order Date": dates.tolist() + [None] * 4,
            "Segment": ["Consumer"] * 120 + ["Corporate"] * 120 + [None] * 4,
            "Region": ["West"] * 180 + ["East"] * 60 + [None] * 4,
            "Sales": sales + [50.0, 50.0, 50.0, 50.0],
            "Profit": profit + [50.0, 50.0, 50.0, 50.0],
        }
    )
    return pd.concat([df, df.head(3)], ignore_index=True)


def main() -> int:
    target = PROJECT_ROOT / "tests" / "data"
    target.mkdir(parents=True, exist_ok=True)

    benchmark = synthesize_df(2_500, seed=7)
    csv_path = target / "__phase22_reference.csv"
    write_csv(benchmark, csv_path)
    benchmark_df = read_csv(csv_path)
    csv_path.unlink(missing_ok=True)

    fixtures = {
        "benchmark": discover_insights(
            benchmark_df, business_context="Cafe retail operations, quarterly revenue focus", top_k=8
        ),
        "tricky": discover_insights(
            _tricky_frame(), business_context="Backoffice operations", top_k=20
        ),
    }
    (target / "phase22_reference_insights.json").write_text(
        json.dumps(fixtures, indent=2, sort_keys=True), encoding="utf-8"
    )
    print("fixtures written:", {key: len(value) for key, value in fixtures.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())