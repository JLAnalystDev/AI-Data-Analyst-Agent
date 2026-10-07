"""Phase 22 — Performance Benchmarking and Optimization harness.

Running the CLI (``python -m benchmarks.run_benchmarks``) measures the real
pipeline at the four representative scales (10K / 100K / 1M / 10M rows) and
records load, profiling, quality, statistical, visualization, report, agent,
LLM, memory, and total-run metrics. See ``BENCHMARK_REPORT.md`` for the
documented methodology and hardware/environment.
"""

from benchmarks.environment import capture_environment

__all__ = ["capture_environment"]