# Phase 22 — Performance Benchmarking and Optimization

Status: **COMPLETE**
Document last audited: **Phase 24** (documentation-only final audit)

> **Phase 24 audit notice.** Every numeric claim in this document was
> re-derived from the surviving artifacts in `benchmarks/` and `benchmarks/work/`.
> Eight statements were wrong and have been corrected in place, each with a
> "Correction (Phase 24 audit)" note giving the artifact evidence: the
> "one shipped source change" claim (four shipped: O1–O4), the pre-Phase-22 test
> count (329, not 340), the §4 10K report figure and its derived ratio, the
> "load within 10% at every scale" justification, the A/B probe load rates and
> the 2.6×/3.4× spread, two unverifiable `load` timings in §8, and the
> incomplete upload-boundary list. No measurement was re-run and no performance
> figure was invented: every corrected number is quoted from a named log. All
> benchmark numbers that survived re-derivation are unchanged, including the
> headline results.

This document records the evidence-based baseline, the measurement-harness
corrections, the verified bottlenecks, the optimizations applied (one per row
with before/after measurements), the candidates measured and **rejected**, and
the honest limitations. Per Phase 22 rules: measurement informed every change;
no analytics logic was replaced to improve numbers; determinism and output
identity were verified before any timing was reported.

**Shipped source changes in Phase 22:** four optimizations (O1–O4) across three
production modules, plus 15 new regression tests. Nothing in the analytics,
statistics, security, auth, or report *behaviour* was changed — each
optimization removes duplicated work and is proven output-identical:

| # | Module | Shipped change |
|---|---|---|
| O1 | `analyzer/insights.py:322` | one shared `df.groupby(dimension, dropna=False)[metrics].sum()` per dimension instead of one per dimension×metric |
| O2 | `analyzer/insights.py:437,574,602`, `services/reporting_service.py:147-148` | `discover_insights(..., quality_issues=issues)` reuses the caller's issue list instead of re-running the quality suite |
| O3 | `analyzer/insights.py:130-133`, `analyzer/trends.py:23-40` | `detect_trend_periods(..., parsed_dates=...)` parses the date column once per report pass instead of once per metric |
| O4 | `analyzer/insights.py:339` | `series.head(2)` instead of the full series in `_scan_segments`, where only the two largest groups are ever read |

Everything else in this document is measurement, tooling, tests, or this report.
Three further micro-optimizations were implemented, measured, and **reverted**
(§6, "Candidates measured and rejected"); `analyzer/inferential.py` is
byte-restored to its pre-session state.

> **Correction (Phase 24 audit).** Earlier revisions of this document claimed
> "one shipped source change — one line" and "the only shipped source change in
> the whole of Phase 22 is the `.head(2)` slice". That was wrong: O1, O2, and O3
> were shipped in the same phase. The table above is the verified list, checked
> against the current source.

**Headline result (10M rows, same-host A/B):** segment scan **8.4× faster**
(−88%), report payload **2.45× faster** (−59%), and full-pipeline **peak memory
6.49 GB → 1.78 GB (−73%)**, with byte-identical output at both 1M and 10M.

---

## 1. Environment / hardware (measured, not assumed)

Capture script: `benchmarks/environment.py` (`capture_environment`).

| Property | Value |
|---|---|
| OS | Windows 11 10.0.26200 SP0 |
| Python | 3.14.5 (CPython), 64-bit via `.venv` |
| CPU | Intel Core i5-8265U @ 1.60 GHz, 4 cores / 8 threads |
| RAM | 17,020,555,264 bytes (16 GB) |
| Free disk at start | 239.2 GB |
| pandas / numpy / scipy | 3.0.5 / 2.5.2 / 1.18.1 |
| matplotlib / seaborn | 3.11.1 / 0.13.2 |
| pyarrow (transitive, present) | 25.0.1 |
| reportlab / pypdf | 5.0.1 / 6.19.0 |
| streamlit / sqlalchemy / openai | 1.63.0 / 2.1.0 / 3.7.0 |
| Free RAM during runs | 6.1–6.8 GB of 16.6 GB |

**This host is not a stable measurement environment** — see §8. Treat the
absolute seconds below as indicative and the ratios/peak-memory as the result.

Synthesis schema: 12 business columns (Order ID, order/ship dates, Segment,
Region, Category, Sub-Category, Ship Mode, Sales, Quantity, Discount, Profit).

## 2. Methodology

- `benchmarks/run_benchmarks.py` — CLI: generate CSV → warm-up pass (2K) →
  for each scale (10K/100K/1M/10M) run every stage and write
  `benchmarks/work/phase22_results.json` + per-run log.
- `benchmarks/harness.py` — stages mirroring the production functions in the
  order they execute in-app (loader, profiler, quality, descriptive stats,
  inferential stats, visualization, AI context, report payload, PDF
  generation, LLM summarizer, agent background job). Each stage is timed with
  `time.perf_counter` and peak working-set growth sampled via
  `benchmarks/memory.py` (win32 `GetProcessMemoryInfo`; returns `None`
  elsewhere). `gc.collect()` runs between stages.
- `benchmarks/datagen.py` — seeded synthetic data; `read_csv(...)` parses the
  two date columns exactly like the production upload path.
- LLM latency: the summarizer is a deterministic stub in all runs (no API
  key was available in this environment). `--live-llm` exists for environments
  with `OPENAI_API_KEY`; live LLM latency is network-bound and constant
  relative to row count.
- The `agent` stage runs `build_analysis_job` against an **isolated** SQLite
  database + `LocalDatasetStore` under `benchmarks/work/`; the workspace
  database is never touched.
- Reproducibility: seeds fixed; results JSON + full logs are stored artifacts
  in this working tree (see §9 — this project has no git repository, so
  "committed" is not accurate). The Phase 22 regression tests are part of the
  376-test suite that `.github/workflows/ci.yml` is configured to run; that
  workflow has not yet executed on a GitHub runner.
- Three measurement tools, each answering a different question:
  `run_benchmarks` (end-to-end stage timings), `profile_stages` (which sub-step,
  and optionally which *line* via `--cprofile`), and `ab_report` (is a specific
  change actually faster on the same frame, with output identity asserted
  first). Absolute seconds on this host are not stable to better than ~2× (§8),
  so the third tool is the one that decides what ships.

## 3. Measurement-harness corrections (before any optimization)

1. **`build_ai_context` duplication — confirmed and fixed.** Production
   (`services/analysis_jobs.py:69-77`) builds the AI context **once** and
   reuses it for `summarize_analysis`. The original harness timed
   `context`, then `llm_stub` rebuilt the same context **again**
   (27.6 s at 1M, 270 s at 10M). The harness now measures `context` once and
   times only the summarizer call in `llm` (≈0 s). This was a measurement
   artifact, not an application-stage bottleneck.
2. **Agent stage at 1M/10M — clearly SKIPPED, not 0.00 s.** Datasets beyond
   the product's 50 MB upload cap (`analyzer/loader.py`, 1M ≈ 126 MB) are
   rejected by the production upload boundary. The harness records those
   stages as `skipped` (with reason), excludes them from totals, and renders
   them as `SKIPPED` in the table — no processing time is fabricated for
   datasets the agent never processed.
3. **Report generation split** into `report_payload` (analysis + payload
   assembly) and `report_pdf` (ReportLab rendering), matching the phase's
   separate measurement categories.

## 4. Baseline vs optimized — full pipeline (10K/100K/1M/10M)

Before = harness + unoptimized code (`benchmarks/phase22_run.log`).
After = corrected harness + optimizations (§6) (`benchmarks/phase22_after_run.log`).
Elapsed in seconds. `agent` = SKIPPED above the 50 MB upload boundary.

| Stage | 10K b/a | 100K b/a | 1M b/a | 10M b/a |
|---|---|---|---|---|
| load | 0.17 / 0.46 | 1.25 / 2.19 | 11.8 / 20.2 | 114 / 162 |
| profile | 0.04 / 0.09 | 0.24 / 0.45 | 2.3 / 4.7 | 35.7 / 57.9 |
| quality | 0.06 / 0.10 | 0.52 / 1.03 | 6.6 / 11.5 | 78 / 96 |
| statistics | 0.14 / 0.18 | 0.51 / 0.96 | 2.7 / 5.1 | 24.7 / 10.9 |
| inference | 0.90 / 1.44 | 3.1 / 4.6 | 16.0 / 30.3 | 156 / 120 |
| visualization | 0.07 / 0.11 | 0.21 / 0.42 | 1.9 / 3.6 | 18.1 / 12.0 |
| context | 0.36 / 0.73 | 2.9 / 5.0 | 29.9 / 56.9 | 276 / 174 |
| report (payload+pdf) | 2.39 / 3.16 | 9.45 / 14.99 | 84 / 126.6 | 792 / 414.3 |
| llm (fixed harness) | 0.43 / 0.00 | 3.00 / 0.00 | 27.6 / 0.00 | 270 / 0.00 |
| agent | 2.1 / 2.5 | 12.0 / 22.2 | SKIPPED | SKIPPED |
| **total run** | **6.7 / 8.8** | **33.2 / 51.9** | **180 / 258** | **1758 / 1050** |
| peak memory (MB) | 11 / 10 | 116 / 110 | 630 / 673 | 5,430 / 5,560 |

Measured **10M totals: 29.3 min → 17.5 min (−40%)**. Peak memory is
dominated by loading 10M rows (~5.4–5.6 GB) and is essentially unchanged —
the optimizations in this table reduce CPU work, not resident footprint. The
one change in the phase that *did* cut resident footprint is O4, measured in
§4.1: peak memory 6.49 GB → 1.78 GB at 10M.

### Variance control (important for honest reading)

Between-run machine drift is visible even in *unchanged* stages: the identical
`load` op took 114 s (before run) vs 162 s (after run) at 10M, and ~1.9× more
at 100K/1M in the after run. To compare the report stage fairly we normalize
to each run's own `load` (identical work, unaffected by the changes):

| Scale | report / load (before) | report / load (after) | change |
|---|---|---|---|
| 10K | 13.9 | 6.8 | −51% |
| 100K | 7.6 | 6.8 | −10% |
| 1M | 7.1 | 6.3 | −12% |
| 10M | 6.95 | 2.56 | **−63%** |

> **Correction (Phase 24 audit).** The 10K "before" cell previously read 2.85 s
> and 16.5, giving −59%. The cited source `benchmarks/phase22_run.log` reports
> `report 2.392 s` and `load 0.172 s` at 10K, i.e. a ratio of 13.9 and a change
> of −51%. The 2.85 s / 16.5 / −59% figures were a transcription error; the other
> three rows recompute to exactly the values above from their own logs
> (100K 9.453/1.253 = 7.5, 1M 84/11.826 = 7.1, 10M 792/114 = 6.95).

Supra-10K unscaled deltas going the "wrong way" line up with the ~1.7–1.9×
global slowdown of the after run; normalized report cost improved at every
scale, strongly at 10M. The smallest changes in relative terms are at 100K/1M,
where per-call overhead is a larger fraction — consistent with an optimization
aimed at high row counts.

### 4.1 O4 — report-payload optimization, full pipeline (load-matched)

O4 (see §6) landed after the runs above. The before/after pair below uses
`benchmarks/phase22_verify_run.log` and `benchmarks/phase22_optimized_run.log`.
The unchanged `load` control is **load-matched at 1M only** (22.132 s → 21.941 s,
−0.9%); at 10K/100K/10M it drifted −19.8% / −26.8% / −40%. Therefore:

* the **peak working set** comparison is the load-insensitive one and carries
  the headline result (it is sampled from the OS working-set counter, not from
  wall-clock);
* the **timing** comparison is carried by the per-scale `report_payload / load`
  ratio, which normalizes each run against its own `load`;
* the sub-second 10K timing ratio is explicitly *not* treated as evidence
  (see the note below).

> **Correction (Phase 24 audit).** This section previously stated the
> before/after pair "was chosen so that the unchanged `load` stage is within 10%
> at every scale". The cited logs show that is true only at 1M. The numbers in
> the table below are unchanged and were independently re-derived from both logs;
> only the justification sentence was wrong.

| | 10K | 100K | 1M | 10M |
|---|---|---|---|---|
| `load` (control, unchanged work) — before | 0.434 s | 3.412 s | 22.132 s | 3.0 min |
| `load` (control) — after | 0.348 s | 2.498 s | 21.941 s | 1.8 min |
| `report_payload` — before | 2.620 s | 13.965 s | 1.6 min | 20.2 min |
| `report_payload` — after | 2.395 s | 8.242 s | 47.7 s | 7.0 min |
| report/load ratio — before | 6.04 | 4.09 | 4.34 | 6.73 |
| report/load ratio — after | 6.88 | 3.30 | 2.17 | 3.89 |
| normalized change | +14% | −19% | −50% | **−42%** |
| **peak memory — before** | 13.56 MB | 108.97 MB | 658.33 MB | 6.49 GB |
| **peak memory — after** | 10.25 MB | 113.36 MB | 178.37 MB | 1.78 GB |
| **peak memory change** | −24% | +4% | **−73%** | **−73%** |
| total run — before | 9.658 s | 48.479 s | 2.9 min | 30.8 min |
| total run — after | 10.392 s | 42.000 s | 2.1 min | 17.1 min |

Sources: before = `benchmarks/phase22_verify_run.log`; after =
`benchmarks/phase22_optimized_run.log`.

**Peak working set is the headline result: −73% at both 1M and 10M (3.7×).**
Peak memory is measured by the OS working-set counter and is essentially
insensitive to CPU contention, so this number is the most reproducible result
in the whole phase. At 10M the pipeline now peaks at 1.78 GB on a 16 GB machine
instead of 6.49 GB — i.e. the previous figure was close to making a 10M-row
session infeasible on this hardware, and it no longer is.

The 10K regression (+14% on a 0.2 s absolute difference) is not a real
regression: at 10K the scan has ~3 groups per dimension, so there is no
discarded tail to skip and the 0.2 s is run-to-run noise on a sub-second stage.

On host-load variance, note that the two O4 A/B probes on disk ran under very
different load throughput — `work/ab_report_1M.log` loaded 1M rows in 42.7 s
(4.27 s per 100K rows) while `work/ab_report_10M.log` loaded 10M rows in 127.3 s
(1.27 s per 100K rows), a 3.4× spread in the *opposite* direction from what was
previously stated here — yet both reported the same ratio family
(`scan_segments` 17.2× / 8.4×, `report_payload` 2.12× / 2.45×) and the same
~5× peak-memory reduction. That agreement is the reason §6's claims are stated
as ratios and peak working set rather than absolute seconds, and the reason the
8–17× range is given for `scan_segments` rather than a single figure.

> **Correction (Phase 24 audit).** The original sentence read "≈2.6 s/100K rows
> vs 4.3 s/100K rows elsewhere" and implied the 10M probe was the slower one.
> Dividing by the actual row counts in the two logs gives 1.27 s/100K (10M) and
> 4.27 s/100K (1M). The 1M value was already correct; the 10M value and the
> implied direction were not.

## 5. Bottleneck analysis (profiling evidence)

`benchmarks/profile_stages.py` times each sub-step directly. Sub-step results
at 10M (values from the two isolated report probes; the *before* probe ran
under heavy system load — its `load` took 359 s vs 59 s after — so treat
absolute before values as inflated; the head-to-head in §6 removes that noise):

| Sub-step (10M) | before | after | note |
|---|---|---|---|
| `scan_segments` (20 groupbys) | 820 s | 225 s | largest single cost |
| `scan_quality` (duplicate quality pass) | 135 s | 47 s* | *probe re-runs quality above; production reuses issues → ≈0 |
| `scan_movements` | 133 s | 34 s | shared date parse |
| `scan_associations` | 31 s | 8 s | |
| `scan_outliers` / `scan_distributions` / `scan_missingness` | 12 / 5 / 1 s | 3 / 2 / 0.3 s | |
| `discover_statistical_opportunities` (also the `inference` stage) | ~175 s | — | real analytics; unchanged |
| `reportlab_generate` | 3 s | 0.9 s | rendering is cheap |

The "after" column above is post-O1–O3 only. **O4 (§6) cut `scan_segments`
further**, and a post-O4 profile is in §6.1.

Causes verified (not guessed): repeated computation (`scan_quality` re-ran the
quality checks the pipeline had already completed), redundant grouping
(`_scan_segments` grouped the frame once per dimension×metric instead of once
per dimension), repeated per-metric parsing in `_scan_movements`, and — found
only by cProfile, not by sub-step timing — `_scan_segments` materializing one
contribution dict per group when only two are read (O4).

## 6. Optimizations (each: bottleneck → evidence → change → before → after → % → memory → correctness)

### O1. `_scan_segments`: one shared `groupby` per dimension  (analyzer/insights.py)
- **Bottleneck:** 20 independent `df.groupby(dimension)[metric].sum()`
  passes (5 dimensions × 4 metrics) per report at 10M — the single largest
  cost in the report payload.
- **Evidence:** sub-step profiling (13.7 min at 10M in §5); in-process A/B
  below (algorithm only, same frame, order A,B,B,A):
  - before avg **194.8 s**, after avg **144.9 s** → **1.34×, −25.6%**
    (per report pass at 10M; log `benchmarks/work/ab_10M.log`).
- **Change:** group by the dimension once over all metrics
  (`df.groupby(dim, dropna=False)[metrics].sum()`), then compute each metric's
  contributions exactly as `contribution_analysis` (total-share branch). The
  public `contribution_analysis` tool/API is untouched.
- **Memory:** lower transient (fewer intermediate groupers); resident peak
  unchanged (§4).
- **Correctness:** output-identical — proven by the pre-refactor reference
  fixtures (`tests/data/phase22_reference_insights.json`,
  `tests/test_phase22_performance.py::test_discover_insights_output_is_identical_to_prerefactor_reference`).

### O2. `discover_insights`/`report` reuse precomputed quality issues  (analyzer/insights.py, services/reporting_service.py)
- **Bottleneck:** `discover_insights` → `_scan_quality` re-ran the entire
  quality suite (≈78–135 s at 10M) even though the caller already carried the
  exact issue list.
- **Evidence:** sub-step profile (`scan_quality` 135 s at 10M); the code path
  `build_report_payload(issues=...)` already had `issues` in hand.
- **Change:** `discover_insights(..., quality_issues=issues)`; `_scan_quality`
  uses the provided issues instead of recomputing; `build_report_payload`
  passes its `issues` through. Signature remains backward-compatible
  (default `None` → recompute as before).
- **Memory:** saves the whole temporary quality pass → lower transient memory.
- **Correctness:** the data-quality finding depends only on the issue list;
  byte-identical output verified by fixtures and by
  `test_populated_quality_issues_are_reused_not_recomputed`.

### O3. `_scan_movements`: parse the date column once  (analyzer/insights.py, analyzer/trends.py)
- **Bottleneck:** per metric, `detect_trend_periods` re-parsed the same 10M
  date column (`pd.to_datetime`) — 4 identical conversions per report pass.
- **Evidence:** in-process A/B `benchmarks/ab_segments.py`:
  before avg **35.48 s** vs after avg **34.20 s** → **1.04×, −3.6%**.
  On this hardware the saving is statistically negligible (parsing is not the
  dominant part of the scan) — included for duplicate-work reduction,
  disclosed as marginal.
- **Change:** `_scan_movements` calls `detect_trend_periods(..., parsed_dates=...)`
  with one parsed series. `detect_trend_periods` gains an optional keyword
  (default `None`); all existing callers unaffected.
- **Memory:** unchanged.
- **Correctness:** fixtures identity test + existing trend tests pass.

### O4. `_scan_segments`: stop materializing the discarded group tail  (analyzer/insights.py)

This is the largest win in the phase and was found by cProfile rather than by
reading the code, which is why it is documented as its own entry.

- **Bottleneck:** `_scan_segments` built one `contribution` **dict per group**
  for every dimension×metric, then read only `contributions[0]` and
  `contributions[1]`. The benchmark schema's leading categorical column is
  `Order ID` — one group per row — so a 10M-row pass built 10M dicts per
  metric, ~40M dicts per report, purely to be thrown away. cProfile at 1M rows
  attributed **14.97 s to 4,000,462 calls** to Arrow string-array iteration
  inside that comprehension, and `_scan_segments` was 34.7 s of a 50.5 s
  `build_report_payload`.
- **Evidence (in-process A/B, same frame, order A,B,B,A; `benchmarks/ab_report.py`):**

  | Probe | 1M before → after | 10M before → after | peak WS 10M before → after |
  |---|---|---|---|
  | `scan_segments` | 17.19× (−94.2%) | 8.41× (−88.1%) | 7,257 MB → 1,442 MB |
  | `report_payload` | 2.12× (−52.9%) | 2.45× (−59.2%) | 6,647 MB → 1,273 MB |

  10M raw order: `scan_segments` A,B,B,A = 510.5 / 57.1 / 64.8 / 514.4 s;
  `report_payload` = 776.9 / 292.0 / 298.4 / 669.5 s. Artifacts:
  `benchmarks/work/phase22_ab_report.json`, `work/ab_report_1M.log`,
  `work/ab_report_10M.log`. The larger 1M ratio is expected: the tail being
  discarded grows with row count, so the wasted work is a larger share of a
  smaller total.
- **Change (minimal):** iterate `series.head(2)` instead of the full series when
  building the contribution list. The downstream rules already only ever read
  the top two, and the concentration/segment-difference logic is untouched.
- **Memory:** peak working set −73% at 1M and 10M in the full pipeline (§4.1);
  −80% for the probe in isolation. This is the only optimization in the phase
  that materially reduced *resident* footprint rather than just CPU work.
- **Correctness:** output identity is asserted **before** any timing is
  reported — `ab_report.py` exits non-zero if the payloads differ after
  `generated_at` is stripped. Full-pipeline identity is additionally locked by
  the pre-refactor fixture
  (`tests/test_phase22_performance.py::test_discover_insights_output_is_identical_to_prerefactor_reference`),
  and two new tests were added:
  `test_segment_scan_matches_full_materialization_reference` (compares against a
  verbatim full-materialization reference on a 4,000-group dimension) and
  `test_segment_scan_only_materializes_the_two_largest_groups` (asserts no
  `Series` is iterated more than 2 rows, so the first test cannot pass
  vacuously).

### Candidates measured and **rejected** (recorded so they are not retried)

Three further micro-optimizations were implemented, A/B-measured, and then
**reverted** because the evidence did not support them. They are listed here as
negative results, not as shipped work.

| Candidate | 1M before → after | 10M before → after | Verdict |
|---|---|---|---|
| `independent_t_test`: pass Series to `_cohens_d` instead of `left.tolist(), right.tolist()` | −2.1% | −2.5% | within noise; kept the clearer original |
| `one_way_anova`: pool groups once instead of 3×, test group constancy once instead of 2× | −2.0% | −1.8% | within noise |
| `chi_square_test`: reuse the contingency total for Cramér's V and `sample_size` | −0.3% | **+9.0%** | measured *worse*; reverted |

`analyzer/inferential.py` is therefore **restored to its pre-session state** —
381 lines, and a grep confirms the original `left.tolist(), right.tolist()`,
double-`nunique` and double-`.sum()` expressions are back in place. The 10M
chi-square delta is pure measurement noise — the change strictly removes one
`to_numpy().sum()` over a 3×4 table — which is precisely why "measured slower"
was treated as "no evidence of benefit" rather than as a reason to keep
unreviewable churn in the deterministic statistics module. No performance claim
is made for any of the three.

### 6.1 What is left, and why it was not pursued

Re-profiling the payload *after* O4 (1M rows,
`benchmarks/work/cprofile_1000000_report_build_report_payload.json`) shows the
bottleneck has genuinely moved rather than been renamed:

| Rank | 1M, post-O4 | cumtime | note |
|---|---|---|---|
| 1 | `discover_statistical_opportunities` | 14.38 s | real analytics (ANOVA/χ²/crosstabs) — deliberately untouched |
| 2 | `discover_insights` | 12.24 s | *inclusive* of rows 3–4 below |
| 3 | `_scan_movements` → `detect_trend_periods` | 4.82 s | shared date parse (O3) |
| 4 | **`_scan_segments`** | **4.09 s** | **was 34.7 s pre-O4** |
| 5 | `numpy.ndarray.argsort` (72 calls) | 3.27 s | sorting the per-dimension group sums |

### Not optimized (and why)
- **`discover_statistical_opportunities` (~175 s at 10M, 14.4 s inside the 1M
  payload):** real inferential analytics (crosstabs, t-tests, ANOVAs); it also
  runs inside the report payload — that is the product's designed evidence
  derivation, not a defect. Replacing or caching correct analytics to chase
  numbers is explicitly out of scope.
- **The remaining `argsort` inside `_scan_segments`:** reducing it would mean
  either not sorting (which changes *which* groups get reported, i.e. changes
  the analytics) or a partial-selection algorithm whose ceiling is bounded by
  the sort it replaces. Neither is a duplication fix.
- **`context` `nunique`/PII scans (~2–4 min at 10M):** genuine required
  computations for the LLM payload; no duplication found.
- **CSV engine A/B (c vs pyarrow):** `load` is ~2–3 min at 10M but is not the
  highest stage cost, and `pyarrow` cannot honour `parse_dates` for these
  string-formatted date columns without an extra conversion pass; not pursued.
- **Swapping pandas for Polars/DuckDB:** no — the phase forbids fashionable
  replacements; the measured bottlenecks were intra-pandas redundancies.

`_scan_segments` is no longer the top cost in the payload. This phase
optimized duplicated work, not correct work, and stopped there.

## 7. Verification

Verified, with a surviving artifact:

- Full regression at Phase 22 close: `python -m pytest -q` — **344 passed** in
  220.20 s. Artifact: `benchmarks/phase22_test_run.log` (its last line reads
  `344 passed in 220.20s (0:03:40)`).
- Phase 22 suite: `tests/test_phase22_performance.py` — **15 tests**, all
  passing. That file's 15 tests are the phase's additions, so the pre-Phase-22
  count is `344 − 15 = 329`.
- Output identity of O4: `benchmarks/ab_report.py` reports
  `scan_segments_identical: true` and `report_payload_identical: true` at both
  1M (`work/ab_report_1M.log`) and 10M (`work/phase22_ab_report.json`,
  `work/ab_report_10M.log`).
- O1/O3 A/B ratios: `work/phase22_ab_segments.json` — segments
  `[193.141, 143.365, 146.401, 196.402]` s → 194.77 s before / 144.88 s after;
  movements `[37.322, 34.689, 33.72, 33.639]` s → 35.48 s / 34.20 s.
- Sub-step profile before/after O4:
  `work/profile_10M_report.log` (`scan_segments` 819.674 s, `load` 358.809 s) and
  `work/profile_10M_report_after.log` (`scan_segments` 224.508 s, `load` 59.307 s).
- `inferential.py` restored: 381 lines, with the original `left.tolist(),
  right.tolist()` expressions back in place.
- Environment of record: the `environment` block inside
  `work/phase22_results.json` (OS build, Python build, CPU, 17,020,555,264 bytes
  RAM, and all 14 package versions quoted in §1).
- No analytics, security, auth, evidence, or report behaviour was changed. The
  only shipped source changes in the whole of Phase 22 are O1–O4 (see the table at
  the top of this document); every result above them is measurement and
  documentation.

> **Correction (Phase 24 audit).** Three bullets in this section were removed as
> unverifiable: "`py_compile` on all 14 changed/added modules — clean",
> "`pip check` — No broken requirements found", and "`import app` smoke test —
> import app OK". No artifact for any of the three survives in this tree, and the
> "14 changed/added modules" figure contradicted the "one line" claim this audit
> also disproved. They may well have been run at the time, but this document
> cannot cite them, so it no longer asserts them. Phase 23 re-established
> equivalent checks with surviving evidence: `phase23/static_config_validation.log`,
> `phase23/fresh_env_checks.log` (`pip check` → clean, `compileall` → exit 0) and
> `phase23/app_smoke_test.log` (a real Streamlit boot).

## 8. Limitations / honest boundaries

- **"Supports 10M rows" — NOT claimed.** The production upload boundary
  (`DatasetSafetyConfig` in `analyzer/loader.py:17-20`): 50 MB file, 200,000 rows,
  200 columns, 5,000,000 cells. 10M-row CSVs are rejected at upload; the
  benchmark deliberately measures the *pipeline* beyond the cap to characterize
  scaling. Status per scale:
  10K/100K — benchmarked successfully (agent included);
  1M/10M — benchmarked with limitations (agent stage **skipped** for upload-cap
  reasons; all other stages measured);
  LLM — benchmarked with a **stub** (no API key available); live latency is
  network-bound and row-independent.
- **This host is not a stable measurement environment.** Unchanged stages vary
  substantially between runs — at 1M rows `load` took 11.826 s in
  `phase22_run.log`, 20.238 s in `phase22_after_run.log`, 22.132 s in
  `phase22_verify_run.log` and 42.7 s in `work/ab_report_1M.log`, a 3.6× spread
  on identical work — and only 6.1–6.8 GB of 16.6 GB RAM was free throughout.
  Consequently:
  - absolute wall-clock totals are **not** reproducible to better than ~2×;
  - optimization decisions rest on in-process alternating A/B ratios and on
    peak working set, both of which held steady across runs spanning a 3.4×
    difference in load throughput (4.27 s/100K rows at 1M vs 1.27 s/100K at
    10M);
  - where a full-pipeline before/after is quoted (§4.1), the pair is
    load-matched on the unchanged `load` control **at 1M only**.

> **Correction (Phase 24 audit).** This bullet previously cited "`load` took
> 0.101 s at 10K in one full suite and 0.348 s in another; 1M rows loaded in
> 7.210 s in one and 21.941 s in another". Neither 0.101 s nor 7.210 s appears
> in any surviving Phase 22 artifact — a search of every file in
> `benchmarks/` for `7.21` returns no match. The figures above replace them with
> four load timings that are all traceable to named logs. The `2.6× difference
> in load throughput` in the sub-bullet was derived from the same bad arithmetic
> and is now 3.4×.
- Hardware dependence: numbers reflect this 4-core/16 GB laptop; the ratios
  (O4: 8.4× scan / 2.5× payload / −73% peak at 10M) are the portable conclusion.
- Peak working set at 10M is now 1.78 GB, down from 6.49 GB. That materially
  improves the *headroom* for an out-of-contract 10M-row session, but it does
  not change the fact that such a session is outside the product's stated
  limits and remains unsupported.
- Only one host, one Python build and one synthetic schema were measured. No
  claim is made about other schemas, column types, or machines.


## 9. Artifacts and reproduction

| Artifact | Purpose |
|---|---|
| `benchmarks/run_benchmarks.py` | full-suite CLI |
| `benchmarks/harness.py` | stage timings (context once, SKIPPED agent, report split) |
| `benchmarks/profile_stages.py` | sub-step profiler (`--only report/inference/...`, `--cprofile <substep>` for line-level attribution) |
| `benchmarks/ab_segments.py` | in-process algorithm A/B (O1/O3) |
| `benchmarks/ab_report.py` | O4 A/B: pre-optimization scan kept verbatim, asserts output identity *before* timing, reports peak working set |
| `benchmarks/environment.py` / `memory.py` / `datagen.py` | env capture / RSS sampler / generator |
| `benchmarks/generate_reference.py` | pre-refactor output fixtures |
| `benchmarks/phase22_run.log` | **§4 "before" column** — original harness, unoptimized code |
| `benchmarks/phase22_after_run.log` | **§4 "after" column** — corrected harness + O1–O4 |
| `benchmarks/work/phase22_results.json` | latest full-suite results; its `environment` block is the §1 record |
| `benchmarks/work/phase22_results_before.json` | 1M-only run, corrected harness, pre-O1–O4 |
| `benchmarks/work/phase22_results_after.json` | 1M-only run, corrected harness, post-O1–O4 |
| `benchmarks/phase22_verify_run.log` | **§4.1 "before"** — load-matched pre-O4 full suite |
| `benchmarks/phase22_optimized_run.log` | **§4.1 "after"** — post-O4 full suite |
| `benchmarks/phase22_test_run.log` | full regression output (`344 passed in 220.20s`) |
| `benchmarks/work/phase22_ab_segments.json` | O1/O3 A/B raw `A,B,B,A` timings |
| `benchmarks/work/phase22_ab_report.json` | O4 A/B at 10M (machine-readable) |
| `benchmarks/work/phase22_ab_context.json` | AI-context A/B (the `build_ai_context` duplication finding, §3.1) |
| `benchmarks/work/phase22_ab_pipeline.json` | 1M pipeline A/B (`load` 19.25 s vs 17.52 s) |
| `benchmarks/work/ab_10M.log`, `ab_context_1M.log`, `ab_context_10M.log` | raw A/B transcripts |
| `benchmarks/work/ab_pipeline_1M.log` | 1M pipeline A/B transcript |
| `benchmarks/work/ab_report_1M.log`, `ab_report_10M.log` | raw O4 A/B transcripts |
| `benchmarks/work/profile_10M_report.log` | **§5 "before"** sub-step profile (`scan_segments` 819.674 s) |
| `benchmarks/work/profile_10M_report_after.log` | **§5 "after"** sub-step profile (`scan_segments` 224.508 s) |
| `benchmarks/work/profile_10M_inference.log` | `discover_statistical_opportunities` 174.817 s at 10M |
| `benchmarks/work/cprofile_1000000_report_build_report_payload.json` | post-O4 line-level profile (§6.1) |
| `tests/test_phase22_performance.py`, `tests/data/phase22_reference_insights.json` | regression + identity (15 tests) |
| `phase23/PHASE23_REPORT.md` | Phase 23 (deployment/CI) report, incl. re-verified `pip check` / `compileall` / app-boot evidence |

> **Correction (Phase 24 audit).** `phase22_run.log` and `phase22_after_run.log`
> are the sources §4 actually cites but were missing from this table, and five
> surviving artifacts (`phase22_results_before.json`, `phase22_results_after.json`,
> `phase22_ab_segments.json`, `phase22_ab_context.json`, `phase22_ab_pipeline.json`)
> plus the profile logs were likewise unlisted. All 34 paths cited in this table
> were confirmed to exist. The 1.3 GB of generated `work/rows_*.csv` inputs are
> regenerable from `datagen.py` and are excluded by `.gitignore`.

Reproduce: `python -m benchmarks.run_benchmarks` (defaults 10K/100K/1M/10M),
`python -m benchmarks.profile_stages --scale 10000000 --only report`,
`python -m benchmarks.profile_stages --scale 1000000 --only report
--cprofile report.build_report_payload`,
`python -m benchmarks.ab_segments`,
`python -m benchmarks.ab_report --scale 10000000`.
Expect the A/B *ratios* in §6 to reproduce; expect absolute seconds to vary with
host load (§8).