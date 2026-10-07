# Verification Trail

Companion to the README. This file preserves the internal verification and audit
history that was removed from the portfolio-facing README so that no
information is lost. It is a historical record, not a user guide. Figures below
are quoted as originally recorded; where a later check found an inconsistency,
it is flagged explicitly.

---

## 1. Regression history

- **Pre-Phase-23 baseline (verified):** the complete suite passed with
  `344 passed`.
- **Post-Phase-23 (verified):** `376 passed` — 32 additional operational tests
  covering the readiness preflight, liveness probe, dependency pins,
  environment documentation, and the deployment/CI configuration. The earlier
  claim of two pre-existing Windows failures no longer held at that point.
- **Post-Phase-24 hardening (verified):** `476 passed`, 0 failed —
  100 additional tests since Phase 23. The earlier shorthand of "35
  additional" covered only the hardening trio
  (`test_hardening_loader.py` 9 + `test_hardening_markdown.py` 12 +
  `test_hardening_pii.py` 14 = 35); the full reconciled delta is 100,
  broken down below.

> **Reconciliation (2026-10-07, verified by per-file re-derivation).**
> `python -m pytest --collect-only -q` run per test file collects 476
> tests in total (whole-suite collection confirms `476 tests collected`);
> the per-file table below sums to 476. `376 + 100 = 476`, and
> `344 + 32 = 376` via `tests/test_phase23_operations.py` (32 tests).
> Six test files created after Phase 23 account for 96 of the 100:
> `test_phase0_column_types.py` (33), `test_claim_validator.py` (19),
> `test_hardening_pii.py` (14), `test_hardening_markdown.py` (12),
> `test_hardening_loader.py` (9), `test_remediation_f1f2f3.py` (9).
> The remaining 4 reflect net growth in pre-existing test files modified
> after Phase 23 (`test_phase18_jobs.py`, `test_llm_and_reports.py`,
> `test_phase7_agent_loop.py`, `test_phase9_validation.py`,
> `test_phase12_insights.py`, per filesystem timestamps).

### Per-file collection counts (`python -m pytest --collect-only -q`, sum 476)

| Test file | Tests |
| --- | ---: |
| `tests/test_agent.py` | 3 |
| `tests/test_analyzer.py` | 13 |
| `tests/test_chat_analyst.py` | 15 |
| `tests/test_claim_validator.py` | 19 |
| `tests/test_hardening_loader.py` | 9 |
| `tests/test_hardening_markdown.py` | 12 |
| `tests/test_hardening_pii.py` | 14 |
| `tests/test_llm_and_reports.py` | 5 |
| `tests/test_phase0_column_types.py` | 33 |
| `tests/test_phase10_evidence.py` | 8 |
| `tests/test_phase11_rca.py` | 8 |
| `tests/test_phase12_insights.py` | 18 |
| `tests/test_phase13_anomaly.py` | 21 |
| `tests/test_phase14_forecast.py` | 19 |
| `tests/test_phase15_evaluation.py` | 21 |
| `tests/test_phase16_observability.py` | 19 |
| `tests/test_phase17_persistence.py` | 17 |
| `tests/test_phase18_jobs.py` | 15 |
| `tests/test_phase19_access_control.py` | 39 |
| `tests/test_phase20_security.py` | 23 |
| `tests/test_phase21_reporting.py` | 15 |
| `tests/test_phase22_performance.py` | 15 |
| `tests/test_phase23_operations.py` | 32 |
| `tests/test_phase3_domain_models.py` | 3 |
| `tests/test_phase4_statistics.py` | 5 |
| `tests/test_phase5_semantics.py` | 5 |
| `tests/test_phase6_tool_registry.py` | 4 |
| `tests/test_phase7_agent_loop.py` | 12 |
| `tests/test_phase8_tool_chaining.py` | 12 |
| `tests/test_phase9_validation.py` | 16 |
| `tests/test_production_features.py` | 9 |
| `tests/test_remediation_f1f2f3.py` | 9 |
| `tests/test_robustness.py` | 8 |
| **Total** | **476** |

---

## 2. Roadmap correction (Phase 24 audit, quoted verbatim)

> This list previously opened with "AI Chat Analyst" and "Natural Language
> Querying" as planned features, even though the section above documents the
> shipped chat tab and `agent/tool_registry.py` registers 15 tools including
> `forecast_analysis` and `anomaly_detection`.

---

## 3. Analytical query validation — detection internals

Grouped questions are validated before execution as described in the README.
The identifier-like-field detection behind that contract works two ways
(`agent/agent.py:262-265`): the normalized column name is matched against `id`,
`identifier`, `postal code`, `zip`, `invoice`, `transaction`, `order`, `row`;
or the column's unique-value ratio exceeds 0.98 on a column of more than 20
rows. `Row ID`, `Order ID`, `Customer ID`, and `Postal Code` all fall out of
those rules.

Tool routing itself is keyword- and schema-driven, so a question may be
answered by a tool not obviously implied by its wording; the execution trace
always names the tool that actually ran.

---

## 4. Audit notes (preserved from the README audit section)

- Existing dashboard tabs remain unchanged; chat is an additional tab.
- The agent is deterministic and only claims findings returned by registered
  analytics tools.
- Time-series routing requires a parsed datetime column and a numeric measure.
- Inferential analytics require SciPy and use SciPy's Welch independent
  t-test, one-way ANOVA, chi-square, and Student's t distribution
  implementations.

---

## 5. Artifact pointers

- Phase 23 verification evidence: `phase23/PHASE23_REPORT.md` and
  `phase23/*.log`.
- Phase 24 final-audit evidence: `phase24/PHASE24_REPORT.md`,
  `phase24/verification.log`, `phase24/ci_workflow_validation.log`,
  `phase24/full_regression.log`.
- Benchmark measurements: `benchmarks/BENCHMARK_REPORT.md` and
  `benchmarks/work/` (generated datasets, excluded from version control).
- Operational contract: `docs/OPERATIONS.md`.
