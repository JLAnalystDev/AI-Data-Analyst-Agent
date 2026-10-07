"""Tests for the ClaimValidator - validates AI claims against deterministic evidence.

Every test below asserts unconditionally against production-shaped evidence:
ledgers are produced by real engine runs (AgentLoop / InsightEngine) or mirror
the exact record shape those paths emit. No test may silently skip its core
assertion behind a conditional guard.
"""

import pandas as pd

from agent.agent_loop import AgentLoop
from agent.insights import InsightEngine
from agent.validation import ClaimValidator


def _ledger_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Order Date": pd.to_datetime(
                ["2024-01-05", "2024-01-20", "2024-02-05", "2024-02-20", "2024-03-05", "2024-03-20"]
            ),
            "Category": ["Technology", "Furniture", "Technology", "Furniture", "Technology", "Furniture"],
            "Profit": [500.0, 200.0, 480.0, 190.0, 100.0, 90.0],
            "Sales": [1000.0, 500.0, 900.0, 480.0, 300.0, 280.0],
        }
    )


def _production_ledger():
    """Real AgentLoop evidence ledger: the exact production record shape."""
    run = AgentLoop().run(_ledger_df(), "Why did profit decline?")
    assert run["status"] == "success"
    ledger = run["evidence_ledger"]
    assert len(ledger) >= 3
    return ledger


def _grouping_record(top_value: float = 499.98):
    """Registry-shaped aggregate_by_category record, as build_evidence_ledger emits it."""
    total = top_value + 200.0 + 100.0
    return {
        "claim": f"Technology top {top_value}",
        "tool": "aggregate_by_category",
        "parameters": {"category_col": "Category", "value_col": "Profit"},
        "columns": ["Category", "Profit"],
        "rows_analyzed": 12,
        "dataset_id": "test",
        "run_id": "test",
        "result": {"Technology": top_value, "Furniture": 200.0, "Office Supplies": 100.0},
        "statistics": {
            "groups": 3,
            "top_group": "Technology",
            "top_value": top_value,
            "total": total,
            "top_share_pct": top_value / total * 100,
        },
        "timestamp": "2026-01-01T00:00:00+00:00",
        "limitations": [],
        "source": "deterministic_python",
        "step_id": "group_1",
    }


def _correlation_record(r: float = 0.72):
    return {
        "claim": "Profit and Sales correlated",
        "tool": "correlation_analysis",
        "parameters": {},
        "columns": ["Profit", "Sales"],
        "rows_analyzed": 12,
        "dataset_id": "test",
        "run_id": "test",
        "result": {"pairs": [{"left": "Profit", "right": "Sales", "r": r}]},
        "statistics": {"pairs_count": 1, "pairs": [{"left": "Profit", "right": "Sales", "r": r}], "r": r},
        "timestamp": "2026-01-01T00:00:00+00:00",
        "limitations": [],
        "source": "deterministic_python",
        "step_id": "correlation",
    }


def test_claim_validator_passes_correct_numerical_claim():
    ledger = _production_ledger()
    claims = [{"finding": "Profit and Sales show a positive association (r = 1.00).", "title": "t"}]

    report = ClaimValidator(tolerance=0.05).validate_claims(claims, ledger)

    assert not report.has_errors()


def test_claim_validator_passes_exact_numerical_value():
    ledger = [_grouping_record(top_value=499.98)]
    claims = [{"finding": "Top category profit is $499.98.", "title": "t", "metric": "Profit", "dimension": "Category"}]

    report = ClaimValidator(tolerance=0.02).validate_claims(claims, ledger)

    assert not report.has_errors()


def test_claim_validator_passes_rounded_numerical_value():
    ledger = [_grouping_record(top_value=499.98)]
    claims = [{"finding": "Top category profit is $500.00.", "title": "t", "metric": "Profit", "dimension": "Category"}]

    report = ClaimValidator(tolerance=0.02).validate_claims(claims, ledger)

    assert not report.has_errors()


def test_claim_validator_fails_incorrect_numerical_value():
    ledger = [_grouping_record(top_value=499.98)]
    claims = [{"finding": "Top category profit is $5,000.00.", "title": "t", "metric": "Profit", "dimension": "Category"}]

    report = ClaimValidator(tolerance=0.02).validate_claims(claims, ledger)

    assert report.has_errors()
    assert "numerical_mismatch" in {issue.code for issue in report.errors}


def test_claim_validator_passes_correct_percentage():
    ledger = _production_ledger()
    stats = next(r for r in ledger if r["tool"] == "contribution_analysis")["statistics"]
    assert stats["top_group"] == "Technology"
    pct = stats["contribution_pct"]
    claims = [{"finding": f"Technology accounts for {pct:.1f}% of the change in Profit.", "title": "t"}]

    report = ClaimValidator(tolerance=0.05).validate_claims(claims, ledger)

    assert not report.has_errors()


def test_claim_validator_passes_rounded_percentage():
    ledger = _production_ledger()
    stats = next(r for r in ledger if r["tool"] == "contribution_analysis")["statistics"]
    pct = stats["contribution_pct"]
    claims = [{"finding": f"Technology accounts for {round(pct, 1)}% of the change in Profit.", "title": "t"}]

    report = ClaimValidator(tolerance=0.05).validate_claims(claims, ledger)

    assert not report.has_errors()


def test_claim_validator_fails_incorrect_percentage():
    ledger = _production_ledger()
    claims = [{"finding": "Technology accounts for 42.4% of the change in Profit.", "title": "t"}]

    report = ClaimValidator(tolerance=0.05).validate_claims(claims, ledger)

    assert report.has_errors()
    assert "percentage_mismatch" in {issue.code for issue in report.errors}


def test_claim_validator_fails_unrelated_percentage_evidence():
    # A percentage about an unevidenced metric must not be satisfied by an
    # unrelated percentage-containing record.
    ledger = _production_ledger()
    claims = [{"finding": "Customer satisfaction rose by 25% last quarter.", "title": "t"}]

    report = ClaimValidator().validate_claims(claims, ledger)

    assert report.has_errors()
    codes = {issue.code for issue in report.errors}
    assert "unsupported_claim" in codes or "percentage_mismatch" in codes


def test_claim_validator_passes_correct_correlation():
    ledger = [_correlation_record(r=0.72)]
    claims = [{"finding": "Profit and Sales correlation is 0.72 (r=0.72).", "title": "t"}]

    report = ClaimValidator(tolerance=0.05).validate_claims(claims, ledger)

    assert not report.has_errors()


def test_claim_validator_fails_sign_flipped_correlation():
    ledger = [_correlation_record(r=0.72)]
    claims = [{"finding": "Profit and Sales correlation is -0.72 (r=-0.72).", "title": "t"}]

    report = ClaimValidator(tolerance=0.05).validate_claims(claims, ledger)

    assert report.has_errors()
    assert "correlation_mismatch" in {issue.code for issue in report.errors}


def test_claim_validator_fails_correlation_without_pairs():
    ledger = [_grouping_record()]
    claims = [{"finding": "Profit and Sales are correlated (r=0.72).", "title": "t"}]

    report = ClaimValidator(tolerance=0.05).validate_claims(claims, ledger)

    assert report.has_errors()
    codes = {issue.code for issue in report.errors}
    assert codes & {"unsupported_correlation", "unsupported_claim", "correlation_mismatch"}


def test_claim_validator_passes_correct_ranking():
    ledger = _production_ledger()
    claims = [{"finding": "Technology is the most profitable category.", "title": "t"}]

    report = ClaimValidator().validate_claims(claims, ledger)

    assert not report.has_errors()


def test_claim_validator_fails_contradicted_ranking():
    ledger = _production_ledger()
    top = next(r for r in ledger if r["tool"] == "contribution_analysis")["statistics"]["top_group"]
    assert top == "Technology"
    claims = [{"finding": "Furniture is the most profitable category.", "title": "t"}]

    report = ClaimValidator().validate_claims(claims, ledger)

    assert report.has_errors()
    assert "ranking_mismatch" in {issue.code for issue in report.errors}


def test_claim_validator_fails_ranked_first_mismatch():
    ledger = _production_ledger()
    claims = [{"finding": "Furniture is ranked 1 for profit.", "title": "t"}]

    report = ClaimValidator().validate_claims(claims, ledger)

    assert report.has_errors()
    assert "ranking_mismatch" in {issue.code for issue in report.errors}


def test_claim_validator_passes_correct_ranked_first():
    ledger = _production_ledger()
    claims = [{"finding": "Technology is ranked 1 for profit.", "title": "t"}]

    report = ClaimValidator().validate_claims(claims, ledger)

    assert not report.has_errors()


def test_claim_validator_fails_unsupported_metric_claim():
    engine_ledger = InsightEngine(top_k=10).discover(_ledger_df())["evidence_ledger"]
    assert engine_ledger, "fixture must yield deterministic evidence"
    claims = [{"finding": "Customer satisfaction increased by 25% last quarter.", "title": "t"}]

    report = ClaimValidator().validate_claims(claims, engine_ledger)

    assert report.has_errors()


def test_claim_validator_empty_claims():
    validator = ClaimValidator()
    report = validator.validate_claims([], [])

    assert not report.has_errors()
    assert len(report.issues) == 0


def test_claim_validator_empty_evidence():
    claims = [{"finding": "Sales increased by 10%."}]

    validator = ClaimValidator()
    report = validator.validate_claims(claims, [])

    assert report.has_errors()
    error_codes = {issue.code for issue in report.errors}
    assert "unsupported_claim" in error_codes


def test_claim_validator_correlation_r_format():
    ledger = _production_ledger()
    pairs = next(r for r in ledger if r["tool"] == "correlation_analysis")["statistics"]["pairs"]
    assert pairs, "fixture must contain a correlation pair"
    claims = [{"finding": f"Profit and Sales are correlated (r={pairs[0]['r']:.2f}).", "title": "t"}]

    report = ClaimValidator(tolerance=0.05).validate_claims(claims, ledger)

    assert not report.has_errors()
