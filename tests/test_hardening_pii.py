"""FINDING 1 — PII redaction before LLM context construction.

Behavioral tests over the actual LLM-bound payload (build_ai_context output
and the rendered prompt string), not over the detector alone.
"""

import json

import pandas as pd

from agent.llm_client import OpenAIAnalysisClient
from analyzer.loader import (
    build_ai_context,
    detect_pii_like_fields,
    mask_pii_value,
    pii_placeholder_for_column,
    sanitized_sample,
)


RAW_NAME = "John Smith"
RAW_EMAIL = "john.smith@example.com"
RAW_PHONE = "+1 (555) 123-4567"
RAW_PHONE_PLAIN = "09171234567"


def _pii_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_name": [RAW_NAME, "Jane Doe"],
            "email": [RAW_EMAIL, "jane.doe@example.com"],
            "phone": [RAW_PHONE_PLAIN, RAW_PHONE],
            "Region": ["West", "East"],
            "Sales": [100.0, 200.0],
        }
    )


def _context_blob(context) -> str:
    return json.dumps(context, default=str)


def test_pii_columns_are_detected():
    flagged = detect_pii_like_fields(_pii_df())

    assert "customer_name" in flagged
    assert "email" in flagged
    assert "phone" in flagged


def test_raw_pii_absent_from_context_and_placeholders_present():
    df = _pii_df()
    context = build_ai_context(df, {"rows": 2, "columns": 5}, {"issues": []}, {"mean": 150.0}, [])
    blob = _context_blob(context)

    for raw in (RAW_NAME, RAW_EMAIL, RAW_PHONE_PLAIN, RAW_PHONE, "jane.doe@example.com", "Jane Doe"):
        assert raw not in blob, f"raw PII leaked into LLM context: {raw}"
    assert "[REDACTED_NAME]" in blob
    assert "[REDACTED_EMAIL]" in blob
    assert "[REDACTED_PHONE]" in blob


def test_non_pii_values_remain_available():
    df = _pii_df()
    context = build_ai_context(df, {"rows": 2, "columns": 5}, {"issues": []}, {"mean": 150.0}, [])
    blob = _context_blob(context)

    assert "West" in blob
    assert "customer_name" in context["column_names"]
    assert context["stats"] == {"mean": 150.0}
    assert any(row.get("Region") == "West" for row in context["sample"])


def test_original_dataframe_and_stats_objects_unchanged():
    df = _pii_df()
    before = df.copy(deep=True)
    stats = {"mean": 150.0, "nested": {"top_values": [RAW_EMAIL]}}
    stats_before = {"mean": 150.0, "nested": {"top_values": [RAW_EMAIL]}}

    context = build_ai_context(df, {"rows": 2, "columns": 5}, {"issues": []}, stats, [])

    pd.testing.assert_frame_equal(df, before)
    assert stats == stats_before
    assert RAW_EMAIL not in _context_blob(context)


def test_no_pii_dataset_is_not_destroyed():
    df = pd.DataFrame({"Region": ["West", "East"], "Sales": [100.0, 200.0]})
    context = build_ai_context(df, {"rows": 2, "columns": 2}, {"issues": []}, {"mean": 150.0}, [])

    assert context["pii_fields"] == []
    assert context["sample"] == [
        {"Region": "West", "Sales": 100.0},
        {"Region": "East", "Sales": 200.0},
    ]


def test_value_level_email_masked_in_unflagged_column():
    # "notes" is flagged by content, so the whole column takes the column
    # placeholder — including the legitimate cell. Legitimate values in
    # genuinely unflagged columns are covered by test_non_pii_values_... and
    # test_no_pii_dataset_is_not_destroyed.
    df = pd.DataFrame({"notes": [f"contact {RAW_EMAIL} asap", "regular note"], "Sales": [1.0, 2.0]})
    context = build_ai_context(df, {"rows": 2, "columns": 2}, {"issues": []}, {}, [])
    blob = _context_blob(context)

    assert RAW_EMAIL not in blob
    assert "regular note" not in blob
    assert "[REDACTED_PII]" in blob


def test_value_level_masking_without_column_flag():
    from analyzer.loader import redact_llm_payload

    payload = {"failed_values": [RAW_EMAIL, "plain text", 42], "ok": True}
    redacted = redact_llm_payload(payload, [])

    assert RAW_EMAIL not in json.dumps(redacted, default=str)
    assert redacted["failed_values"][0] == "[REDACTED_EMAIL]"
    assert redacted["failed_values"][1] == "plain text"
    assert redacted["failed_values"][2] == 42


def test_bare_digit_runs_in_numeric_columns_preserved():
    # An 8-digit amount is not a phone number; redaction must not eat analytics.
    df = pd.DataFrame({"order_total": [12345678, 87654321]})
    context = build_ai_context(df, {"rows": 2, "columns": 1}, {"issues": []}, {}, [])

    assert "12345678" in _context_blob(context)
    assert "[REDACTED_PHONE]" not in _context_blob(context)


def test_type_inference_failure_values_are_redacted():
    df = pd.DataFrame({"contact": ["100", "200", RAW_EMAIL, "300"]})
    from analyzer.profiler import profile_dataset

    profile = profile_dataset(df)
    context = build_ai_context(df, profile, {"issues": []}, {}, [])

    assert RAW_EMAIL not in _context_blob(context)


def test_llm_prompt_string_contains_no_raw_pii():
    df = _pii_df()
    context = build_ai_context(df, {"rows": 2, "columns": 5}, {"issues": []}, {"mean": 150.0}, [])
    prompt = OpenAIAnalysisClient()._build_prompt(context)

    for raw in (RAW_NAME, RAW_EMAIL, RAW_PHONE_PLAIN, RAW_PHONE):
        assert raw not in prompt
    assert "[REDACTED_EMAIL]" in prompt


def test_background_job_context_uses_same_boundary():
    # services/analysis_jobs.py builds its LLM context through build_ai_context;
    # pin the shared choke point and its provenance marker here.
    df = _pii_df()
    context = build_ai_context(df, {"rows": 2, "columns": 5}, {"issues": []}, {"mean": 150.0}, [])

    assert sorted(context["pii_redaction"]["redacted_columns"]) == ["customer_name", "email", "phone"]
    assert RAW_EMAIL not in _context_blob(context)


def test_sanitizer_bypass_tripwire():
    # Fails if a future change stops wiring PII flags into the sample layer.
    df = _pii_df()
    flagged = detect_pii_like_fields(df)
    sample = sanitized_sample(df, pii_columns=flagged)
    blob = json.dumps(sample, default=str)

    assert RAW_EMAIL not in blob
    assert RAW_NAME not in blob
    # Without flags only pattern-level masking applies: names and bare digit
    # runs stay visible, which is exactly what the flags are for.
    unflagged = sanitized_sample(df)
    unflagged_blob = json.dumps(unflagged, default=str)
    assert RAW_NAME in unflagged_blob
    assert RAW_PHONE_PLAIN in unflagged_blob


def test_placeholder_kinds():
    assert pii_placeholder_for_column("email") == "[REDACTED_EMAIL]"
    assert pii_placeholder_for_column("phone_number") == "[REDACTED_PHONE]"
    assert pii_placeholder_for_column("customer_name") == "[REDACTED_NAME]"
    assert pii_placeholder_for_column("home_address") == "[REDACTED_ADDRESS]"
    assert pii_placeholder_for_column("account_no") == "[REDACTED_ID]"
    assert pii_placeholder_for_column("favorite_color") == "[REDACTED_PII]"


def test_mask_pii_value_edge_cases():
    assert mask_pii_value(None, column="email", pii_columns={"email"}) is None
    assert mask_pii_value("", column="email", pii_columns={"email"}) == ""
    assert mask_pii_value(150.0, column="Sales", pii_columns={"email"}) == 150.0
    assert mask_pii_value("West", column="Region", pii_columns={"email"}) == "West"
    assert mask_pii_value(9171234567, column="phone", pii_columns={"phone"}) == "[REDACTED_PHONE]"
