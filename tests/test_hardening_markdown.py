"""FINDING 2 — Markdown/input injection hardening for Streamlit sinks.

Behavioral tests over ui.sanitize.escape_markdown: untrusted values must not
be able to form Markdown structure (headings, emphasis, links, images, lists)
or carry unsafe URL schemes, while benign analytical text renders unchanged
in meaning. Precise terms: Markdown injection prevented, unsafe schemes
neutralized, untrusted content rendered as text.
"""

from ui.sanitize import escape_markdown


def _has_active_link_syntax(text: str) -> bool:
    import re

    return bool(re.search(r"(?<![\\])\[[^\]]*\]\([^)]*\)", text)) or bool(
        re.search(r"(?<![\\])!\[[^\]]*\]\([^)]*\)", text)
    )


def test_script_tag_is_neutralized():
    out = escape_markdown("<script>alert(1)</script>")

    assert "\\<script" in out  # angle brackets escaped: no live tag can form
    assert "alert(1)" in out.replace("\\", "")  # content preserved as inert text


def test_deceptive_link_cannot_form():
    out = escape_markdown("[Click me](https://example.com)")

    assert not _has_active_link_syntax(out)
    assert "Click me" in out.replace("\\", "")
    assert "https://example.com" in out.replace("\\", "")


def test_image_exfiltration_cannot_form():
    out = escape_markdown("![track](https://evil.example/pixel.png)")

    assert not _has_active_link_syntax(out)
    assert "![track]" not in out


def test_fake_heading_cannot_form():
    out = escape_markdown("# Fake heading")

    assert not out.lstrip().startswith("#")
    assert "Fake heading" in out


def test_injected_emphasis_cannot_form():
    out = escape_markdown("**Injected emphasis**")

    assert "**Injected" not in out
    assert "Injected emphasis" in out


def test_javascript_scheme_is_neutralized():
    out = escape_markdown("[malicious](javascript:alert(1))")

    assert "javascript:" not in out.lower()
    assert not _has_active_link_syntax(out)


def test_data_scheme_is_neutralized():
    out = escape_markdown("data:text/html,<script>alert(1)</script>")

    assert "data:" not in out.lower()


def test_list_injection_cannot_form():
    out = escape_markdown("- injected bullet\n1. injected ordered")

    assert not out.startswith("- ")
    assert "injected bullet" in out


def test_benign_analytical_text_keeps_meaning():
    cases = [
        "West has the highest aggregated value (190.00).",
        "Profit declined 72.9% between Jan and Mar.",
        "Relationship check: Sales and Profit show a positive correlation (r=0.98).",
        "Technology accounts for 66.7% of total Sales by Category.",
        "The dataset contains 6 rows across 5 columns.",
    ]
    for text in cases:
        out = escape_markdown(text)
        # No active link syntax may appear, and every word must survive.
        assert not _has_active_link_syntax(out)
        for word in text.split():
            stripped = word.strip(".,()%")
            assert stripped in out.replace("\\", ""), word


def test_plain_urls_as_text_are_not_destroyed():
    out = escape_markdown("See https://example.com/report for details.")

    assert "https://example.com/report" in out.replace("\\", "")


def test_none_and_non_strings():
    assert escape_markdown(None) == ""
    assert escape_markdown(190.0) == "190\\.0"
    assert escape_markdown(6) == "6"


def test_backslash_itself_is_escaped_first():
    out = escape_markdown("a\\b")

    assert out == "a\\\\b"
