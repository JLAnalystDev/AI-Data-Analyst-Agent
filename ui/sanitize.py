"""Untrusted-text handling for Streamlit rendering sinks.

Streamlit's ``st.markdown`` interprets Markdown structure (headings, emphasis,
links, images, lists) even without ``unsafe_allow_html``. Dataset values, user
questions, chat history, validator messages, evidence fields, and LLM-generated
text are all untrusted input: interpolating them raw lets data masquerade as
interface (fake headings, deceptive ``[text](url)`` links, image exfiltration
via ``![](url)``).

:func:`escape_markdown` backslash-escapes the Markdown-active characters of an
untrusted value so it renders as literal text. Trusted static Markdown
(kickers, labels, layout copy) must NOT go through this function. Content that
is already HTML-escaped for ``unsafe_allow_html`` blocks must NOT be passed
here either (different sink, already neutralized).
"""

from __future__ import annotations

from typing import Any

# Characters that carry Markdown/HTML structure. Everything else — letters,
# digits, whitespace, ``$ % , : ; ? / = " '`` — passes through so prices,
# percentages, grammar, and plain URLs-as-text render unchanged.
_ESCAPE_CHARS = frozenset("\\`*{_}[]()#+-.!|<>")

# javascript:/data:/vbscript: links are never legitimate content in an
# analytical value. Masked-link syntax is already neutralized by escaping
# brackets/parens, but bare URLs with dangerous schemes are rewritten too.
_UNSAFE_SCHEMES = ("javascript:", "data:", "vbscript:")


def escape_markdown(value: Any) -> str:
    """Render an untrusted value as literal text inside Markdown."""
    text = "" if value is None else str(value)
    out: list[str] = []
    for char in text:
        if char in _ESCAPE_CHARS:
            out.append("\\" + char)
        else:
            out.append(char)
    escaped = "".join(out)
    lowered = escaped.lower()
    for scheme in _UNSAFE_SCHEMES:
        if scheme in lowered:
            escaped = escaped.replace(scheme, scheme.replace(":", "꞉"))
            escaped = escaped.replace(scheme.capitalize(), scheme.replace(":", "꞉"))
            lowered = escaped.lower()
    return escaped


__all__ = ["escape_markdown"]
