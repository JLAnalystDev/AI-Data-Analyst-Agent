from __future__ import annotations

import atexit
import hashlib
import html
import math
import re
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from agent.llm_client import OpenAIAnalysisClient
from agent.chat_analyst import ChatAnalyst
from analyzer.cleaner import DTYPE_OPTIONS, apply_dtype_changes, suggest_dtype
from analyzer.quality import describe_issues
from analyzer.statistics import build_stats_table
from auth import Principal, has_permission, principal_from_dict, principal_to_dict
from history import HistoryManager
from logs.config import configure_logging
from logs.telemetry import TraceRecorder, default_trace_logger
from persistence.database import get_database
from persistence.retention import enforce_retention
from reports.generator import ReportGenerator, report_artifact_path
from services.reporting_service import build_report_payload
from services.access_control import AccessControl, SecurityBoundary, auth_enabled
from services.analysis_jobs import build_analysis_job
from services.analysis_service import SAFETY_CONFIG, analyze_dataframe
from services.dataset_cache import cache_scope, release_dataset_artifacts
from services.job_manager import JobManager
from services.persistence_service import PersistenceService
from ui.sanitize import escape_markdown


configure_logging()
TRACE = TraceRecorder(default_trace_logger())
PERSISTENCE = PersistenceService(retention_days=0)
enforce_retention(retention_days=PERSISTENCE.retention_days)
HISTORY = HistoryManager(database=PERSISTENCE.database)
JOBS = JobManager(database=PERSISTENCE.database, max_workers=2)
AI_CLIENT = OpenAIAnalysisClient(usage_callback=TRACE.usage)
ACCESS = AccessControl(database=PERSISTENCE.database)
atexit.register(JOBS.shutdown)

if auth_enabled() and not ACCESS.has_users():
    try:
        ACCESS.bootstrap_admin()
    except RuntimeError as exc:
        raise RuntimeError(f"Multi-user mode could not be initialized: {exc}") from exc

st.set_page_config(page_title="AI Data Analyst", layout="wide")
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
    :root { color-scheme: light; }
    html, body, .stApp, [class*="css"] { font-family: 'IBM Plex Sans', -apple-system, 'Segoe UI', sans-serif; font-size: 16px; }
    .stApp { background: #f6f7f9; color: #17202b; }
    .main .block-container { max-width: 1500px; padding: 2rem 3rem 4rem; }
    [data-testid="stHeader"] { background: rgba(246, 247, 249, .9); }
    .stApp h1, .stApp h2 { font-size: 34px; font-weight: 700; color: #17202b; }
    .stApp button { border: 1px solid #8a94a6; }
    .stApp button[kind="primary"], .stApp button[data-testid="baseButton-primary"] { border-color: #1f4fd1; }
    hr, [data-testid="stDivider"] hr { border-top: 1px solid #b9c0cb; }
    section[data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid #b9c0cb; }
    section[data-testid="stSidebar"] > div { padding: 1.25rem .9rem; }
    section[data-testid="stSidebar"] .stButton button { background: transparent; border: 1px solid transparent; text-align: left; color: #4b5563; border-radius: 8px; font-weight: 500; font-size: 16px; display: flex; align-items: center; justify-content: flex-start; gap: .25rem; width: 100%; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    section[data-testid="stSidebar"] .stButton button:hover { background: #f3f4f6; color: #17202b; }
    section[data-testid="stSidebar"] .stButton button[kind="primary"],
    section[data-testid="stSidebar"] .stButton button[data-testid="baseButton-primary"] { background: #1f4fd1; color: #ffffff; }
    section[data-testid="stSidebar"] .stButton button[kind="primary"]:hover { background: #1a44b8; }
    section[data-testid="stSidebar"] div[data-testid="stTextInput"] input { background: #ffffff; color: #17202b; font-size: 16px; }
    div[data-testid="stFileUploader"] { border: 2px dashed #1f4fd1; border-radius: 12px; background: #ffffff; padding: 1.25rem; }
    div[data-testid="stFileUploader"]:hover { border-color: #1f4fd1; }
    .sidebar-brand { padding: .25rem .4rem 1rem; border-bottom: 1px solid #b9c0cb; margin-bottom: .8rem; font-size: 1.05rem; font-weight: 700; color: #17202b; }
    .sidebar-section-label { color: #4a5565; font-size: 14px; font-weight: 600; margin: 1rem 0 .35rem .4rem; }
    .sidebar-profile { display: flex; align-items: center; gap: .6rem; padding: .8rem .4rem 0; border-top: 1px solid #b9c0cb; margin-top: 1rem; }
    .sidebar-profile-avatar { width: 30px; height: 30px; border-radius: 50%; background: #1f4fd1; color: white; font-weight: 600; display: flex; align-items: center; justify-content: center; font-size: .72rem; }
    .sidebar-profile-name { color: #17202b; font-size: 16px; font-weight: 600; }
    .sidebar-profile-plan { color: #4a5565; font-size: 14px; }
    .stCaption, .stCaption p { color: #4a5565 !important; font-size: 14px !important; }
    .metric-card { background: #ffffff; border: 1px solid #8a94a6; border-radius: 12px; padding: 1rem 1.1rem; min-height: 96px; }
    .metric-label { color: #4a5565; font-size: 14px; font-weight: 600; }
    .metric-value { color: #17202b; font-size: 1.55rem; font-weight: 700; margin-top: .45rem; }
    .section-kicker { color: #17202b; font-size: 1rem; font-weight: 600; margin: 1.4rem 0 .5rem; }
    .profile-grid { display: grid; grid-template-columns: repeat(auto-fit,minmax(150px,1fr)); gap: .7rem; }
    .profile-item { background: #ffffff; border: 1px solid #8a94a6; border-radius: 10px; padding: .85rem; }
    .profile-item span { color: #4a5565; display: block; font-size: 14px; }
    .profile-item strong { color: #17202b; display: block; font-size: 1.1rem; margin-top: .25rem; }
    .feature-card { background: #ffffff; border: 1px solid #8a94a6; border-radius: 12px; padding: 1rem; height: 100%; }
    .feature-card strong { display: block; color: #17202b; font-size: 18px; font-weight: 600; margin-bottom: .35rem; }
    .feature-card p { color: #4a5565; font-size: 14px; margin: 0; }
    .insight-card { background: #ffffff; border: 1px solid #8a94a6; border-left: 3px solid #1f4fd1; border-radius: 10px; padding: 1rem 1.1rem; margin: .6rem 0; color: #374151; }
    .stat-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; }
    .stat-card { background: #ffffff; border: 1px solid #8a94a6; border-radius: 10px; padding: 20px; height: 100%; box-sizing: border-box; }
    .stat-label { color: #4a5565; font-size: 14px; font-weight: 500; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .stat-value { color: #17202b; font-size: 32px; font-weight: 600; line-height: 1.2; white-space: nowrap; font-variant-numeric: tabular-nums; margin-top: 8px; }
    div[data-testid="stTabs"] button { font-weight: 500; }
    div[data-testid="stDataFrame"] { border: 1px solid #8a94a6; border-radius: 10px; overflow: hidden; }
    section[data-testid="stSidebar"] div[data-testid="stPopoverButton"] div[aria-hidden="true"] { display: none !important; }
    .st-key-login_wrap { display: flex; flex-direction: column; justify-content: center; min-height: 82vh; }
    .st-key-login_card { width: 100%; max-width: 420px; margin: 0 auto; background: #ffffff; border: 1px solid #8a94a6; border-radius: 12px; padding: 32px; box-sizing: border-box; }
    .login-brand { display: flex; align-items: center; gap: .5rem; color: #17202b; font-size: 16px; font-weight: 700; margin-bottom: 1.25rem; }
    .login-brand svg { flex: none; }
    .login-title { font-size: 28px; font-weight: 700; color: #17202b; margin: 0 0 .35rem; line-height: 1.2; }
    .login-sub { color: #4a5565; font-size: 16px; margin: 0 0 1.25rem; }
    .st-key-login_card [data-testid="stTextInput"] { margin-bottom: .75rem; }
    .st-key-login_card [data-testid="stTextInputRootElement"] { height: 48px; }
    .st-key-login_card [data-testid="stTextInput"] input { height: 48px; font-size: 16px; border: none; background: transparent; }
    .st-key-login_card [data-testid="stFormSubmitButton"] button { width: 100%; height: 48px; background: #1f4fd1; color: #ffffff; font-size: 16px; font-weight: 600; border: none; border-radius: 8px; }
    .st-key-login_card [data-testid="stFormSubmitButton"] button:hover { background: #1a44b8; }
    [data-testid="stTextInputRootElement"] {
        border: 1.5px solid #6b7688 !important;
        border-radius: 8px !important;
        background: #ffffff !important;
    }
    [data-testid="stTextInputRootElement"]:focus-within {
        border-color: #1f4fd1 !important;
        box-shadow: 0 0 0 2px rgba(31, 79, 209, 0.25) !important;
    }
    [data-testid="stTextInput"] button {
        border: none !important;
    }
    @media (max-width: 480px) {
        .main .block-container { padding-left: 16px; padding-right: 16px; }
        .st-key-login_card { padding: 20px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _file_key(uploaded_file: Any) -> str:
    payload = uploaded_file.getvalue()
    return hashlib.sha256((uploaded_file.name + str(len(payload))).encode() + payload).hexdigest()


def _fmt(value: Any) -> str:
    if isinstance(value, float) and not math.isfinite(value):
        return "n/a"
    if isinstance(value, (int, float)):
        return f"{value:,.2f}".rstrip("0").rstrip(".")
    return str(value)


def _metric_card(label: str, value: Any) -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{html.escape(label)}</div>'
        f'<div class="metric-value">{html.escape(_fmt(value))}</div></div>',
        unsafe_allow_html=True,
    )


def _stat_cards(items: list) -> None:
    """Render a responsive grid of stat cards from (label, value) pairs."""
    cards = "".join(
        f'<div class="stat-card"><div class="stat-label">{html.escape(str(label))}</div>'
        f'<div class="stat-value">{html.escape(_fmt(value))}</div></div>'
        for label, value in items
    )
    st.markdown(f'<div class="stat-grid">{cards}</div>', unsafe_allow_html=True)


def _profile_cards(profile: Dict[str, Any]) -> None:
    values = [
        ("Numeric", len(profile.get("numeric_columns", [])), "Measures"),
        ("Categorical", len(profile.get("categorical_columns", [])), "Dimensions"),
        ("Date columns", len(profile.get("datetime_columns", [])), "Time fields"),
        ("Duplicates", profile.get("duplicate_rows", 0), "Exact duplicate rows"),
    ]
    st.markdown('<div class="profile-grid">' + "".join(
        f'<div class="profile-item"><span>{html.escape(label)}</span><strong>{html.escape(_fmt(value))}</strong>'
        f'<span>{html.escape(note)}</span></div>' for label, value, note in values
    ) + "</div>", unsafe_allow_html=True)


def _profile_cards_interactive(profile: Dict[str, Any]) -> None:
    """Dataset profile items with 'View details' buttons where a count > 0."""
    items = [
        ("Numeric", len(profile.get("numeric_columns", [])), "numeric"),
        ("Categorical", len(profile.get("categorical_columns", [])), "categorical"),
        ("Date columns", len(profile.get("datetime_columns", [])), "datetime"),
        ("Duplicates", int(profile.get("duplicate_rows", 0) or 0), "duplicates"),
    ]
    columns = st.columns(4)
    for column, (label, count, detail_kind) in zip(columns, items):
        with column:
            _metric_card(label, count)
            if count > 0 and st.button("View details", key=f"profile_{detail_kind}", use_container_width=True):
                if detail_kind == "duplicates":
                    _dialog_duplicates()
                else:
                    st.session_state["column_filter"] = detail_kind
                    _dialog_columns()


def _insight_sections(insights: str, evidence_ledger: list | None = None) -> None:
    if not insights:
        st.info("No AI insights available for this dataset.")
        return
    sections = [section.strip() for section in insights.split("\n\n") if section.strip()]
    if len(sections) == 1:
        st.markdown(f'<div class="insight-card">{html.escape(insights).replace(chr(10), "<br>")}</div>', unsafe_allow_html=True)
        if evidence_ledger:
            _render_evidence_for_insight(0, evidence_ledger)
        return
    for index, section in enumerate(sections):
        lines = section.splitlines()
        heading = lines[0].lstrip("# ") if lines else "Insight"
        body_lines = [line for line in lines[1:] if line.strip()]
        body = "<br>".join(html.escape(line) for line in body_lines) if body_lines else ""
        st.markdown(
            f'<div class="insight-card"><strong>{html.escape(heading)}</strong>'
            f'{f"<div style=\"margin-top:.45rem\">{body}</div>" if body else ""}</div>', unsafe_allow_html=True
        )
        if evidence_ledger:
            _render_evidence_for_insight(index, evidence_ledger)


def _render_evidence_for_insight(insight_index: int, evidence_ledger: list) -> None:
    if insight_index < len(evidence_ledger):
        record = evidence_ledger[insight_index]
        # All interpolated record fields are dataset- or model-derived and
        # therefore untrusted: escape Markdown structure so values render as
        # literal text instead of headings, links, or emphasis.
        with st.expander("Evidence", expanded=False):
            st.markdown(f"**Tool:** {escape_markdown(record.get('tool', 'unknown'))}")
            st.markdown(f"**Metric:** {escape_markdown(record.get('parameters', {}).get('metric') or record.get('parameters', {}).get('value_col') or 'N/A')}")
            if record.get('parameters', {}).get('category_col') or record.get('parameters', {}).get('dimension_col'):
                st.markdown(f"**Dimension:** {escape_markdown(record.get('parameters', {}).get('category_col') or record.get('parameters', {}).get('dimension_col'))}")
            st.markdown(f"**Rows analyzed:** {record.get('rows_analyzed', 'N/A'):,}")
            if record.get('statistics'):
                stats = record['statistics']
                if isinstance(stats, dict):
                    for key, value in stats.items():
                        if value is not None:
                            st.markdown(f"**{escape_markdown(key.replace('_', ' ').title())}:** {escape_markdown(value)}")
            if record.get('limitations'):
                st.markdown("**Limitations:**")
                for lim in record['limitations']:
                    st.markdown(f"- {escape_markdown(lim)}")
            st.caption(f"Run ID: {record.get('run_id', 'N/A')} | Dataset ID: {record.get('dataset_id', 'N/A')}")


@st.cache_data(show_spinner=False, max_entries=32)
def _analyze(df: pd.DataFrame, scope: str = "local:local") -> Dict[str, Any]:
    analysis = analyze_dataframe(df, config=SAFETY_CONFIG)
    return {"profile": analysis.profile, "issues": analysis.issues, "stats": analysis.stats, "charts": analysis.charts}

_ANALYSIS_JOB_POLL_SECONDS = 1.0

_REPORT_OUTPUT_DIR = Path(__file__).resolve().parent / "reports" / "output"


def _session_principal() -> Principal | None:
    """Return the authenticated principal for this browser session, if any."""
    return principal_from_dict(st.session_state.get("principal"))


def _active_principal() -> Principal:
    """Identity used for this session: the signed-in user, or local mode."""
    principal = _session_principal()
    if principal is not None:
        return principal
    return ACCESS.local_principal()


def _set_principal(principal: Principal) -> None:
    st.session_state["principal"] = principal_to_dict(principal)


_LOGIN_ICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="none">'
    '<rect x="3" y="12" width="4" height="9" rx="1" fill="#1f4fd1"/>'
    '<rect x="10" y="7" width="4" height="14" rx="1" fill="#1f4fd1"/>'
    '<rect x="17" y="3" width="4" height="18" rx="1" fill="#1f4fd1"/>'
    "</svg>"
)


def _render_login() -> bool:
    """Render the login gate; returns True when a principal is active."""
    if not auth_enabled():
        return True
    if _session_principal() is not None:
        return True

    with st.container(key="login_wrap"):
        with st.container(key="login_card"):
            st.markdown(
                f'<div class="login-brand">{_LOGIN_ICON_SVG}<span>AI Data Analyst</span></div>',
                unsafe_allow_html=True,
            )
            st.markdown('<div class="login-title">Sign in</div>', unsafe_allow_html=True)
            st.markdown('<p class="login-sub">Sign in to open your workspace.</p>', unsafe_allow_html=True)
            with st.form("login_form"):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Sign in")
            if submitted:
                if not (username or "").strip() or not (password or ""):
                    st.error("Enter your username and password.")
                else:
                    principal = ACCESS.authenticate(username or "", password or "")
                    if principal is None:
                        st.error("Incorrect username or password.")
                    else:
                        _set_principal(principal)
                        st.rerun()
    return False


def _render_team_page(boundary: SecurityBoundary) -> None:
    """Team management: users table on the left, provisioning form on the right."""
    st.header("Team")
    users = ACCESS.list_users(boundary.principal)
    tenant_names = {tenant["tenant_id"]: tenant["name"] for tenant in ACCESS.tenants.list()}
    table = [
        {
            "User": user["username"],
            "Role": user["role"],
            "Organization": tenant_names.get(user["tenant_id"]) or user["tenant_id"],
            "Status": "Active" if user["enabled"] else "Disabled",
        }
        for user in users
    ]
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Users")
        if table:
            st.dataframe(table, hide_index=True, use_container_width=True)
        else:
            st.info("No users found.")
    with right:
        st.subheader("Add a user")
        with st.form("provision_user", clear_on_submit=True):
            new_username = st.text_input("Username", key="pu_user")
            new_password = st.text_input("Password", type="password", key="pu_pass")
            new_role = st.selectbox("Role", ["analyst", "viewer"], key="pu_role")
            new_tenant = st.text_input("Organization (blank = my own)", key="pu_tenant")
            if st.form_submit_button("Create user", use_container_width=True):
                try:
                    ACCESS.create_user(
                        boundary.principal,
                        username=new_username,
                        password=new_password,
                        role=new_role,
                        tenant_name=new_tenant.strip() or None,
                    )
                    st.success(f"Created user {new_username}.")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))


def _preload_chart_libs() -> None:
    """Warm matplotlib/seaborn in the background so the first chart is fast."""
    try:
        import matplotlib.pyplot  # noqa: F401
        import seaborn  # noqa: F401
    except Exception:
        pass


threading.Thread(target=_preload_chart_libs, daemon=True, name="chart-libs-preload").start()


def _render_chart(df: pd.DataFrame, chart: Dict[str, Any]):
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="darkgrid")
    fig, ax = plt.subplots(figsize=(9, 5))

    if chart["type"] == "histogram":
        sns.histplot(df[chart["x"]].dropna(), kde=True, ax=ax)
        ax.set_xlabel(chart["x"])

    elif chart["type"] == "agg_bar":
        labels, values = chart["labels"][:30], chart["values"][:30]
        sns.barplot(x=labels, y=values, ax=ax)
        ax.set_xlabel(chart["x"])
        ax.set_ylabel(f"{chart['agg']} of {chart['y']}")
        ax.tick_params(axis="x", rotation=75)

    elif chart["type"] == "bar":
        labels, values = chart["labels"][:30], chart["values"][:30]
        sns.barplot(x=labels, y=values, ax=ax)
        ax.set_xlabel(chart["title"])
        ax.set_ylabel("count")
        ax.tick_params(axis="x", rotation=75)

    elif chart["type"] == "scatter":
        sns.scatterplot(data=df, x=chart["x"], y=chart["y"], ax=ax, alpha=0.6)

    elif chart["type"] == "heatmap":
        corr_df = pd.DataFrame(chart["matrix"], index=chart["columns"], columns=chart["columns"])
        sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=ax)

    else:
        data = df.head(2_000)
        top_categories = data[chart["x"]].value_counts().head(15).index
        sns.boxplot(data=data[data[chart["x"]].isin(top_categories)], x=chart["x"], y=chart["y"], ax=ax)
        ax.tick_params(axis="x", rotation=75)

    ax.set_title(chart["title"])
    fig.tight_layout()
    return fig


def _issue_detail_fallback(issue: Dict[str, Any], profile: Dict[str, Any]) -> Dict[str, Any]:
    """Best-effort detail for projects saved before issue_details existed."""
    issue_type = issue.get("type") or "unknown"
    detail: Dict[str, Any] = {
        "type": issue_type,
        "affected_columns": [],
        "affected_rows": None,
        "suggested_fix": "",
        "missing_breakdown": [],
        "sample": [],
    }
    extra = issue.get("details") or {}
    if issue_type == "missing_values":
        missing = profile.get("missing_values") or {}
        total_rows = profile.get("rows") or 0
        breakdown = [
            {
                "column": col,
                "missing_count": count,
                "missing_pct": round(count / total_rows * 100, 1) if total_rows else None,
                "explanation": None,
            }
            for col, count in missing.items()
            if count
        ]
        breakdown.sort(key=lambda item: -(item["missing_count"] or 0))
        detail["missing_breakdown"] = breakdown
        detail["affected_columns"] = [item["column"] for item in breakdown]
        detail["affected_rows"] = sum(item["missing_count"] or 0 for item in breakdown) or None
    elif issue_type == "duplicate_columns":
        detail["affected_columns"] = [str(col) for col in (extra.get("duplicate_columns") or [])]
    return detail


def _render_issue_details(project: Dict[str, Any], only_index: int | None = None) -> None:
    """Render per-issue detail inside a dialog or popover."""
    issues = project.get("issues") or []
    if not issues:
        st.info("No issues found")
        return
    details = project.get("issue_details") or []
    profile = project.get("profile") or {}
    indices = [only_index] if only_index is not None else list(range(len(issues)))
    for position, index in enumerate(indices):
        if index is None or index >= len(issues):
            continue
        issue = issues[index]
        st.markdown(f"**{html.escape(str(issue.get('type', 'issue')).replace('_', ' ').title())}**")
        st.write(issue.get("message", ""))
        detail = details[index] if index < len(details) else _issue_detail_fallback(issue, profile)
        columns = detail.get("affected_columns") or []
        if columns:
            st.write("**Affected columns:** " + ", ".join(str(col) for col in columns))
        rows = detail.get("affected_rows")
        st.write(f"**Affected rows:** {rows:,}" if isinstance(rows, int) else "**Affected rows:** n/a")
        if detail.get("suggested_fix"):
            st.write(f"**Suggested fix:** {detail['suggested_fix']}")
        breakdown = detail.get("missing_breakdown") or []
        if breakdown:
            st.markdown("**Missing values by column** (highest first)")
            breakdown_df = pd.DataFrame(
                [
                    {
                        "Column": item["column"],
                        "Missing": item.get("missing_count"),
                        "Pct": f"{item.get('missing_pct')}%" if item.get("missing_pct") is not None else "n/a",
                    }
                    for item in breakdown
                ]
            )
            st.dataframe(breakdown_df, hide_index=True, use_container_width=True)
            explained = [item for item in breakdown if item.get("explanation")]
            for item in explained:
                st.caption(f"{item['column']}: {item['explanation']}")
        sample = detail.get("sample") or []
        if sample:
            st.markdown(f"**Preview of affected rows** (up to {min(len(sample), 100)} of {rows:,})" if isinstance(rows, int) else f"**Preview of affected rows** ({len(sample)})")
            st.dataframe(pd.DataFrame(sample).head(100), hide_index=True, use_container_width=True)
        if position < len(indices) - 1:
            st.divider()


# --- Interactive detail dialogs (live workspace) -----------------------------
# All dialogs read the in-session dataframe/analysis from st.session_state and
# render read-only previews capped at 100 rows. Counts always come from the
# same profile/issues objects shown on the cards.


def _session_df() -> pd.DataFrame | None:
    df = st.session_state.get("df")
    return df if isinstance(df, pd.DataFrame) else None


def _session_profile() -> Dict[str, Any]:
    analysis = st.session_state.get("analysis") or {}
    return analysis.get("profile") or {}


def _columns_detail_frame(df: pd.DataFrame, profile: Dict[str, Any], columns: Any = None) -> pd.DataFrame:
    """Column inventory: type, missing count, and up to 3 sample values."""
    missing = profile.get("missing_values") or {}
    target = list(columns) if columns is not None else list(df.columns)
    rows = []
    for col in target:
        if col not in df.columns:
            continue
        samples = df[col].dropna().head(3)
        rows.append(
            {
                "Column": col,
                "Type": str(df[col].dtype),
                "Missing": int(missing.get(col, 0) or 0),
                "Samples": " | ".join(str(value) for value in samples.tolist()),
            }
        )
    return pd.DataFrame(rows)


@st.dialog("Preview data")
def _dialog_data_preview() -> None:
    df = _session_df()
    if df is None:
        st.info("No dataset loaded.")
        return
    shown = min(len(df), 100)
    st.caption(f"Showing first {shown:,} of {len(df):,} rows")
    st.dataframe(df.head(100), hide_index=True, use_container_width=True)


@st.dialog("Columns")
def _dialog_columns() -> None:
    df = _session_df()
    if df is None:
        st.info("No dataset loaded.")
        return
    profile = _session_profile()
    column_filter = st.session_state.get("column_filter")
    columns = None
    if column_filter == "numeric":
        columns = profile.get("numeric_columns")
    elif column_filter == "categorical":
        columns = profile.get("categorical_columns")
    elif column_filter == "datetime":
        columns = profile.get("datetime_columns")
    frame = _columns_detail_frame(df, profile, columns)
    if frame.empty:
        st.info("No columns to show.")
        return
    st.dataframe(frame, hide_index=True, use_container_width=True)


@st.dialog("Missing values")
def _dialog_missing_values() -> None:
    df = _session_df()
    profile = _session_profile()
    missing = {col: int(count) for col, count in (profile.get("missing_values") or {}).items() if count}
    if not missing:
        st.info("No missing values found.")
        return
    total_rows = profile.get("rows") or (len(df) if df is not None else 0)
    frame = pd.DataFrame(
        [
            {
                "Column": col,
                "Missing": count,
                "Pct": f"{round(count / total_rows * 100, 1)}%" if total_rows else "n/a",
            }
            for col, count in sorted(missing.items(), key=lambda item: -item[1])
        ]
    )
    st.dataframe(frame, hide_index=True, use_container_width=True)


@st.dialog("Duplicates")
def _dialog_duplicates() -> None:
    df = _session_df()
    profile = _session_profile()
    if df is None:
        st.info("No dataset loaded.")
        return
    duplicate_count = int(profile.get("duplicate_rows", 0) or 0)
    st.write(f"**{duplicate_count:,}** duplicate rows detected (matches the card count).")
    involved = df.loc[df.duplicated(keep=False)]
    shown = min(len(involved), 100)
    st.caption(f"Preview of up to 100 affected rows — showing {shown:,} of {len(involved):,} rows involved in duplicates")
    st.dataframe(involved.head(100), hide_index=True, use_container_width=True)


_ISSUE_ROW_TYPES = {"missing_values", "duplicate_rows", "duplicate_ids"}


def _issue_has_row_details(issue: Dict[str, Any], df: pd.DataFrame | None) -> bool:
    """Whether an issue can show affected rows (row-level issues only)."""
    if issue.get("type") not in _ISSUE_ROW_TYPES or df is None:
        return False
    if issue.get("type") == "duplicate_ids":
        match = re.search(r"'([^']+)'", issue.get("message") or "")
        return bool(match and match.group(1) in df.columns)
    return True


@st.dialog("Issue details")
def _dialog_issue_details() -> None:
    df = _session_df()
    analysis = st.session_state.get("analysis") or {}
    issues = analysis.get("issues") or []
    index = st.session_state.get("issue_index")
    if df is None or index is None or index >= len(issues):
        st.info("No issue selected.")
        return
    issue = issues[index]
    detail = describe_issues(df, [issue])[0]
    st.markdown(f"**{html.escape(str(issue.get('type', 'issue')).replace('_', ' ').title())}**")
    st.write(issue.get("message", ""))
    columns = detail.get("affected_columns") or []
    if columns:
        st.write("**Affected columns:** " + ", ".join(str(col) for col in columns))
    rows = detail.get("affected_rows")
    st.write(f"**Affected rows:** {rows:,}" if isinstance(rows, int) else "**Affected rows:** n/a")
    if detail.get("suggested_fix"):
        st.write(f"**Suggested fix:** {detail['suggested_fix']}")
    breakdown = detail.get("missing_breakdown") or []
    if breakdown:
        st.markdown("**Missing values by column** (highest first)")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Column": item["column"],
                        "Missing": item.get("missing_count"),
                        "Pct": f"{item.get('missing_pct')}%" if item.get("missing_pct") is not None else "n/a",
                    }
                    for item in breakdown
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
    sample = detail.get("sample") or []
    if sample:
        st.markdown(f"**Preview of affected rows** (up to {len(sample)} rows)")
        st.dataframe(pd.DataFrame(sample), hide_index=True, use_container_width=True)
    elif rows == 0:
        st.info("No affected rows to preview.")


@st.dialog("Issue details")
def _dialog_saved_issues() -> None:
    _render_issue_details(st.session_state.get("view_project") or {})


@st.dialog("Issue details")
def _dialog_saved_issue() -> None:
    project = st.session_state.get("view_project") or {}
    _render_issue_details(project, only_index=st.session_state.get("saved_issue_index"))


def _dataset_still_referenced(boundary: SecurityBoundary, digest: str, exclude_id: str) -> bool:
    """True when another saved analysis in ANY organization uses the same file.

    Scans every tenant's projects but only reads the ``dataset_checksum``
    field — no other organization's analysis data is exposed or displayed.
    """
    try:
        summaries = boundary.history.get_analyses()
    except Exception:
        return True
    for summary in summaries:
        if summary.get("id") == exclude_id:
            continue
        try:
            full = boundary.history.get_analysis(summary["id"])
        except Exception:
            continue
        if full and full.get("dataset_checksum") == digest:
            return True
    return False


def _original_file_available(project: Dict[str, Any]) -> Optional[bool]:
    """Whether the uploaded file backing a saved analysis is still stored.

    Returns ``None`` when the project predates dataset tracking (unknown),
    ``False`` when the stored object is gone, ``True`` when it exists. Checks
    the physical object in the caller's own tenant folder (plus the legacy
    flat layout) — other organizations' files are never touched.
    """
    dataset_id = project.get("dataset_id")
    if not dataset_id:
        return None
    store = PERSISTENCE.store
    tenant = _active_principal().tenant_id
    if store.exists(dataset_id, tenant_id=tenant):
        return True
    root = getattr(store, "root", None)
    if root is not None:
        flat_dir = Path(root) / dataset_id
        if flat_dir.exists() and any(flat_dir.glob("dataset.*")):
            return True
    return False


def _dataset_in_use_same_tenant(boundary: SecurityBoundary, dataset_id: str, exclude_id: str) -> bool:
    """True when another saved analysis in the caller's organization uses this dataset."""
    tenant = boundary.tenant_id
    try:
        summaries = boundary.history.get_analyses(tenant_id=tenant)
    except Exception:
        return True
    for summary in summaries:
        if summary.get("id") == exclude_id:
            continue
        try:
            full = boundary.history.get_analysis(summary["id"], tenant_id=tenant)
        except Exception:
            continue
        if full and full.get("dataset_id") == dataset_id:
            return True
    return False


def _remove_stored_upload(boundary: SecurityBoundary, dataset_id: str) -> None:
    """Delete the datasets row and the stored upload for one organization."""
    tenant = boundary.tenant_id
    try:
        record = PERSISTENCE.datasets.get(dataset_id, tenant_id=tenant)
    except Exception:
        record = None
    if record is None:
        return
    try:
        PERSISTENCE.datasets.delete(dataset_id, tenant_id=tenant)
    except Exception:
        pass
    removed = False
    storage_key = record.get("storage_key") or ""
    root = getattr(PERSISTENCE.store, "root", None)
    if storage_key and root is not None:
        try:
            obj_file = Path(storage_key)
            if not obj_file.is_absolute():
                obj_file = Path.cwd() / obj_file
            obj_dir = obj_file.parent
            root_resolved = Path(root).resolve()
            if obj_dir.resolve().is_relative_to(root_resolved) and obj_dir.exists():
                shutil.rmtree(obj_dir, ignore_errors=True)
                removed = True
        except OSError:
            pass
    if not removed:
        try:
            PERSISTENCE.store.delete(dataset_id, tenant_id=tenant)
        except Exception:
            pass


def _delete_project(boundary: SecurityBoundary, project: Dict[str, Any], project_id: Optional[str] = None) -> None:
    """Delete an analysis, its Parquet copy, caches, and stored upload."""
    project_id = project_id or project.get("id")
    digest = project.get("dataset_checksum")
    referenced = _dataset_still_referenced(boundary, digest, project_id) if digest else False
    dataset_id = project.get("dataset_id")
    upload_in_use = _dataset_in_use_same_tenant(boundary, dataset_id, project_id) if dataset_id else True
    boundary.delete_project(project_id)
    release_dataset_artifacts(project, referenced=referenced)
    if dataset_id and not upload_in_use:
        _remove_stored_upload(boundary, dataset_id)


@st.dialog("Delete analysis")
def _dialog_delete_project() -> None:
    pending = st.session_state.get("pending_delete_project") or {}
    project_id = pending.get("id")
    name = pending.get("name") or "this file"
    st.write(f"Delete {name}? This can't be undone.")
    cancel_col, delete_col = st.columns(2)
    with cancel_col:
        if st.button("Cancel", use_container_width=True):
            st.session_state.pop("pending_delete_project", None)
            st.rerun()
    with delete_col:
        if st.button("Delete", type="primary", use_container_width=True):
            principal = _active_principal()
            boundary = SecurityBoundary(
                principal,
                database=PERSISTENCE.database,
                persistence=PERSISTENCE,
                history=HISTORY,
                jobs=JOBS,
            )
            project = boundary.get_project(project_id) or {"id": project_id}
            _delete_project(boundary, project, project_id)
            st.session_state.pop("pending_delete_project", None)
            st.session_state.pop("view_project", None)
            st.session_state.pop("confirm_delete_project", None)
            if st.session_state.get("active_project_id") == project_id:
                st.session_state.pop("active_project_id", None)
            st.toast("File deleted")
            st.rerun()


def _render_saved_project(project: Dict[str, Any]) -> None:
    st.session_state["view_project"] = project
    st.header(project.get("name", "Saved analysis"))
    profile = project.get("profile", {})
    st.caption(
        f"{profile.get('rows', 0):,} rows · {project.get('filename', 'dataset')} · "
        f"Saved {project.get('created_at', '')[:19].replace('T', ' ')}"
    )
    if _original_file_available(project) is False:
        st.info("The original file for this analysis is no longer stored. Please re-upload this file to run new analyses on it.")
    _stat_cards([
        ("Rows", profile.get("rows", 0)),
        ("Columns", profile.get("columns", 0)),
        ("Missing values", sum(profile.get("missing_values", {}).values())),
        ("Issues", len(project.get("issues", []))),
    ])
    _, details_col = st.columns([3, 1])
    with details_col:
        if st.button("View details", key="saved_issues_details"):
            _dialog_saved_issues()
    st.markdown('<div class="section-kicker">Dataset profile</div>', unsafe_allow_html=True)
    _profile_cards(profile)
    st.markdown('<div class="section-kicker">Data quality</div>', unsafe_allow_html=True)
    if project.get("issues"):
        for issue_index, issue in enumerate(project["issues"]):
            issue_col, button_col = st.columns([5, 1])
            with issue_col:
                st.warning(f"{issue.get('type', 'issue')}: {issue.get('message', '')}")
            with button_col:
                if st.button("View details", key=f"saved_issue_{issue_index}"):
                    st.session_state["saved_issue_index"] = issue_index
                    _dialog_saved_issue()
    else:
        st.success("No quality issues detected.")
    st.markdown('<div class="section-kicker">Statistical analysis</div>', unsafe_allow_html=True)
    for key, value in project.get("stats", {}).items():
        with st.expander(key.replace("_", " ").title()):
            st.write(value)
    if project.get("insights"):
        st.markdown('<div class="section-kicker">AI insights</div>', unsafe_allow_html=True)
        _insight_sections(project["insights"], project.get("evidence_ledger"))
    st.info("Saved results are shown without reloading or reprocessing the original dataset.")


def _sidebar_item(item: Dict[str, Any], boundary: SecurityBoundary) -> None:
    """Render one history row: clickable name, row count, and a delete menu."""
    can_delete = has_permission(boundary.principal.role, "project.delete")
    name_col, menu_col = st.sidebar.columns([5, 1])
    with name_col:
        if st.button(item["name"], key=f"open_{item['id']}", use_container_width=True):
            st.session_state["active_project_id"] = item["id"]
            st.session_state["page"] = "home"
            st.rerun()
        st.caption(f"{item['rows']:,} rows")
    if can_delete:
        with menu_col:
            with st.popover("", icon=":material/more_vert:"):
                if st.button("Delete", key=f"row_delete_{item['id']}", use_container_width=True):
                    st.session_state["pending_delete_project"] = {"id": item["id"], "name": item["name"]}
                    st.rerun()


def _render_sidebar(boundary: SecurityBoundary) -> None:
    st.sidebar.markdown('<div class="sidebar-brand">AI Data Analyst</div>', unsafe_allow_html=True)
    if st.sidebar.button("+ New analysis", type="primary", use_container_width=True):
        st.session_state.pop("active_project_id", None)
        st.session_state.pop("analysis_key", None)
        st.session_state["uploader_nonce"] = st.session_state.get("uploader_nonce", 0) + 1
        st.session_state["page"] = "home"
        st.rerun()

    search = st.sidebar.text_input("Search analyses", placeholder="Search analyses", label_visibility="collapsed")
    analyses = boundary.list_projects()
    if search.strip():
        needle = search.strip().lower()
        analyses = [item for item in analyses if needle in item["name"].lower()]
    pinned_items = [item for item in analyses if item.get("pinned")]
    recent_items = [item for item in analyses if not item.get("pinned")]
    if pinned_items:
        st.sidebar.markdown('<div class="sidebar-section-label">Pinned</div>', unsafe_allow_html=True)
        for item in pinned_items[:20]:
            _sidebar_item(item, boundary)
    st.sidebar.markdown('<div class="sidebar-section-label">Recent</div>', unsafe_allow_html=True)
    if not recent_items:
        st.sidebar.caption("No analyses yet.")
    for item in recent_items[:30]:
        _sidebar_item(item, boundary)

    if not auth_enabled():
        st.sidebar.caption("Single-user mode (AUTH_ENABLED=false)")

    st.sidebar.divider()
    if has_permission(boundary.principal.role, "user.manage"):
        if st.sidebar.button("Team", use_container_width=True):
            st.session_state["page"] = "team"
            st.rerun()
    if st.sidebar.button("Settings", use_container_width=True):
        st.session_state["page"] = "settings"
        st.rerun()

    tenant = ACCESS.tenants.get(boundary.principal.tenant_id) or {}
    org_name = tenant.get("name") or boundary.principal.tenant_id
    display_name = boundary.principal.display_name or boundary.principal.username
    initials = "".join(word[0] for word in display_name.split() if word)[:2].upper() or "U"
    st.sidebar.markdown(
        f'<div class="sidebar-profile"><div class="sidebar-profile-avatar">{initials}</div>'
        f'<div><div class="sidebar-profile-name">{html.escape(display_name)}</div>'
        f'<div class="sidebar-profile-plan">{html.escape(boundary.principal.role)} · {html.escape(org_name)}</div></div></div>',
        unsafe_allow_html=True,
    )
    if auth_enabled() and st.sidebar.button("Sign out", use_container_width=True):
        for key in ("principal", "active_project_id", "analysis_key", "analysis_job_id", "df", "analysis", "insights", "project_id", "page"):
            st.session_state.pop(key, None)
        st.rerun()


def _render_saved_controls(project_id: str, project: Dict[str, Any], boundary: SecurityBoundary) -> None:
    can_write = has_permission(boundary.principal.role, "project.write")
    can_delete = has_permission(boundary.principal.role, "project.delete")
    cols = st.columns(4)
    with cols[0]:
        if can_write and st.button("Rename", use_container_width=True):
            st.session_state["rename_project"] = True
    with cols[1]:
        if can_write and st.button("Unpin" if project.get("pinned") else "Pin", use_container_width=True):
            boundary.set_pinned(project_id, not project.get("pinned"))
            st.rerun()
    with cols[2]:
        if can_write and st.button("Archive", use_container_width=True):
            boundary.set_archived(project_id, True)
            st.session_state.pop("active_project_id", None)
            st.rerun()
    with cols[3]:
        if can_delete and st.button("Delete", use_container_width=True):
            st.session_state["confirm_delete_project"] = True
    if st.session_state.get("rename_project"):
        new_name = st.text_input("Project name", value=project.get("name", ""))
        if st.button("Save name"):
            boundary.rename_project(project_id, new_name.strip() or project["name"])
            st.session_state.pop("rename_project")
            st.rerun()
    if st.session_state.get("confirm_delete_project"):
        st.warning("Delete this analysis? This can't be undone.")
        if st.button("Confirm delete"):
            _delete_project(boundary, project, project_id)
            st.session_state.pop("confirm_delete_project")
            st.session_state.pop("active_project_id", None)
            st.rerun()


def _render_chat_analyst(df: pd.DataFrame, file_key: str, boundary: SecurityBoundary) -> None:
    """Render the conversational analyst for the currently loaded dataset."""
    if st.session_state.get("chat_dataset_key") != file_key:
        st.session_state["chat_dataset_key"] = file_key
        st.session_state["chat_messages"] = []
        st.session_state["query_history"] = []
        st.session_state["conversation_memory"] = {}

    messages = st.session_state.setdefault("chat_messages", [])
    history = st.session_state.setdefault("query_history", [])
    analyst = ChatAnalyst(memory=st.session_state.setdefault("conversation_memory", {}), run_saver=boundary.save_run)

    history_col, action_col = st.columns([4, 1])
    with history_col:
        st.caption("Questions and answers stay in this browser session and reset when the dataset changes.")
    with action_col:
        if st.button("Clear chat", key="clear_chat", use_container_width=True):
            st.session_state["chat_messages"] = []
            st.session_state["query_history"] = []
            st.session_state["conversation_memory"] = {}
            st.rerun()

    for message in messages:
        with st.chat_message(message["role"]):
            st.caption(message.get("timestamp", ""))
            st.markdown(escape_markdown(message["content"]))
            if message["role"] == "assistant" and message.get("card"):
                card = message["card"]
                st.markdown(f"**Evidence:** {escape_markdown(card['evidence'])}")
                st.markdown(f"**Business interpretation:** {escape_markdown(card['interpretation'])}")
                st.markdown(f"**Recommended next action:** {escape_markdown(card['next_action'])}")
                st.markdown(f"**Confidence:** {escape_markdown(card['confidence'])}")
                trace = card["trace"]
                with st.expander("Agent Execution Trace"):
                    st.write(f"**Selected tool:** {trace.get('tool') or 'None'}")
                    st.write(f"**Reasoning:** {trace.get('reasoning', '')}")
                    st.write(f"**Execution status:** {trace.get('status', 'unknown').title()}")
                    st.write(f"**Execution time:** {trace.get('execution_time', 0.0):.2f} seconds")
                    st.write(f"**Returned records:** {trace.get('records', 0):,}")

    question = st.chat_input("Ask a question about the uploaded dataset")
    if question:
        timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
        st.session_state["chat_messages"].append({"role": "user", "content": question, "timestamp": timestamp})
        with st.chat_message("user"):
            st.caption(timestamp)
            st.markdown(escape_markdown(question))
        with st.chat_message("assistant"):
            with st.spinner("Analyzing the dataset..."):
                card = analyst.ask_goal(df, question, messages)
            st.caption(card["timestamp"][:19].replace("T", " "))
            st.markdown(escape_markdown(card["answer"]))
            st.markdown(f"**Evidence:** {escape_markdown(card['evidence'])}")
            st.markdown(f"**Business interpretation:** {escape_markdown(card['interpretation'])}")
            st.markdown(f"**Recommended next action:** {escape_markdown(card['next_action'])}")
            st.markdown(f"**Confidence:** {escape_markdown(card['confidence'])}")
            with st.expander("Agent Execution Trace"):
                trace = card["trace"]
                st.write(f"**Selected tool:** {trace.get('tool') or 'None'}")
                st.write(f"**Reasoning:** {trace.get('reasoning', '')}")
                st.write(f"**Execution status:** {trace.get('status', 'unknown').title()}")
                st.write(f"**Execution time:** {trace.get('execution_time', 0.0):.2f} seconds")
                st.write(f"**Returned records:** {trace.get('records', 0):,}")
        st.session_state["chat_messages"].append({"role": "assistant", "content": card["answer"], "timestamp": card["timestamp"][:19].replace("T", " "), "card": card})
        history.append({"question": question, "timestamp": card["timestamp"], "tool": card["trace"].get("tool"), "execution_time": card["trace"].get("execution_time", 0.0)})
        st.rerun()

    if history:
        st.markdown('<div class="section-kicker">Query history</div>', unsafe_allow_html=True)
        for index, item in enumerate(reversed(history)):
            label = f"{item['question']} · {item.get('tool') or 'error'}"
            if st.button(f"Re-run: {label}", key=f"history_{index}", use_container_width=True):
                rerun_card = analyst.ask_goal(df, item["question"], messages)
                rerun_time = rerun_card["timestamp"][:19].replace("T", " ")
                st.session_state["chat_messages"].extend([
                    {"role": "user", "content": item["question"], "timestamp": rerun_time},
                    {"role": "assistant", "content": rerun_card["answer"], "timestamp": rerun_time, "card": rerun_card},
                ])
                history.append({"question": item["question"], "timestamp": rerun_card["timestamp"], "tool": rerun_card["trace"].get("tool"), "execution_time": rerun_card["trace"].get("execution_time", 0.0)})
                st.rerun()
    if st.button("Delete project"):
        st.session_state["confirm_delete"] = True
    if st.session_state.get("confirm_delete"):
        st.warning("Delete this analysis?")
        if st.button("Confirm delete"):
            open_id = st.session_state.get("project_id")
            project = boundary.get_project(open_id) or {"id": open_id}
            _delete_project(boundary, project, open_id)
            st.session_state.pop("active_project_id", None)
            st.session_state.pop("confirm_delete")
            st.rerun()


def _render_settings_page(boundary: SecurityBoundary) -> None:
    st.header("Settings")
    st.subheader("History")
    st.write("Delete all saved analyses in your workspace. This cannot be undone.")
    if st.button("Clear history"):
        st.session_state["confirm_clear"] = True
    if st.session_state.get("confirm_clear"):
        st.warning("Delete all saved analysis history in your workspace?")
        confirm_col, cancel_col = st.columns(2)
        with confirm_col:
            if st.button("Confirm clear"):
                boundary.clear_projects()
                st.session_state.pop("confirm_clear")
                st.session_state.pop("active_project_id", None)
                st.rerun()
        with cancel_col:
            if st.button("Cancel"):
                st.session_state.pop("confirm_clear")
                st.rerun()


def _render_home(boundary: SecurityBoundary):
    """Centered landing page; the uploader always renders so widget state persists."""
    _, center, _ = st.columns([1, 2.4, 1])
    with center:
        workspace_active = "df" in st.session_state and bool(st.session_state.get("analysis_key"))
        if not workspace_active:
            st.header("Start a new analysis")
            st.write("Upload a dataset and we'll build the dashboard, charts and insights.")
            projects = boundary.list_projects()
            recent = next((item for item in projects if not item.get("pinned")), projects[0] if projects else None)
            if recent is not None:
                with st.container(border=True):
                    resume_col, open_col = st.columns([5, 1])
                    with resume_col:
                        st.markdown(
                            f"**Pick up where you left off:** {escape_markdown(recent['name'])} · {recent['rows']:,} rows",
                        )
                    with open_col:
                        if st.button("Open", key="resume_latest"):
                            st.session_state["active_project_id"] = recent["id"]
                            st.session_state["page"] = "home"
                            st.rerun()
        uploaded_file = st.file_uploader(
            "Upload a dataset",
            type=["csv", "xlsx", "xls"],
            max_upload_size=200,
            help="CSV, XLSX or XLS — up to 200 MB. Files are processed locally.",
            key=f"dataset_upload_{st.session_state.get('uploader_nonce', 0)}",
        )
        if not workspace_active:
            features = [
                ("Dashboard", "Dataset profile, preview and key metrics at a glance."),
                ("Analytics", "Data quality checks, column type fixes and statistics."),
                ("AI Insights", "Automated insights, claim verification and a chat analyst."),
                ("Visualizations", "Generated charts plus HTML/PDF and data exports."),
            ]
            for column, (title, description) in zip(st.columns(4), features):
                with column:
                    st.markdown(
                        f'<div class="feature-card"><strong>{html.escape(title)}</strong>'
                        f'<p>{html.escape(description)}</p></div>',
                        unsafe_allow_html=True,
                    )
    return uploaded_file


def main() -> None:
    if not _render_login():
        return

    principal = _active_principal()
    boundary = SecurityBoundary(
        principal,
        database=PERSISTENCE.database,
        persistence=PERSISTENCE,
        history=HISTORY,
        jobs=JOBS,
    )

    _render_sidebar(boundary)
    if st.session_state.get("pending_delete_project"):
        _dialog_delete_project()
    page = st.session_state.get("page", "home")
    if page == "team" and has_permission(boundary.principal.role, "user.manage"):
        _render_team_page(boundary)
        return
    if page == "settings":
        _render_settings_page(boundary)
        return
    active_id = st.session_state.get("active_project_id")
    if active_id:
        project = boundary.get_project(active_id)
        if project:
            _render_saved_project(project)
            _render_saved_controls(active_id, project, boundary)
            return
        st.session_state.pop("active_project_id", None)

    uploaded_file = _render_home(boundary)
    if uploaded_file is None:
        return

    file_key = _file_key(uploaded_file)
    if st.session_state.get("analysis_key") != file_key:
        job_id = st.session_state.get("analysis_job_id")
        if not job_id:
            job_id = boundary.submit_job(
                "dataset_analysis",
                build_analysis_job(
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    history=HISTORY,
                    persistence=PERSISTENCE,
                    insights_client=AI_CLIENT,
                    owner=principal,
                ),
                input_metadata={"filename": uploaded_file.name, "file_key": file_key},
            )
            st.session_state["analysis_job_id"] = job_id
            st.caption("Analysis submitted to the background worker.")
            time.sleep(0.3)
            st.rerun()
            return

        job = boundary.job_status(job_id)
        if job is None or job["status"] in ("pending", "running"):
            progress_value = (job or {}).get("progress", 0.15)
            message = (job or {}).get("progress_message", "Analyzing dataset...")
            with st.spinner("Working in the background — the UI stays responsive."):
                st.progress(min(progress_value, 1.0), text=message)
            time.sleep(_ANALYSIS_JOB_POLL_SECONDS)
            st.rerun()
            return

        st.session_state.pop("analysis_job_id", None)
        if job["status"] == "failed":
            st.error(f"The analysis could not be completed: {job.get('error')}")
            return

        result = job.get("result")
        if result is not None:
            st.session_state.update({
                "df": result["df"],
                "analysis": result["analysis"],
                "insights": result["insights"],
                "deterministic_insights": result.get("deterministic_insights", []),
                "evidence_ledger": result.get("evidence_ledger", []),
                "claim_validation": result.get("claim_validation", []),
                "project_id": result["project_id"],
                "analysis_key": file_key,
                "filename": uploaded_file.name,
                "file_size": uploaded_file.size,
                "workspace_section": "Dashboard",
            })
            st.session_state.pop("dtype_choices", None)
            st.session_state.pop("preview_state", None)
        else:
            project_id = (job.get("result_metadata") or {}).get("project_id")
            if project_id:
                st.session_state["active_project_id"] = project_id
            st.rerun()
            return

    df = st.session_state["df"]
    analysis = st.session_state["analysis"]
    profile, issues, stats, charts = analysis["profile"], analysis["issues"], analysis["stats"], analysis["charts"]
    missing_total = sum(profile["missing_values"].values())
    title_col, preview_col = st.columns([5, 1])
    with title_col:
        st.subheader(uploaded_file.name)
        st.caption(
            f'{profile["rows"]:,} records · {profile["columns"]:,} fields · '
            f'{uploaded_file.size / 1024 / 1024:.1f} MB'
        )
    with preview_col:
        st.write("")
        if st.button("Preview data", key="preview_data_button"):
            _dialog_data_preview()

    section = st.segmented_control(
        "Section",
        ["Dashboard", "Analytics", "AI Insights", "Visualizations"],
        default="Dashboard",
        key="workspace_section",
        label_visibility="collapsed",
        width="stretch",
    )

    if section == "Dashboard":
        numeric_count = len(profile.get("numeric_columns", []))
        categorical_count = len(profile.get("categorical_columns", []))
        duplicate_count = int(profile.get("duplicate_rows", 0) or 0)
        kpi_cards = [
            ("Rows", profile["rows"], None),
            ("Columns", profile["columns"], "columns"),
            ("Missing values", missing_total, "missing" if missing_total else None),
            ("Duplicates", duplicate_count, "duplicates" if duplicate_count else None),
            ("Numeric", numeric_count, "numeric" if numeric_count else None),
            ("Categorical", categorical_count, "categorical" if categorical_count else None),
        ]
        kpi_columns = st.columns(6)
        for column, (label, value, detail_kind) in zip(kpi_columns, kpi_cards):
            with column:
                _metric_card(label, value)
                if detail_kind is not None and st.button("View details", key=f"kpi_{detail_kind}", use_container_width=True):
                    if detail_kind == "columns":
                        st.session_state["column_filter"] = None
                        _dialog_columns()
                    elif detail_kind == "missing":
                        _dialog_missing_values()
                    elif detail_kind == "duplicates":
                        _dialog_duplicates()
                    elif detail_kind in ("numeric", "categorical", "datetime"):
                        st.session_state["column_filter"] = detail_kind
                        _dialog_columns()
        st.markdown('<div class="section-kicker">Dataset profile</div>', unsafe_allow_html=True)
        _profile_cards_interactive(profile)
        st.markdown('<div class="section-kicker">Data preview</div>', unsafe_allow_html=True)
        preview_state = st.session_state.get("preview_state", {})
        stored_columns = preview_state.get("columns")
        if stored_columns is None:
            stored_columns = list(df.columns)
        else:
            stored_columns = [c for c in stored_columns if c in df.columns]
        page_size_options = [25, 50, 100]
        stored_page_size = preview_state.get("page_size", 50)
        page_size_index = page_size_options.index(stored_page_size) if stored_page_size in page_size_options else 1
        preview_search = st.text_input(
            "Search rows",
            value=preview_state.get("search", ""),
            placeholder="Search values in the preview",
            key="preview_search",
        )
        preview_columns = st.multiselect("Visible columns", list(df.columns), default=stored_columns, key="preview_columns")
        preview = df[preview_columns] if preview_columns else df.iloc[:, 0:0]
        if preview_search.strip() and not preview.empty:
            mask = preview.astype(str).apply(lambda col: col.str.contains(preview_search.strip(), case=False, na=False)).any(axis=1)
            preview = preview[mask]
        page_size = st.selectbox("Rows per page", page_size_options, index=page_size_index, key="preview_page_size")
        page_count = max(1, math.ceil(len(preview) / page_size))
        stored_page = preview_state.get("page", 1)
        page = st.number_input(
            "Page",
            min_value=1,
            max_value=page_count,
            value=min(max(1, int(stored_page)), page_count),
            step=1,
            key="preview_page",
        )
        st.session_state["preview_state"] = {
            "search": preview_search,
            "columns": list(preview_columns),
            "page_size": page_size,
            "page": page,
        }
        start = (page - 1) * page_size
        st.caption(f"Showing {min(len(preview), start + 1):,}-{min(len(preview), start + page_size):,} of {len(preview):,} matching rows")
        st.dataframe(preview.iloc[start:start + page_size], width="stretch", hide_index=True)

    elif section == "Analytics":
        st.markdown('<div class="section-kicker">Data health</div>', unsafe_allow_html=True)
        completeness = max(0.0, 100.0 * (1 - missing_total / max(1, profile["rows"] * profile["columns"])))
        health = max(0.0, completeness - min(25.0, len(issues) * 5.0))
        quality_columns = st.columns(3)
        for column, label, value in zip(quality_columns, ["Completeness", "Health score", "Quality issues"], [completeness, health, len(issues)]):
            with column:
                _metric_card(label, f"{value:.1f}%" if isinstance(value, float) else value)
        st.progress(completeness / 100, text=f"Data completeness · {completeness:.1f}%")
        if issues:
            for issue_index, issue in enumerate(issues):
                issue_col, button_col = st.columns([5, 1])
                with issue_col:
                    st.warning(f"{issue['type']}: {issue['message']}")
                if _issue_has_row_details(issue, df):
                    with button_col:
                        if st.button("View details", key=f"issue_{issue_index}"):
                            st.session_state["issue_index"] = issue_index
                            _dialog_issue_details()
        else:
            st.success("No quality issues detected.")
        st.markdown('<div class="section-kicker">Fix data types</div>', unsafe_allow_html=True)
        st.caption("Review auto-detected types and apply corrections without re-uploading the dataset.")

        # Show feedback from the previous apply click after the rerun.
        last_summary = st.session_state.pop("dtype_change_summary", None)
        last_skipped = st.session_state.pop("dtype_change_skipped", None)
        if last_summary:
            st.success("Data types updated:\n\n" + "\n".join(f"- **{line}**" for line in last_summary))
        if last_skipped:
            for column, note in last_skipped.items():
                st.warning(f"{column}: {note}")

        selections: Dict[str, str] = {}
        stored_choices = st.session_state.get("dtype_choices", {})
        cols = st.columns(3)
        for i, column in enumerate(df.columns):
            suggested = suggest_dtype(column, df[column])
            choice = stored_choices.get(column)
            if choice in DTYPE_OPTIONS:
                default_index = DTYPE_OPTIONS.index(choice)
            else:
                default_index = DTYPE_OPTIONS.index(suggested) if suggested in DTYPE_OPTIONS else 0
            with cols[i % 3]:
                selections[column] = st.selectbox(
                    f"{column}  ({df[column].dtype})",
                    DTYPE_OPTIONS,
                    index=default_index,
                    key=f"dtype_{column}",
                )
        st.session_state["dtype_choices"] = dict(selections)
        apply_clicked = st.button("Apply changes")

        if apply_clicked:
            changes = {col: val for col, val in selections.items() if val != "Keep as-is"}
            if changes:
                with st.spinner(f"Applying changes to {len(changes)} column(s)..."):
                    old_dtypes = {col: str(df[col].dtype) for col in changes}
                    new_df, skip_notes = apply_dtype_changes(df, changes)
                    st.session_state["df"] = new_df
                    st.session_state["analysis"] = _analyze(new_df, cache_scope(boundary.principal))

                summary = [
                    f"{col}: {old_dtypes[col]} → {new_df[col].dtype}"
                    for col in changes
                    if col not in skip_notes
                ]
                st.session_state["dtype_change_summary"] = summary
                st.session_state["dtype_change_skipped"] = skip_notes
                st.rerun()
            else:
                st.info("No changes selected.")

        st.markdown('<div class="section-kicker">Statistical analysis</div>', unsafe_allow_html=True)
        stats_table = build_stats_table(df)
        if stats_table:
            display_df = pd.DataFrame(stats_table)[["column", "count", "mean", "median", "std", "min", "q25", "q75", "max"]].rename(columns={"q25": "25th %", "q75": "75th %", "std": "std dev"})
            number_cols = ["mean", "median", "std dev", "min", "25th %", "75th %", "max"]
            st.dataframe(display_df.style.format({col: "{:,.2f}" for col in number_cols}), width="stretch", hide_index=True)
            for row in stats_table:
                with st.expander(f"{row['column']} · distribution summary"):
                    st.write(row["summary"])
        else:
            st.info("No numeric columns to summarize.")
        with st.expander("Additional statistical details"):
            for key, value in stats.items():
                st.write(f"**{key.replace('_', ' ').title()}**")
                st.write(value)

    elif section == "AI Insights":
        st.markdown('<div class="section-kicker">Executive intelligence</div>', unsafe_allow_html=True)
        _insight_sections(st.session_state.get("insights", ""), st.session_state.get("evidence_ledger"))

        # Show claim validation results if available
        claim_validation = st.session_state.get("claim_validation", [])
        if claim_validation:
            st.markdown('<div class="section-kicker">Claim verification</div>', unsafe_allow_html=True)
            errors = [v for v in claim_validation if v.get("severity") == "error"]
            warnings = [v for v in claim_validation if v.get("severity") == "warning"]
            if errors:
                st.error(f"{len(errors)} claim(s) could not be verified against deterministic evidence:")
                for err in errors:
                    st.markdown(f"- {escape_markdown(err.get('message', 'Unknown validation error'))}")
            elif warnings:
                st.warning(f"{len(warnings)} claim(s) have minor verification issues:")
                for warn in warnings:
                    st.markdown(f"- {escape_markdown(warn.get('message', 'Unknown validation warning'))}")
            else:
                st.success("All AI-generated claims verified against deterministic evidence.")

        st.markdown('<div class="section-kicker">Conversational analysis</div>', unsafe_allow_html=True)
        _render_chat_analyst(df, file_key, boundary)

    else:
        st.markdown('<div class="section-kicker">Visualization center</div>', unsafe_allow_html=True)
        if charts:
            st.caption("Explore generated charts and download any view for your next briefing.")
            selected = st.selectbox("Choose a chart", [chart["title"] for chart in charts])
            chart = next(chart for chart in charts if chart["title"] == selected)
            fig = _render_chart(df, chart)
            st.pyplot(fig, width="stretch")
            with st.expander("Export selected chart"):
                import io
                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
                st.download_button("Download PNG", buf.getvalue(), file_name="analysis_chart.png", mime="image/png")
        else:
            st.info("No visualizations were generated for this dataset.")

        st.markdown('<div class="section-kicker">Export center</div>', unsafe_allow_html=True)
        st.caption("Take cleaned data, reports, and insights into your next workflow.")
        if st.button("Generate HTML/PDF report", use_container_width=True):
            try:
                payload = build_report_payload(
                    df=df,
                    dataset_name=uploaded_file.name,
                    profile=profile,
                    issues=issues,
                    stats=stats,
                    insights=st.session_state.get("insights", ""),
                    title="AI Data Analysis Report",
                )
                html_path, pdf_path = ReportGenerator().generate(payload)
            except RuntimeError as exc:
                st.error(str(exc))
            else:
                st.success("Report generated.")
                boundary.save_report(
                    {
                        "project_id": st.session_state.get("project_id"),
                        "title": "AI Data Analysis Report",
                        "dataset_name": uploaded_file.name,
                        "html_path": str(html_path),
                        "pdf_path": str(pdf_path),
                    }
                )
                html_path = report_artifact_path(html_path, output_dir=_REPORT_OUTPUT_DIR)
                pdf_path = report_artifact_path(pdf_path, output_dir=_REPORT_OUTPUT_DIR)
                with open(html_path, "rb") as f:
                    html_bytes = f.read()
                with open(pdf_path, "rb") as f:
                    pdf_bytes = f.read()
                report_col1, report_col2 = st.columns(2)
                with report_col1:
                    st.download_button("Download HTML report", html_bytes, file_name=Path(html_path).name, mime="text/html", use_container_width=True)
                with report_col2:
                    st.download_button("Download PDF report", pdf_bytes, file_name=Path(pdf_path).name, mime="application/pdf", use_container_width=True)
                with st.expander("Preview report", expanded=True):
                    components.html(html_bytes.decode("utf-8"), height=600, scrolling=True)
        delimiter_choice = st.selectbox("CSV delimiter", ["Comma (,) — standard", "Semicolon (;) — some non-US Excel setups", "Tab"], help="Choose the delimiter that matches your spreadsheet settings, or use Excel format instead.")
        delimiter = {"Comma (,) — standard": ",", "Semicolon (;) — some non-US Excel setups": ";", "Tab": "\t"}[delimiter_choice]
        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            csv_text = f"sep={delimiter}\n" + df.to_csv(index=False, sep=delimiter)
            st.download_button("Download cleaned CSV", csv_text.encode("utf-8"), file_name="cleaned_dataset.csv", mime="text/csv", use_container_width=True)
        with dl_col2:
            import io
            xlsx_buf = io.BytesIO()
            df.to_excel(xlsx_buf, index=False, engine="openpyxl")
            st.download_button("Download Excel", xlsx_buf.getvalue(), file_name="cleaned_dataset.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)


if __name__ == "__main__":
    main()
