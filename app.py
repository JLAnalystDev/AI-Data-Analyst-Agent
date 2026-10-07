from __future__ import annotations

import atexit
import hashlib
import html
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
import streamlit.components.v1 as components

sns.set_theme(style="darkgrid")

from agent.llm_client import OpenAIAnalysisClient
from agent.chat_analyst import ChatAnalyst
from analyzer.cleaner import DTYPE_OPTIONS, apply_dtype_changes, suggest_dtype
from analyzer.statistics import build_stats_table
from auth import Principal, principal_from_dict, principal_to_dict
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
from services.job_manager import JobManager
from services.persistence_service import PersistenceService
from ui.sanitize import escape_markdown


configure_logging()
TRACE = TraceRecorder(default_trace_logger())
PERSISTENCE = PersistenceService()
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

st.set_page_config(page_title="AI Data Analyst Agent", layout="wide")
st.markdown(
    """
    <style>
    :root { color-scheme: dark; }
    .stApp { background: #0b1220; color: #f9fafb; }
    .main .block-container { max-width: 1500px; padding: 2rem 3rem 4rem; }
    [data-testid="stHeader"] { background: rgba(11, 18, 32, .75); }
    section[data-testid="stSidebar"] { background: #0d1627; border-right: 1px solid #1f2937; }
    section[data-testid="stSidebar"] > div { padding: 1.5rem 1rem; }
    section[data-testid="stSidebar"] .stButton button { background: transparent; border: 1px solid transparent; text-align: left; color: #94a3b8; border-radius: 10px; }
    section[data-testid="stSidebar"] .stButton button:hover { background: #1f2937; border-color: #334155; color: #f9fafb; }
    section[data-testid="stSidebar"] div[data-testid="stTextInput"] input { background: #111827; border: 1px solid #263449; border-radius: 10px; color: #f9fafb; }
    div[data-testid="stFileUploader"] > section { background: linear-gradient(135deg, rgba(99,102,241,.14), rgba(17,24,39,.9)); border: 1px dashed #6366f1; border-radius: 16px; padding: 1.5rem; }
    div[data-testid="stFileUploader"] section:hover { border-color: #a5b4fc; box-shadow: 0 0 30px rgba(99,102,241,.14); }
    .sidebar-section-label { color: #64748b; font-size: .7rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; margin: 1.2rem 0 .35rem .4rem; }
    .sidebar-brand { padding: .25rem .4rem 1.4rem; border-bottom: 1px solid #1f2937; margin-bottom: .8rem; }
    .sidebar-brand strong { display: block; color: #f9fafb; font-size: 1rem; letter-spacing: .04em; }
    .sidebar-brand span { color: #818cf8; font-size: .72rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; }
    .sidebar-profile { display: flex; align-items: center; gap: .6rem; padding: .8rem .4rem 0; border-top: 1px solid #1f2937; margin-top: 1rem; }
    .sidebar-profile-avatar { width: 30px; height: 30px; border-radius: 9px; background: linear-gradient(135deg,#6366f1,#22c55e); color: white; font-weight: 700; display: flex; align-items: center; justify-content: center; font-size: .72rem; }
    .sidebar-profile-name { color: #f9fafb; font-size: .82rem; font-weight: 600; }
    .sidebar-profile-plan { color: #64748b; font-size: .7rem; }
    .hero { background: radial-gradient(circle at 85% 0%, rgba(99,102,241,.28), transparent 34%), linear-gradient(135deg,#111827,#0f172a); border: 1px solid #273653; border-radius: 20px; padding: 2rem; margin-bottom: 1.25rem; box-shadow: 0 18px 50px rgba(0,0,0,.24); }
    .eyebrow { color: #a5b4fc; font-size: .72rem; font-weight: 800; letter-spacing: .14em; text-transform: uppercase; }
    .hero h1 { color: #f9fafb; font-size: clamp(1.7rem, 3vw, 2.7rem); margin: .45rem 0 .35rem; }
    .hero p { color: #94a3b8; margin: 0; }
    .status-row { display: flex; flex-wrap: wrap; gap: .55rem; margin-top: 1.25rem; }
    .status { border: 1px solid #334155; border-radius: 999px; color: #cbd5e1; padding: .35rem .7rem; font-size: .75rem; background: rgba(15,23,42,.62); }
    .status.success { border-color: rgba(34,197,94,.45); color: #86efac; }
    .metric-card { background: #111827; border: 1px solid #263449; border-radius: 14px; padding: 1rem 1.1rem; min-height: 108px; transition: transform .18s ease, border-color .18s ease, box-shadow .18s ease; }
    .metric-card:hover { transform: translateY(-3px); border-color: #6366f1; box-shadow: 0 12px 28px rgba(0,0,0,.2); }
    .metric-label { color: #94a3b8; font-size: .72rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; }
    .metric-value { color: #f9fafb; font-size: 1.65rem; font-weight: 750; margin-top: .55rem; }
    .section-kicker { color: #818cf8; font-size: .72rem; font-weight: 800; letter-spacing: .14em; text-transform: uppercase; margin-top: 1.6rem; }
    .profile-grid { display: grid; grid-template-columns: repeat(auto-fit,minmax(150px,1fr)); gap: .7rem; }
    .profile-item { background: #111827; border: 1px solid #263449; border-radius: 12px; padding: .85rem; }
    .profile-item span { color: #64748b; display: block; font-size: .72rem; }
    .profile-item strong { color: #f9fafb; display: block; font-size: 1.1rem; margin-top: .25rem; }
    div[data-testid="stTabs"] button { color: #94a3b8; font-weight: 650; }
    div[data-testid="stTabs"] button[aria-selected="true"] { color: #a5b4fc; }
    div[data-testid="stDataFrame"] { border: 1px solid #263449; border-radius: 12px; overflow: hidden; }
    .insight-card { background: #111827; border: 1px solid #263449; border-left: 3px solid #6366f1; border-radius: 10px; padding: 1rem 1.1rem; margin: .6rem 0; color: #cbd5e1; }
    @media (max-width: 800px) { .main .block-container { padding: 1.2rem 1rem 3rem; } .hero { padding: 1.3rem; } }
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


def _metric_card(label: str, value: Any, icon: str) -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{icon} &nbsp;{html.escape(label)}</div>'
        f'<div class="metric-value">{html.escape(_fmt(value))}</div></div>',
        unsafe_allow_html=True,
    )


def _profile_cards(profile: Dict[str, Any]) -> None:
    values = [
        ("Rows", profile.get("rows", 0), "Total records"),
        ("Columns", profile.get("columns", 0), "Fields detected"),
        ("Numeric", len(profile.get("numeric_columns", [])), "Measures"),
        ("Categorical", len(profile.get("categorical_columns", [])), "Dimensions"),
        ("Date columns", len(profile.get("datetime_columns", [])), "Time fields"),
        ("Duplicates", profile.get("duplicate_rows", 0), "Exact duplicate rows"),
    ]
    st.markdown('<div class="profile-grid">' + "".join(
        f'<div class="profile-item"><span>{html.escape(label)}</span><strong>{html.escape(_fmt(value))}</strong>'
        f'<span>{html.escape(note)}</span></div>' for label, value, note in values
    ) + "</div>", unsafe_allow_html=True)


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
    icons = ["🧠", "📌", "💡", "⚠️", "🎯"]
    for index, section in enumerate(sections):
        lines = section.splitlines()
        heading = lines[0].lstrip("# ") if lines else "Insight"
        body_lines = [line for line in lines[1:] if line.strip()]
        body = "<br>".join(html.escape(line) for line in body_lines) if body_lines else ""
        st.markdown(
            f'<div class="insight-card"><strong>{icons[index % len(icons)]} {html.escape(heading)}</strong>'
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


@st.cache_data(show_spinner=False)
def _analyze(df: pd.DataFrame) -> Dict[str, Any]:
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


def _render_login() -> bool:
    """Render the login gate; returns True when a principal is active."""
    if not auth_enabled():
        return True
    if _session_principal() is not None:
        return True

    st.markdown(
        '<div class="hero"><div class="eyebrow">Enterprise Access</div>'
        '<h1>Sign in to your workspace.</h1>'
        '<p>Datasets, analyses, and reports are isolated per user and organization.</p></div>',
        unsafe_allow_html=True,
    )
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in", use_container_width=True)
    if submitted:
        principal = ACCESS.authenticate(username or "", password or "")
        if principal is None:
            st.error("Invalid username or password.")
        else:
            _set_principal(principal)
            st.rerun()
    return False


def _render_admin_panel(boundary: SecurityBoundary) -> None:
    """Admin-only workspace: users in this tenant, with provisioning actions."""
    with st.sidebar.expander("🔐 User management"):
        users = ACCESS.list_users(boundary.principal)
        for user in users:
            st.markdown(f"**{escape_markdown(user['username'])}** · {escape_markdown(user['role'])} · {'✓' if user['enabled'] else '✗ disabled'}")
        st.divider()
        with st.form("provision_user", clear_on_submit=True):
            new_username = st.text_input("Username", key="pu_user")
            new_password = st.text_input("Password", type="password", key="pu_pass")
            new_role = st.selectbox("Role", ["analyst", "viewer"], key="pu_role")
            new_tenant = st.text_input("Tenant (blank = your organization)", key="pu_tenant")
            if st.form_submit_button("Create user"):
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


def _render_chart(df: pd.DataFrame, chart: Dict[str, Any]):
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


def _render_saved_project(project: Dict[str, Any]) -> None:
    st.markdown(
        f'<div class="hero"><div class="eyebrow">Saved analysis</div><h1>{html.escape(project.get("name", "Saved analysis"))}</h1>'
        f'<p>{html.escape(project.get("filename", "dataset"))} · Saved {html.escape(project.get("created_at", "")[:19].replace("T", " "))}</p>'
        '<div class="status-row"><span class="status success">● Ready to review</span><span class="status">Local session</span></div></div>',
        unsafe_allow_html=True,
    )
    profile = project.get("profile", {})
    saved_metrics = st.columns(4)
    for column, label, value, icon in zip(saved_metrics, ["Rows", "Columns", "Missing values", "Issues"], [profile.get("rows", 0), profile.get("columns", 0), sum(profile.get("missing_values", {}).values()), len(project.get("issues", []))], ["↕", "▦", "∅", "!"]):
        with column:
            _metric_card(label, value, icon)
    st.markdown('<div class="section-kicker">Dataset profile</div>', unsafe_allow_html=True)
    _profile_cards(profile)
    st.markdown('<div class="section-kicker">Data quality</div>', unsafe_allow_html=True)
    if project.get("issues"):
        for issue in project["issues"]:
            st.warning(f"{issue.get('type', 'issue')}: {issue.get('message', '')}")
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
    """Render one history row with an open button and action popover."""
    row_col, menu_col = st.sidebar.columns([5, 1])
    with row_col:
        label = f"{'📌 ' if item.get('pinned') else '📊 '}{item['name']}\n{item['rows']:,} rows"
        if st.button(label, key=f"open_{item['id']}", use_container_width=True):
            st.session_state["active_project_id"] = item["id"]
            st.rerun()
    with menu_col:
        with st.popover("⋮", use_container_width=True):
            rename_key = f"rename_input_{item['id']}"
            new_name = st.text_input("Rename", value=item["name"], key=rename_key, label_visibility="collapsed", placeholder="New name")
            if st.button("Save name", key=f"save_name_{item['id']}", use_container_width=True):
                boundary.rename_project(item["id"], new_name.strip() or item["name"])
                st.rerun()
            st.divider()
            pin_label = "Unpin" if item.get('pinned') else "📌 Pin chat"
            if st.button(pin_label, key=f"pin_{item['id']}", use_container_width=True):
                boundary.set_pinned(item["id"], not item.get('pinned'))
                st.rerun()
            if st.button("🗄️ Archive", key=f"archive_{item['id']}", use_container_width=True):
                boundary.set_archived(item["id"], True)
                if st.session_state.get("active_project_id") == item["id"]:
                    st.session_state.pop("active_project_id", None)
                st.rerun()
            if st.button("🗑️ Delete", key=f"delete_{item['id']}", use_container_width=True, type="primary"):
                st.session_state[f"confirm_delete_{item['id']}"] = True
            if st.session_state.get(f"confirm_delete_{item['id']}"):
                st.warning("Delete this analysis? This can't be undone.")
                if st.button("Confirm delete", key=f"confirm_delete_btn_{item['id']}", use_container_width=True):
                    boundary.delete_project(item["id"])
                    st.session_state.pop(f"confirm_delete_{item['id']}")
                    st.rerun()


def _render_sidebar(boundary: SecurityBoundary) -> None:
    st.sidebar.markdown('<div class="sidebar-brand"><strong>AI DATA ANALYST</strong><span>Enterprise Edition</span></div>', unsafe_allow_html=True)
    if st.sidebar.button("+ New Analysis", use_container_width=True):
        st.session_state.pop("active_project_id", None)
        st.session_state.pop("analysis_key", None)
        st.rerun()

    search = st.sidebar.text_input("Search", placeholder="🔍 Search analyses", label_visibility="collapsed")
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
    st.sidebar.markdown('<div class="sidebar-section-label">Recents</div>', unsafe_allow_html=True)
    if not recent_items:
        st.sidebar.caption("No analyses yet.")
    for item in recent_items[:30]:
        _sidebar_item(item, boundary)

    st.sidebar.markdown('<div class="sidebar-section-label">Workspace</div>', unsafe_allow_html=True)
    st.sidebar.caption("📊 Dashboard  ·  📈 Analytics  ·  🧠 AI Insights")
    st.sidebar.caption("📉 Visualizations  ·  ⚙ Settings")
    if boundary.principal.is_admin:
        _render_admin_panel(boundary)
    if not auth_enabled():
        st.sidebar.caption("Single-user mode (AUTH_ENABLED=false)")
    st.sidebar.markdown('<div class="sidebar-section-label">Settings</div>', unsafe_allow_html=True)
    if st.sidebar.button("Clear history", use_container_width=True):
        st.session_state["confirm_clear"] = True
    if st.session_state.get("confirm_clear"):
        st.sidebar.warning("Delete all saved analysis history in your workspace?")
        if st.sidebar.button("Confirm clear", key="confirm_clear_button"):
            boundary.clear_projects()
            st.session_state.pop("confirm_clear")
            st.session_state.pop("active_project_id", None)
            st.rerun()

    display_name = boundary.principal.display_name or boundary.principal.username
    initials = "".join(word[0] for word in display_name.split() if word)[:2].upper() or "U"
    st.sidebar.markdown(
        f'<div class="sidebar-profile"><div class="sidebar-profile-avatar">{initials}</div>'
        f'<div><div class="sidebar-profile-name">{html.escape(display_name)}</div>'
        f'<div class="sidebar-profile-plan">{boundary.principal.role} · tenant {html.escape(boundary.tenant_id)}</div></div></div>',
        unsafe_allow_html=True,
    )
    if auth_enabled() and st.sidebar.button("Sign out", use_container_width=True):
        for key in ("principal", "active_project_id", "analysis_key", "analysis_job_id", "df", "analysis", "insights", "project_id"):
            st.session_state.pop(key, None)
        st.rerun()


def _render_saved_controls(project_id: str, project: Dict[str, Any], boundary: SecurityBoundary) -> None:
    if st.button("Rename project"):
        st.session_state["rename_project"] = True
    if st.session_state.get("rename_project"):
        new_name = st.text_input("Project name", value=project.get("name", ""))
        if st.button("Save name"):
            boundary.rename_project(project_id, new_name.strip() or project["name"])
            st.session_state.pop("rename_project")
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
            boundary.delete_project(st.session_state.get("project_id"))
            st.session_state.pop("active_project_id", None)
            st.session_state.pop("confirm_delete")
            st.rerun()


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
    active_id = st.session_state.get("active_project_id")
    if active_id:
        project = boundary.get_project(active_id)
        if project:
            _render_saved_project(project)
            _render_saved_controls(active_id, project, boundary)
            return

    st.markdown(
        '<div class="hero"><div class="eyebrow">AI Powered Analytics</div>'
        '<h1>Turn raw data into decisions.</h1>'
        '<p>Upload a dataset and get a complete, local-first analysis workspace for your team.</p>'
        '<div class="status-row"><span class="status">CSV · XLSX · XLS</span>'
        '<span class="status">Local processing</span><span class="status success">Secure workspace</span></div></div>',
        unsafe_allow_html=True,
    )
    uploaded_file = st.file_uploader("Upload a CSV or Excel dataset", type=["csv", "xlsx", "xls"])
    if uploaded_file is None:
        st.markdown('<div class="section-kicker">Workspace ready</div>', unsafe_allow_html=True)
        st.info("Drop a dataset above to begin your analysis.")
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
            })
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
    st.markdown(
        f'<div class="hero"><div class="eyebrow">Dataset analyzed</div><h1>{html.escape(uploaded_file.name)}</h1>'
        f'<p>{profile["rows"]:,} records across {profile["columns"]:,} fields · {uploaded_file.size / 1024 / 1024:.1f} MB</p>'
        '<div class="status-row"><span class="status success">● Analysis complete</span>'
        '<span class="status">AI insights ready</span></div></div>', unsafe_allow_html=True,
    )
    kpi_columns = st.columns(6)
    for column, label, value, icon in zip(
        kpi_columns,
        ["Total rows", "Total columns", "Missing values", "Duplicate rows", "Numeric columns", "Categorical columns"],
        [profile["rows"], profile["columns"], missing_total, profile.get("duplicate_rows", 0), len(profile.get("numeric_columns", [])), len(profile.get("categorical_columns", []))],
        ["↕", "▦", "∅", "⧉", "#", "Aa"],
    ):
        with column:
            _metric_card(label, value, icon)

    overview_tab, quality_tab, stats_tab, insights_tab, charts_tab, chat_tab, export_tab = st.tabs(
        ["📊 Overview", "🔍 Quality", "📈 Analysis", "🧠 AI Insights", "📉 Visualizations", "💬 AI Chat Analyst", "📥 Export"]
    )

    with overview_tab:
        st.markdown('<div class="section-kicker">Dataset profile</div>', unsafe_allow_html=True)
        _profile_cards(profile)
        st.markdown('<div class="section-kicker">Data preview</div>', unsafe_allow_html=True)
        preview_search = st.text_input("Search rows", placeholder="Search values in the preview", key="preview_search")
        preview_columns = st.multiselect("Visible columns", list(df.columns), default=list(df.columns), key="preview_columns")
        preview = df[preview_columns] if preview_columns else df.iloc[:, 0:0]
        if preview_search.strip() and not preview.empty:
            mask = preview.astype(str).apply(lambda col: col.str.contains(preview_search.strip(), case=False, na=False)).any(axis=1)
            preview = preview[mask]
        page_size = st.selectbox("Rows per page", [25, 50, 100], index=1, key="preview_page_size")
        page_count = max(1, math.ceil(len(preview) / page_size))
        page = st.number_input("Page", min_value=1, max_value=page_count, value=1, step=1, key="preview_page")
        start = (page - 1) * page_size
        st.caption(f"Showing {min(len(preview), start + 1):,}-{min(len(preview), start + page_size):,} of {len(preview):,} matching rows")
        st.dataframe(preview.iloc[start:start + page_size], width="stretch", hide_index=True)

    with quality_tab:
        st.markdown('<div class="section-kicker">Data health</div>', unsafe_allow_html=True)
        completeness = max(0.0, 100.0 * (1 - missing_total / max(1, profile["rows"] * profile["columns"])))
        health = max(0.0, completeness - min(25.0, len(issues) * 5.0))
        quality_columns = st.columns(3)
        for column, label, value, icon in zip(quality_columns, ["Completeness", "Health score", "Quality issues"], [completeness, health, len(issues)], ["◔", "♥", "!"]):
            with column:
                _metric_card(label, f"{value:.1f}%" if isinstance(value, float) else value, icon)
        st.progress(completeness / 100, text=f"Data completeness · {completeness:.1f}%")
        if issues:
            for issue in issues:
                st.warning(f"{issue['type']}: {issue['message']}")
        else:
            st.success("No quality issues detected.")
        st.markdown('<div class="section-kicker">Fix data types</div>', unsafe_allow_html=True)
        st.caption("Review auto-detected types and apply corrections without re-uploading the dataset.")

    # Show feedback from the previous apply click after the rerun.
    last_summary = st.session_state.pop("dtype_change_summary", None)
    last_skipped = st.session_state.pop("dtype_change_skipped", None)
    if last_summary:
        st.success("✅ Data types updated:\n\n" + "\n".join(f"- **{line}**" for line in last_summary))
    if last_skipped:
        for column, note in last_skipped.items():
            st.warning(f"{column}: {note}")

    with st.form("dtype_form"):
        selections: Dict[str, str] = {}
        cols = st.columns(3)
        for i, column in enumerate(df.columns):
            suggested = suggest_dtype(column, df[column])
            default_index = DTYPE_OPTIONS.index(suggested) if suggested in DTYPE_OPTIONS else 0
            with cols[i % 3]:
                selections[column] = st.selectbox(
                    f"{column}  ({df[column].dtype})",
                    DTYPE_OPTIONS,
                    index=default_index,
                    key=f"dtype_{column}",
                )
        apply_clicked = st.form_submit_button("Apply changes")

    if apply_clicked:
        changes = {col: val for col, val in selections.items() if val != "Keep as-is"}
        if changes:
            with st.spinner(f"Applying changes to {len(changes)} column(s)..."):
                old_dtypes = {col: str(df[col].dtype) for col in changes}
                new_df, skip_notes = apply_dtype_changes(df, changes)
                st.session_state["df"] = new_df
                st.session_state["analysis"] = _analyze(new_df)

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

    with stats_tab:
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

    with insights_tab:
        st.markdown('<div class="section-kicker">Executive intelligence</div>', unsafe_allow_html=True)
        _insight_sections(st.session_state.get("insights", ""), st.session_state.get("evidence_ledger"))
        
        # Show claim validation results if available
        claim_validation = st.session_state.get("claim_validation", [])
        if claim_validation:
            st.markdown('<div class="section-kicker">Claim verification</div>', unsafe_allow_html=True)
            errors = [v for v in claim_validation if v.get("severity") == "error"]
            warnings = [v for v in claim_validation if v.get("severity") == "warning"]
            if errors:
                st.error(f"⚠️ {len(errors)} claim(s) could not be verified against deterministic evidence:")
                for err in errors:
                    st.markdown(f"- {escape_markdown(err.get('message', 'Unknown validation error'))}")
            elif warnings:
                st.warning(f"⚠️ {len(warnings)} claim(s) have minor verification issues:")
                for warn in warnings:
                    st.markdown(f"- {escape_markdown(warn.get('message', 'Unknown validation warning'))}")
            else:
                st.success("✓ All AI-generated claims verified against deterministic evidence.")

    with charts_tab:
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

    with chat_tab:
        st.markdown('<div class="section-kicker">Conversational analysis</div>', unsafe_allow_html=True)
        _render_chat_analyst(df, file_key, boundary)

    with export_tab:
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
