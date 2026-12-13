import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable

from agent.agent_loop import AgentLoop
from agent.chat_analyst import ChatAnalyst
from agent.evidence import dataset_id
from agent.planner import AnalysisPlan, PlanStep
from history import HistoryManager
from persistence.database import Database
from persistence.models import (
    AnalysisProject,
    Base,
    DatasetRecord,
    InsightRecord,
)
from persistence.repositories import DatasetRepository, ProjectRepository, RunRepository
from persistence.retention import enforce_retention, resolve_retention_days
from persistence.storage import LocalDatasetStore
from services.persistence_service import PersistenceService


def _trend_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Region": ["West", "East", "West", "East", "West", "East"],
            "Category": ["A", "B", "A", "B", "A", "B"],
            "Sales": [100.0, 80.0, 90.0, 70.0, 60.0, 50.0],
            "Profit": [10.0, 5.0, 8.0, 4.0, 3.0, 1.0],
            "Order Date": pd.to_datetime(
                ["2024-01-05", "2024-01-20", "2024-02-05", "2024-02-20", "2024-03-05", "2024-03-20"]
            ),
        }
    )


class _StubPlanner:
    def __init__(self, steps):
        self._steps = steps

    def plan(self, df, goal):
        return AnalysisPlan(goal=goal, kind="diagnostic", steps=self._steps, metric="Sales", metric_concept="sales")


@pytest.fixture
def memory_db(tmp_path):
    return Database(f"sqlite:///{tmp_path / 'test.db'}")


@pytest.fixture
def service(tmp_path):
    db = Database(f"sqlite:///{tmp_path / 'test.db'}")
    store_root = tmp_path / "objects"
    store = LocalDatasetStore(store_root)
    svc = PersistenceService(database=db, store=store, retention_days=30)
    return svc, db, store_root


# --- Schema initialization ---------------------------------------------------


def test_schema_initializes_all_tables(memory_db):
    memory_db.create_all()
    from sqlalchemy import inspect

    inspector = inspect(memory_db.engine)
    tables = set(inspector.get_table_names())
    assert {
        "analyses",
        "datasets",
        "analysis_runs",
        "plan_steps",
        "tool_calls",
        "evidence_records",
        "insights",
        "reports",
    } <= tables


def test_models_compile_on_postgresql_dialect():
    for table in Base.metadata.sorted_tables:
        ddl = str(CreateTable(table).compile(dialect=postgresql.dialect())).strip()
        assert ddl.startswith("CREATE TABLE")
        assert "sqlite" not in ddl.lower()


# --- HistoryManager re-backing -----------------------------------------------


def test_history_manager_round_trip_preserves_public_api(memory_db):
    history = HistoryManager(database=memory_db)
    project = {
        "id": "p1",
        "name": "Sales",
        "filename": "sales.csv",
        "rows": 120,
        "columns": 5,
        "status": "complete",
        "profile": {"rows": 120},
        "issues": [],
        "stats": {},
        "charts": [],
        "insights": "AI summary",
    }
    project_id = history.create_analysis(project)
    assert project_id == "p1"

    saved = history.get_analysis("p1")
    assert saved["name"] == "Sales"
    assert saved["profile"] == {"rows": 120}
    assert saved["insights"] == "AI summary"

    analyses = history.get_analyses()
    assert len(analyses) == 1
    assert analyses[0]["id"] == "p1"
    assert analyses[0]["rows"] == 120
    assert analyses[0]["columns_count"] == 5

    history.set_pinned("p1", True)
    history.set_archived("p1", True)
    history.rename_analysis("p1", "Quarterly Sales")
    assert history.get_analyses() == []
    assert history.get_analyses(include_archived=True)[0]["name"] == "Quarterly Sales"
    assert history.get_analyses(include_archived=True)[0]["pinned"] is True

    history.update_analysis("p1", insights="Updated AI summary")
    assert history.get_analysis("p1")["insights"] == "Updated AI summary"
    assert history.get_analyses(include_archived=True)[0]["pinned"] is True

    history.delete_analysis("p1")
    assert history.get_analysis("p1") is None


def test_history_manager_rename_does_not_unpin(memory_db):
    history = HistoryManager(database=memory_db)
    history.create_analysis({"id": "k", "name": "Original", "filename": "a.csv", "rows": 1, "columns": 1})
    history.set_pinned("k", True)
    history.create_analysis({"id": "k", "name": "Renamed", "filename": "a.csv", "rows": 1, "columns": 1})
    assert history.get_analyses()[0]["pinned"] is True
    assert history.get_analyses()[0]["name"] == "Renamed"


def test_legacy_analyses_columns_remain_readable(memory_db):
    """A table created by the pre-Phase-17 sqlite HistoryManager opens unchanged."""
    from sqlalchemy import text

    with memory_db.engine.begin() as connection:
        connection.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS analyses (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    rows INTEGER NOT NULL,
                    columns_count INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    archived INTEGER NOT NULL DEFAULT 0
                )
                """
            )
        )
        connection.execute(
            text(
                "INSERT INTO analyses (id, name, filename, created_at, rows, columns_count, status, payload, pinned, archived) "
                "VALUES ('legacy', 'Legacy', 'old.csv', '2024-01-01T00:00:00+00:00', 10, 3, 'complete', :payload, 0, 0)"
            ),
            {"payload": json.dumps({"rows": 10, "columns": 3, "stats": {}})},
        )

    # A process opening this pre-Phase-19 database runs create_all once; the
    # ownership-column migration must extend the legacy table in place.
    memory_db.create_all()

    repo = ProjectRepository(memory_db)
    stored = repo.get("legacy")
    assert stored is not None
    assert stored["rows"] == 10
    listed = repo.list(include_archived=True)
    assert listed[0]["id"] == "legacy"
    assert listed[0]["columns_count"] == 3


# --- Dataset object storage + metadata ---------------------------------------


def test_dataset_metadata_never_contains_raw_cells(service, tmp_path):
    svc, db, store_root = service
    df = _trend_df()
    ds_id = dataset_id(df)
    payload = df.to_csv(index=False).encode("utf-8")
    svc.save_dataset(
        ds_id,
        filename="sales.csv",
        payload=payload,
        rows=len(df),
        columns=len(df.columns),
        file_type="csv",
    )
    record = DatasetRepository(db).get(ds_id)
    assert record["dataset_id"] == ds_id
    assert record["rows"] == 6
    assert record["columns"] == 5
    assert record["checksum"]
    assert record["retention_expires_at"] is not None

    stored_path = store_root / ds_id / "dataset.csv"
    assert stored_path.exists()
    stored_bytes = stored_path.read_bytes()
    assert stored_bytes == payload  # object store holds the raw upload unchanged.

    serialized = json.dumps(record, default=str)
    for cell in ("West", "East"):
        assert cell not in serialized  # relational metadata contains no cell values.
    assert "Order Date" not in serialized


def test_dataset_object_survives_reread(service):
    svc, db, _ = service
    ds_id = "abc"
    svc.save_dataset(ds_id, "a.csv", b"a,b\n1,2\n", rows=1, columns=2)
    store = svc.store
    assert store.exists(ds_id)
    assert store.load(ds_id) == b"a,b\n1,2\n"


# --- Analysis run round-trip -------------------------------------------------


def test_plan_run_round_trip(service):
    svc, db, _ = service
    planner = _StubPlanner(
        [
            PlanStep(tool="time_series_analysis", arguments={"date_col": "Order Date", "value_col": "Sales"}, rationale="trend", step_id="trend"),
            PlanStep(tool="aggregate_by_category", arguments={"category_col": "Region", "value_col": "Sales"}, rationale="compare regions", step_id="group"),
        ]
    )
    run = AgentLoop(planner=planner).run(_trend_df(), "Why did sales change?")
    assert run["status"] == "success"

    run_id = svc.save_run(run)
    stored = RunRepository(db).get(run_id)
    assert stored is not None
    assert stored["run_id"] == run["run_id"]
    assert stored["dataset_id"] == run["dataset_id"]
    assert stored["status"] == "success"
    assert stored["kind"] == "diagnostic"
    assert stored["elapsed"] >= 0
    assert len(stored["plan"]["steps"]) == 2
    assert stored["plan"]["steps"][0]["tool"] == "time_series_analysis"
    assert len(stored["tool_calls"]) == 2
    assert stored["tool_calls"][0]["tool"] == "time_series_analysis"
    assert stored["tool_calls"][0]["status"] == "success"
    assert len(stored["evidence"]) >= 2


def test_single_run_round_trip(service):
    svc, db, _ = service
    run = AgentLoop().run(_trend_df(), "What is the mean of Sales?")
    assert run["status"] == "success"
    run_id = svc.save_run(run)
    stored = RunRepository(db).get(run_id)
    assert stored["kind"] == "single"
    assert len(stored["plan"]["steps"]) == 1
    assert len(stored["tool_calls"]) == 1


# --- ChatAnalyst run_saver hook -----------------------------------------------


def test_chat_analyst_invokes_run_saver_on_agent_loop():
    saved = []
    analyst = ChatAnalyst(run_saver=lambda run, insights=None: saved.append({"run": run, "insights": insights}))
    planner = _StubPlanner(
        [
            PlanStep(tool="time_series_analysis", arguments={"date_col": "Order Date", "value_col": "Sales"}, rationale="trend", step_id="trend"),
            PlanStep(tool="aggregate_by_category", arguments={"category_col": "Region", "value_col": "Sales"}, rationale="compare regions", step_id="group"),
        ]
    )
    analyst.ask_goal(_trend_df(), "Why did sales change?")
    assert len(saved) == 1
    assert saved[0]["run"]["status"] == "success"
    assert saved[0]["run"]["run_id"]


def test_chat_analyst_invokes_run_saver_on_single_ask():
    saved = []
    analyst = ChatAnalyst(run_saver=lambda run, insights=None: saved.append({"run": run, "insights": insights}))
    analyst.ask(_trend_df(), "What is the mean of Sales")
    assert len(saved) == 1
    assert saved[0]["run"]["kind"] == "single"
    assert saved[0]["run"]["run_id"]


# --- Insights -----------------------------------------------------------------


def test_insights_persisted_with_run(service):
    svc, db, _ = service
    insights = [
        {"title": "Top region", "finding": "West leads Sales.", "evidence": {"total": 250.0}, "factors": {"confidence": 0.9}},
        {"title": "Trend", "finding": "Sales declined.", "evidence": {"change": -50.0}, "recommendation": "Review pricing."},
    ]
    run = {
        "run_id": "insight-run",
        "dataset_id": "ds-1",
        "goal": "Find insights",
        "status": "success",
        "kind": "insight",
        "plan": None,
        "steps": [],
        "evidence_ledger": [],
    }
    svc.save_run(run, insights=insights)

    stored = RunRepository(db).get("insight-run")
    assert stored["kind"] == "insight"
    assert len(stored["insights"]) == 2
    assert stored["insights"][0]["title"] == "Top region"
    assert stored["insights"][0]["confidence"] == pytest.approx(0.9)
    from sqlalchemy import inspect

    assert "insight-run" in {
        row.run_id for row in db.session().query(InsightRecord).all()
    }


# --- Reports -----------------------------------------------------------------


def test_report_record_persists(service):
    svc, db, _ = service
    report_id = svc.save_report(
        {
            "project_id": "p1",
            "title": "Q4 Report",
            "dataset_name": "sales.csv",
            "html_path": r"reports/output/sales_report.html",
            "pdf_path": r"reports/output/sales_report.pdf",
        }
    )
    from persistence.repositories import ReportRepository

    stored = ReportRepository(db).get(report_id)
    assert stored["title"] == "Q4 Report"
    assert stored["dataset_name"] == "sales.csv"
    assert stored["project_id"] == "p1"
    assert "reports/output" in stored["html_path"]
    reports = ReportRepository(db).list()
    assert len(reports) == 1


# --- Retention -----------------------------------------------------------------


def test_retention_purges_expired_datasets(service, tmp_path):
    svc, db, store_root = service
    store = svc.store
    ds_id = "expired-ds"
    svc.save_dataset(ds_id, "old.csv", b"a,b\n1,2\n", retention_days=0)
    # Force the row to an already-lapsed retention deadline.
    from persistence.models import DatasetRecord

    with db.session_scope() as session:
        row = session.get(DatasetRecord, ("default", ds_id))
        row.retention_expires_at = (datetime.now(timezone.utc) - timedelta(days=31)).isoformat()
    assert store.exists(ds_id)

    purged = enforce_retention(database=db, store=store, retention_days=0)
    # retention_days=0 disables the purge, so nothing is removed.
    assert purged == []
    assert store.exists(ds_id)

    purged = enforce_retention(database=db, store=store, retention_days=30)
    assert purged == ["expired-ds"]
    assert not store.exists(ds_id)
    assert DatasetRepository(db).get(ds_id) is None


def test_resolve_retention_days_defaults(monkeypatch):
    monkeypatch.delenv("DATASET_RETENTION_DAYS", raising=False)
    assert resolve_retention_days() == 30
    assert resolve_retention_days(0) == 0
    assert resolve_retention_days(None) == 30
    monkeypatch.setenv("DATASET_RETENTION_DAYS", "7")
    assert resolve_retention_days(None) == 7


# --- Persistence service wiring ------------------------------------------------


def test_persistence_service_shares_database_with_history(tmp_path):
    db = Database(f"sqlite:///{tmp_path / 'shared.db'}")
    svc = PersistenceService(database=db, store=LocalDatasetStore(tmp_path / "objs"))
    history = HistoryManager(database=svc.database)
    project_id = history.create_analysis({"name": "Shared", "filename": "x.csv", "rows": 1, "columns": 1})
    project = history.get_analysis(project_id)
    assert project["name"] == "Shared"


def test_history_default_database_is_sqlite_and_creates_tables(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "sqlite:///" + (tmp_path / "env.db").as_posix())
    from persistence.database import get_database

    db = get_database()
    history = HistoryManager(database=db)
    history.create_analysis({"name": "Env", "filename": "e.csv", "rows": 2, "columns": 2})
    assert len(history.get_analyses()) == 1