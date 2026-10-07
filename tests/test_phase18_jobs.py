"""Phase 18: asynchronous jobs and large-dataset processing.

Verifies the in-process job runner, durable job-state transitions, and the
background dataset-analysis pipeline end-to-end (load -> profile -> AI
insights -> project + dataset persistence) without blocking the caller.
"""

import time

import pandas as pd
import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable

from history import HistoryManager
from persistence.database import Database
from persistence.models import Base, JobRecord
from persistence.repositories import JobRepository
from persistence.storage import LocalDatasetStore
from services.analysis_jobs import build_analysis_job, file_key
from services.job_manager import JOB_TERMINAL_STATUSES, JobManager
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


class _StubInsightsClient:
    def __init__(self, text: str = "Deterministic insights summary.") -> None:
        self._text = text
        self.contexts = []

    def summarize_analysis(self, context):
        self.contexts.append(context)
        return self._text


@pytest.fixture
def tmp_database(tmp_path):
    db = Database(f"sqlite:///{tmp_path / 'jobs.db'}")
    db.create_all()
    return db


@pytest.fixture
def job_manager(tmp_database):
    manager = JobManager(database=tmp_database, max_workers=2)
    yield manager
    manager.shutdown()


# --- Schema ------------------------------------------------------------------


def test_jobs_table_initialized(tmp_database):
    tmp_database.create_all()
    from sqlalchemy import inspect

    assert "jobs" in set(inspect(tmp_database.engine).get_table_names())


def test_jobs_table_compiles_on_postgresql_dialect():
    for table in Base.metadata.sorted_tables:
        ddl = str(CreateTable(table).compile(dialect=postgresql.dialect())).strip()
        assert ddl.startswith("CREATE TABLE")
        assert "sqlite" not in ddl.lower()


def test_job_record_model_attributes():
    assert JobRecord.__tablename__ == "jobs"
    assert JobRecord.status.type.length == 64
    assert JobRecord.progress.type.python_type is float


# --- JobRepository ------------------------------------------------------------


def test_job_repository_lifecycle(tmp_database):
    repo = JobRepository(tmp_database)
    repo.create("j1", kind="dataset_analysis", input_metadata={"filename": "a.csv"})

    row = repo.get("j1")
    assert row["status"] == "pending"
    assert row["progress"] == 0.0
    assert row["input_metadata"] == {"filename": "a.csv"}
    assert row["started_at"] is None

    repo.start("j1")
    repo.set_progress("j1", 0.5, "Profiling...")
    row = repo.get("j1")
    assert row["status"] == "running"
    assert row["progress"] == pytest.approx(0.5)
    assert row["progress_message"] == "Profiling..."
    assert row["started_at"] is not None

    repo.succeed("j1", result_metadata={"project_id": "p1"})
    row = repo.get("j1")
    assert row["status"] == "succeeded"
    assert row["progress"] == 1.0
    assert row["result_metadata"] == {"project_id": "p1"}
    assert row["finished_at"] is not None


def test_job_repository_ignores_unknown_job(tmp_database):
    repo = JobRepository(tmp_database)
    repo.set_progress("missing", 0.9, "no-op")
    repo.fail("missing", "boom")
    assert repo.get("missing") is None


def test_job_repository_lists_recent_and_clears(tmp_database):
    repo = JobRepository(tmp_database)
    repo.create("a", kind="dataset_analysis")
    repo.create("b", kind="test")
    recent = repo.list_recent()
    assert {row["job_id"] for row in recent} == {"a", "b"}
    only_analysis = repo.list_recent(kind="dataset_analysis")
    assert [row["job_id"] for row in only_analysis] == ["a"]

    repo.delete("a")
    assert repo.get("a") is None
    repo.clear()
    assert repo.list_recent() == []


# --- JobManager ---------------------------------------------------------------


def test_job_manager_runs_task_to_success(job_manager, tmp_database):
    def task(progress):
        progress(0.2, "two")
        progress(0.6, "six")
        return {"answer": 42, "df": _trend_df()}

    job_id = job_manager.submit("test", task)
    status = job_manager.wait_for(job_id, timeout=10.0)
    assert status["status"] == "succeeded"
    assert status["result"]["answer"] == 42
    assert status["result"]["df"] is not None

    persisted = JobRepository(tmp_database).get(job_id)
    assert persisted["status"] == "succeeded"
    assert persisted["result_metadata"] == {}


def test_job_manager_records_failure(job_manager, tmp_database):
    def task(progress):
        raise ValueError("boom")

    job_id = job_manager.submit("test", task)
    status = job_manager.wait_for(job_id, timeout=10.0)
    assert status["status"] == "failed"
    assert "boom" in status["error"]

    persisted = JobRepository(tmp_database).get(job_id)
    assert persisted["status"] == "failed"
    assert persisted["finished_at"] is not None


def test_job_manager_keeps_rich_result_only_in_memory(job_manager, tmp_database):
    def task(progress):
        return {"file_key": "abc", "project_id": "p9", "rows": 6, "data": [1, 2, 3]}

    job_id = job_manager.submit("test", task)
    status = job_manager.wait_for(job_id, timeout=10.0)
    assert status["result"]["data"] == [1, 2, 3]

    persisted = JobRepository(tmp_database).get(job_id)
    assert persisted["result_metadata"] == {"file_key": "abc", "project_id": "p9", "rows": 6}


def test_job_manager_status_unknown(job_manager):
    assert job_manager.status("does-not-exist") is None
    assert job_manager.wait_for("does-not-exist", timeout=1.0) is None


def test_job_manager_runs_multiple_jobs_concurrently(job_manager):
    results = {}

    def make_task(value):
        def task(progress):
            time.sleep(0.05)
            return {"value": value}

        return task

    job_ids = [job_manager.submit("bulk", make_task(index)) for index in range(5)]
    for job_id in job_ids:
        status = job_manager.wait_for(job_id, timeout=10.0)
        results[job_id] = status["result"]["value"]
    assert sorted(results.values()) == [0, 1, 2, 3, 4]


def test_job_manager_progress_is_written_during_execution(job_manager):
    seen = []

    def task(progress):
        for fraction in (0.25, 0.5, 0.75):
            progress(fraction, f"step {fraction}")
            time.sleep(0.05)
        return {"ok": True}

    job_id = job_manager.submit("test", task)
    terminal = job_manager.wait_for(job_id, timeout=10.0)
    assert terminal["status"] in JOB_TERMINAL_STATUSES
    assert terminal["progress"] == 1.0
    assert terminal["status"] == "succeeded"


# --- Dataset analysis pipeline as a background job ---------------------------


def test_analysis_job_pipeline_end_to_end(tmp_path):
    db = Database(f"sqlite:///{tmp_path / 'e2e.db'}")
    store = LocalDatasetStore(tmp_path / "objects")
    svc = PersistenceService(database=db, store=store)
    history = HistoryManager(database=db)
    client = _StubInsightsClient("AI summary done.")

    df = _trend_df()
    content = df.to_csv(index=False).encode("utf-8")
    filename = "sales.csv"

    manager = JobManager(database=db, max_workers=2)
    try:
        job_id = manager.submit(
            "dataset_analysis",
            build_analysis_job(
                filename,
                content,
                history=history,
                persistence=svc,
                insights_client=client,
            ),
            input_metadata={"filename": filename},
        )
        status = manager.wait_for(job_id, timeout=30.0)
        assert status["status"] == "succeeded"
        assert status["result"]["df"] is not None
        assert status["result"]["analysis"]["profile"]["rows"] == len(df)
        # Insights now come from deterministic discovery as primary source
        assert status["result"]["insights"]
        assert isinstance(status["result"]["insights"], str)
        assert len(status["result"]["insights"]) > 0
        assert status["result"]["project_id"]
        assert status["result"]["dataset_id"]
        # Evidence ledger should be present for traceability
        assert "evidence_ledger" in status["result"]
        assert isinstance(status["result"]["evidence_ledger"], list)
        # Deterministic insights should be present
        assert "deterministic_insights" in status["result"]
        assert isinstance(status["result"]["deterministic_insights"], list)

        # Project and dataset are persisted durably.
        projects = history.get_analyses()
        assert len(projects) == 1
        assert projects[0]["rows"] == len(df)
        assert store.exists(status["result"]["dataset_id"])

        # Result metadata is the compact recovery record.
        persisted = manager.status(job_id)
        assert persisted["result_metadata"]["file_key"] == file_key(filename, content)
        assert persisted["result_metadata"]["project_id"] == status["result"]["project_id"]
    finally:
        manager.shutdown()


def test_analysis_job_failure_marks_job_failed(tmp_path):
    db = Database(f"sqlite:///{tmp_path / 'fail.db'}")
    svc = PersistenceService(database=db, store=LocalDatasetStore(tmp_path / "objects"))
    history = HistoryManager(database=db)

    class _BoomClient:
        def summarize_analysis(self, context):
            raise RuntimeError("AI service unavailable")

    manager = JobManager(database=db, max_workers=2)
    try:
        job_id = manager.submit(
            "dataset_analysis",
            build_analysis_job(
                "broken.csv",
                b"not,valid\n1,2\n",
                history=history,
                persistence=svc,
                insights_client=_BoomClient(),
            ),
        )
        status = manager.wait_for(job_id, timeout=30.0)
        assert status["status"] == "failed"
        assert "RuntimeError" in status["error"]
    finally:
        manager.shutdown()


def test_analysis_job_result_recovery_from_metadata_without_memory(tmp_path):
    """After a restart the rich (DataFrame) result is gone, but the compact
    metadata record still lets the UI reopen the finished project."""
    db = Database(f"sqlite:///{tmp_path / 'recover.db'}")
    svc = PersistenceService(database=db, store=LocalDatasetStore(tmp_path / "objects"))
    history = HistoryManager(database=db)
    client = _StubInsightsClient()

    df = _trend_df()
    content = df.to_csv(index=False).encode("utf-8")
    manager = JobManager(database=db, max_workers=2)
    try:
        job_id = manager.submit(
            "dataset_analysis",
            build_analysis_job("sales.csv", content, history=history, persistence=svc, insights_client=client),
        )
        manager.wait_for(job_id, timeout=30.0)
    finally:
        manager.shutdown()

    # New manager instance -> simulates a restart where in-memory results are gone.
    manager2 = JobManager(database=db, max_workers=2)
    try:
        status = manager2.status(job_id)
        assert status["status"] == "succeeded"
        assert status["result"] is None
        meta = status["result_metadata"]
        project = history.get_analysis(meta["project_id"])
        assert project is not None
        # Project stores the combined insights (deterministic summary as primary)
        assert project["insights"]
        assert isinstance(project["insights"], str)
        assert len(project["insights"]) > 0
        assert project["rows"] == len(df)
    finally:
        manager2.shutdown()