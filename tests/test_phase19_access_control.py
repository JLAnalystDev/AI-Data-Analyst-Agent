"""Phase 19: authentication, authorization, role-based access control, and
tenant isolation — enforced at the persistence boundary, never by hiding UI.
"""

import pandas as pd
import pytest
from sqlalchemy import inspect
from sqlalchemy.schema import CreateTable
from types import SimpleNamespace

from auth import (
    ROLE_ADMIN,
    ROLE_ANALYST,
    ROLE_VIEWER,
    AccessDenied,
    Principal,
    ensure,
    has_permission,
    hash_password,
    principal_from_dict,
    principal_to_dict,
    validate_role,
    verify_password,
)
from history import HistoryManager
from persistence.database import Database
from persistence.models import (
    DEFAULT_TENANT_ID,
    AnalysisProject,
    DatasetRecord,
    JobRecord,
    ReportRecord,
    Base,
)
from persistence.retention import enforce_retention
from persistence.storage import LocalDatasetStore
from services.access_control import AccessControl, SecurityBoundary, auth_enabled, slugify_tenant
from services.analysis_jobs import build_analysis_job
from services.job_manager import JobManager
from services.persistence_service import PersistenceService
from persistence.repositories import (
    DatasetRepository,
    JobRepository,
    ProjectRepository,
    ReportRepository,
    TenantRepository,
    UserRepository,
)


def _trend_df() -> pd.DataFrame:
    return pd.DataFrame({"Region": ["West", "East"], "Sales": [100.0, 80.0]})


@pytest.fixture
def env(tmp_path):
    db = Database(f"sqlite:///{tmp_path / 'phase19.db'}")
    db.create_all()
    store = LocalDatasetStore(tmp_path / "objects")
    persistence = PersistenceService(database=db, store=store, retention_days=30)
    history = HistoryManager(database=db)
    return SimpleNamespace(db=db, persistence=persistence, history=history, store=store)


def p(uid: str, tenant: str = DEFAULT_TENANT_ID, role: str = ROLE_ANALYST, name: str = "") -> Principal:
    return Principal(user_id=uid, tenant_id=tenant, role=role, username=name or uid, display_name=name or uid)


# ============================================================================
# Passwords
# ============================================================================


def test_password_hash_roundtrip():
    stored = hash_password("correct horse battery staple")
    assert verify_password("correct horse battery staple", stored)
    assert not verify_password("wrong password", stored)


def test_password_hash_uses_unique_salt():
    assert hash_password("same-password") != hash_password("same-password")


def test_password_rejects_malformed_stored():
    assert not verify_password("x", "")
    assert not verify_password("x", "pbkdf2_sha256$bad$zz$zz")
    assert not verify_password("x", "not-a-hash")


# ============================================================================
# RBAC
# ============================================================================


def test_role_permission_matrix():
    assert has_permission(ROLE_VIEWER, "project.read")
    assert not has_permission(ROLE_VIEWER, "project.write")
    assert has_permission(ROLE_ANALYST, "project.delete")
    assert has_permission(ROLE_ANALYST, "report.write")
    assert not has_permission(ROLE_ANALYST, "user.manage")
    assert has_permission(ROLE_ADMIN, "user.manage")
    assert has_permission(ROLE_ADMIN, "dataset.read")
    assert not has_permission("bogus", "project.read")


def test_validate_role():
    validate_role(ROLE_ADMIN)
    with pytest.raises(ValueError):
        validate_role("root")


def test_ensure_denies_missing_permission():
    with pytest.raises(AccessDenied):
        ensure(p("u1", role=ROLE_VIEWER), "project.write")


def test_ensure_denies_cross_tenant_even_for_admin():
    admin = p("admin", tenant="acme", role=ROLE_ADMIN)
    with pytest.raises(AccessDenied):
        ensure(admin, "project.read", owner="someone", tenant="globex")


def test_ensure_denies_non_owner_for_non_admin():
    analyst = p("u1", tenant="acme")
    with pytest.raises(AccessDenied):
        ensure(analyst, "project.read", owner="u2", tenant="acme")


def test_admin_may_access_any_owner_in_own_tenant():
    admin = p("admin", tenant="acme", role=ROLE_ADMIN)
    ensure(admin, "project.read", owner="u2", tenant="acme")


def test_ensure_denies_unauthenticated():
    with pytest.raises(AccessDenied):
        ensure(None, "project.read")


def test_principal_roundtrip_and_is_admin():
    original = Principal(user_id="ab", tenant_id="acme", role=ROLE_ADMIN, username="alice", display_name="Alice")
    assert original.is_admin
    restored = principal_from_dict(principal_to_dict(original))
    assert restored == original
    analyst = p("x", role=ROLE_ANALYST)
    assert not analyst.is_admin
    assert principal_from_dict({}) is None
    assert principal_from_dict(None) is None


# ============================================================================
# Tenants, users, authentication
# ============================================================================


def test_tenant_get_or_create(env):
    tenants = TenantRepository(env.db)
    assert tenants.get_or_create("acme", "Acme Inc") == "acme"
    assert tenants.get("acme")["name"] == "Acme Inc"
    tenants.get_or_create("acme", "Acme Inc")  # idempotent
    assert len(tenants.list()) == 1


def test_create_and_authenticate_user(env):
    access = AccessControl(env.db)
    actor = access.bootstrap_admin(username="root", password="root-password-1")
    created = access.create_user(actor, username="alice", password="alice-password-1", role=ROLE_ANALYST, display_name="Alice", tenant_name="Acme")
    assert created.tenant_id == "acme"
    assert principal_from_dict(principal_to_dict(created)) == created

    authenticated = access.authenticate("alice", "alice-password-1")
    assert authenticated is not None
    assert authenticated.user_id == created.user_id
    assert authenticated.role == ROLE_ANALYST
    assert access.authenticate("alice", "nope") is None
    assert access.authenticate("ghost", "alice-password-1") is None


def test_authentication_rejects_disabled_user(env):
    access = AccessControl(env.db)
    actor = access.bootstrap_admin(username="root", password="root-password-1")
    created = access.create_user(actor, username="bob", password="bob-password-1", role=ROLE_VIEWER)
    access.set_user_enabled(actor, created.user_id, False)
    assert access.authenticate("bob", "bob-password-1") is None


def test_duplicate_username_rejected(env):
    users = UserRepository(env.db)
    users.create(username="dup", password_hash=hash_password("x"), role=ROLE_VIEWER)
    with pytest.raises(ValueError):
        users.create(username="dup", password_hash=hash_password("y"), role=ROLE_VIEWER)


def test_user_list_omits_password_hash(env):
    users = UserRepository(env.db)
    users.create(username="alice", password_hash=hash_password("secret-1"), role=ROLE_ANALYST)
    listed = users.list()
    assert len(listed) == 1
    assert "password_hash" not in listed[0]
    assert listed[0]["username"] == "alice"
    creds = users.get_credentials("alice")
    assert creds["password_hash"].startswith("pbkdf2_sha256$")


def test_bootstrap_admin_is_idempotent(env):
    access = AccessControl(env.db)
    first = access.bootstrap_admin(username="root", password="root-password-1")
    second = access.bootstrap_admin(username="root", password="root-password-1")
    assert first.user_id == second.user_id
    assert access.authenticate("root", "root-password-1") is not None


def test_auth_enabled_flag(monkeypatch):
    monkeypatch.delenv("AUTH_ENABLED", raising=False)
    assert auth_enabled() is False
    monkeypatch.setenv("AUTH_ENABLED", "true")
    assert auth_enabled() is True


def test_slugify_tenant():
    assert slugify_tenant("Acme Corporation") == "acme-corporation"
    assert slugify_tenant("  ") == DEFAULT_TENANT_ID


def test_admin_only_user_management(env):
    access = AccessControl(env.db)
    admin = access.bootstrap_admin(username="root", password="root-password-1")
    analyst = access.create_user(admin, username="kid", password="kid-password-1", role=ROLE_ANALYST)
    with pytest.raises(AccessDenied):
        access.list_users(analyst)
    with pytest.raises(AccessDenied):
        access.create_user(analyst, username="hacked", password="hacked-password-1", role=ROLE_ADMIN)
    with pytest.raises(AccessDenied):
        access.delete_user(analyst, analyst.user_id)


def test_weak_password_rejected(env):
    access = AccessControl(env.db)
    admin = access.bootstrap_admin(username="root", password="root-password-1")
    with pytest.raises(ValueError):
        access.create_user(admin, username="weak", password="short", role=ROLE_VIEWER)


# ============================================================================
# Ownership recording + tenant/owner isolation (the enforcement layer)
# ============================================================================


def test_project_ownership_recorded(env):
    history = env.history
    pid = history.create_analysis({"name": "Mine", "filename": "a.csv", "rows": 5, "columns": 2}, owner="u-a", tenant_id="acme")
    row = next(item for item in env.persistence.projects.list(include_archived=True) if item["id"] == pid)
    assert row["created_by"] == "u-a"
    assert row["tenant_id"] == "acme"


def test_cross_tenant_project_isolation(env):
    alice = p("u-a", tenant="acme")
    bob = p("u-b", tenant="globex")
    boundary_a = SecurityBoundary(alice, persistence=env.persistence, history=env.history)
    boundary_b = SecurityBoundary(bob, persistence=env.persistence, history=env.history)

    pid = boundary_a.save_project({"name": "Alice plan", "filename": "a.csv", "rows": 5, "columns": 2})

    # Bob cannot see it, open it, or touch it — at the persistence layer.
    assert boundary_b.list_projects() == []
    assert boundary_b.get_project(pid) is None
    with pytest.raises(AccessDenied):
        env.history.rename_analysis(pid, "Hijacked", tenant_id="globex", created_by="u-b")
    with pytest.raises(AccessDenied):
        env.history.delete_analysis(pid, tenant_id="globex", created_by="u-b")
    with pytest.raises(AccessDenied):
        env.history.set_archived(pid, True, tenant_id="globex", created_by="u-b")

    # Alice still owns it.
    assert boundary_a.get_project(pid) is not None
    assert [item["id"] for item in boundary_a.list_projects()] == [pid]


def test_same_tenant_viewer_is_isolated_from_other_users(env):
    alice = p("u-a", tenant="acme")
    viewer = p("u-v", tenant="acme", role=ROLE_VIEWER)
    boundary_a = SecurityBoundary(alice, persistence=env.persistence, history=env.history)
    boundary_v = SecurityBoundary(viewer, persistence=env.persistence, history=env.history)

    pid = boundary_a.save_project({"name": "Secret", "filename": "s.csv", "rows": 1, "columns": 1})
    assert boundary_v.get_project(pid) is None
    assert boundary_v.list_projects() == []
    with pytest.raises(AccessDenied):
        boundary_v.delete_project(pid)
    # The viewer CAN read their own (empty) workspace.
    assert boundary_v.list_projects() == []


def test_tenant_admin_sees_tenant_wide_data(env):
    alice = p("u-a", tenant="acme")
    admin = p("u-admin", tenant="acme", role=ROLE_ADMIN)
    boundary_a = SecurityBoundary(alice, persistence=env.persistence, history=env.history)
    boundary_admin = SecurityBoundary(admin, persistence=env.persistence, history=env.history)

    pid = boundary_a.save_project({"name": "Wide", "filename": "w.csv", "rows": 2, "columns": 2})
    listed = boundary_admin.list_projects()
    assert [item["id"] for item in listed] == [pid]
    assert boundary_admin.get_project(pid) is not None


def test_cross_tenant_admin_is_blocked(env):
    admin_b = p("u-admin", tenant="globex", role=ROLE_ADMIN)
    boundary_b = SecurityBoundary(admin_b, persistence=env.persistence, history=env.history)
    pid = env.history.create_analysis({"name": "Acme", "filename": "a.csv", "rows": 1, "columns": 1}, owner="u-a", tenant_id="acme")
    assert boundary_b.get_project(pid) is None
    assert boundary_b.list_projects() == []
    with pytest.raises(AccessDenied):
        env.history.delete_analysis(pid, tenant_id="globex")


def test_legacy_rows_visible_only_to_default_tenant_admin(env):
    # A row created before tenancy has the default tenant and no owner.
    legacy = env.history.create_analysis({"name": "Legacy", "filename": "old.csv", "rows": 4, "columns": 2})
    local_admin = SecurityBoundary(p("local", role=ROLE_ADMIN), persistence=env.persistence, history=env.history)
    analyst = SecurityBoundary(p("u-x", role=ROLE_ANALYST), persistence=env.persistence, history=env.history)
    assert local_admin.get_project(legacy) is not None
    assert analyst.get_project(legacy) is None


def test_dataset_isolation(env):
    ds_a = env.persistence.save_dataset("ds-a", "a.csv", b"a,b\n1,2\n", owner="u-a", tenant_id="acme")
    ds_b = env.persistence.save_dataset("ds-b", "b.csv", b"c,d\n3,4\n", owner="u-b", tenant_id="globex")

    repo = env.persistence.datasets
    assert repo.get(ds_a, tenant_id="acme", created_by="u-a") is not None
    assert repo.get(ds_a, tenant_id="globex") is None
    assert repo.get(ds_b, tenant_id="acme") is None
    assert [d["dataset_id"] for d in repo.list(tenant_id="acme", created_by="u-a")] == [ds_a]
    with pytest.raises(AccessDenied):
        repo.delete(ds_a, tenant_id="globex")
    assert repo.get(ds_a, tenant_id="acme", created_by="u-a") is not None


def test_run_isolation(env):
    run_a = env.persistence.save_run({"goal": "q", "dataset_id": "ds-a", "steps": []}, owner="u-a", tenant_id="acme")
    env.persistence.save_run({"goal": "q2", "dataset_id": "ds-b", "steps": []}, owner="u-b", tenant_id="globex")
    assert env.persistence.runs.get(run_a, tenant_id="acme", created_by="u-a") is not None
    assert env.persistence.runs.get(run_a, tenant_id="globex") is None


def test_report_isolation(env):
    r_a = env.persistence.save_report({"title": "A", "dataset_name": "a.csv"}, owner="u-a", tenant_id="acme")
    env.persistence.save_report({"title": "B", "dataset_name": "b.csv"}, owner="u-b", tenant_id="globex")
    assert env.persistence.reports.get(r_a, tenant_id="acme", created_by="u-a") is not None
    assert env.persistence.reports.get(r_a, tenant_id="globex") is None
    assert [r["id"] for r in env.persistence.reports.list(tenant_id="acme", created_by="u-a")] == [r_a]
    with pytest.raises(AccessDenied):
        ReportRepository(env.db).delete(r_a, tenant_id="globex")
    assert env.persistence.reports.get(r_a, tenant_id="acme", created_by="u-a") is not None


def test_clear_history_is_scoped(env):
    alice = p("u-a", tenant="acme")
    bob = p("u-b", tenant="acme")
    boundary_a = SecurityBoundary(alice, persistence=env.persistence, history=env.history)
    boundary_b = SecurityBoundary(bob, persistence=env.persistence, history=env.history)
    pid_a = boundary_a.save_project({"name": "A", "filename": "a.csv", "rows": 1, "columns": 1})
    boundary_b.save_project({"name": "B", "filename": "b.csv", "rows": 1, "columns": 1})

    boundary_a.clear_projects()
    env_history = env.history.get_analyses(tenant_id="acme", created_by=None)
    env_history_ids = [item["id"] for item in env_history]
    assert pid_a not in env_history_ids
    assert any(item["name"] == "B" for item in env_history)


def test_job_ownership_and_scoped_status(env):
    manager = JobManager(database=env.db, max_workers=2)
    try:
        job_id = manager.submit("test", lambda progress: {"ok": True}, owner=p("u-a", tenant="acme"), tenant_id="acme")
        status = manager.status(job_id, tenant_id="acme", created_by="u-a")
        assert status is not None
        assert manager.status(job_id, tenant_id="globex") is None
        jobs = JobRepository(env.db).list_recent(tenant_id="acme", created_by="u-a")
        assert [item["job_id"] for item in jobs] == [job_id]
        assert jobs[0]["tenant_id"] == "acme"
    finally:
        manager.shutdown()


def test_retention_respects_tenant_scope(env):
    from datetime import datetime, timedelta, timezone

    from persistence.models import DatasetRecord

    env.persistence.save_dataset("expired-acme", "a.csv", b"a,b\n1,1\n", owner="u-a", tenant_id="acme")
    env.persistence.save_dataset("expired-globex", "g.csv", b"x\n1\n", owner="u-b", tenant_id="globex")
    with env.db.session_scope() as session:
        for tenant, key in (("acme", "expired-acme"), ("globex", "expired-globex")):
            row = session.get(DatasetRecord, (tenant, key))
            row.retention_expires_at = (datetime.now(timezone.utc) - timedelta(days=31)).isoformat()

    purged = enforce_retention(database=env.db, store=env.store, retention_days=30, tenant_id="acme")
    assert "expired-acme" in purged
    assert "expired-globex" not in purged
    assert env.persistence.datasets.get("expired-globex", tenant_id="globex") is not None
    assert env.persistence.datasets.get("expired-acme", tenant_id="acme") is None


# ============================================================================
# SecurityBoundary end-to-end + background job attribution
# ============================================================================


class _StubInsightsClient:
    def summarize_analysis(self, context):
        return "Deterministic summary."


def test_boundary_viewer_is_read_only(env):
    viewer = p("u-v", tenant="acme", role=ROLE_VIEWER)
    boundary = SecurityBoundary(viewer, persistence=env.persistence, history=env.history)
    with pytest.raises(AccessDenied):
        boundary.save_project({"name": "No", "filename": "n.csv", "rows": 1, "columns": 1})
    with pytest.raises(AccessDenied):
        boundary.save_run({"goal": "q", "steps": []})
    with pytest.raises(AccessDenied):
        boundary.save_report({"title": "No", "dataset_name": "n.csv"})
    with pytest.raises(AccessDenied):
        boundary.submit_job("dataset_analysis", lambda progress: None)


def test_boundary_analyst_can_create_and_delete_own(env):
    alice = p("u-a", tenant="acme")
    boundary = SecurityBoundary(alice, persistence=env.persistence, history=env.history)
    pid = boundary.save_project({"name": "Owned", "filename": "o.csv", "rows": 1, "columns": 1})
    assert boundary.get_project(pid) is not None
    boundary.rename_project(pid, "Owned v2")
    boundary.delete_project(pid)
    assert boundary.get_project(pid) is None


def test_boundary_submit_job_and_scoped_poll(env):
    manager = JobManager(database=env.db, max_workers=2)
    alice = p("u-a", tenant="acme")
    boundary = SecurityBoundary(alice, persistence=env.persistence, history=env.history, jobs=manager)
    try:
        job_id = boundary.submit_job("test", lambda progress: {"done": True})
        status = boundary.job_status(job_id)
        assert status is not None
        assert status["status"] in ("pending", "running", "succeeded")
        # Another tenant reading the same id is denied.
        other = SecurityBoundary(p("u-b", tenant="globex"), persistence=env.persistence, history=env.history, jobs=manager)
        assert other.job_status(job_id) is None
    finally:
        manager.shutdown()


def test_analysis_job_attributes_project_and_dataset_to_owner(env):
    manager = JobManager(database=env.db, max_workers=2)
    alice = p("u-a", tenant="acme")
    bob = p("u-b", tenant="globex")
    content = _trend_df().to_csv(index=False).encode("utf-8")
    try:
        job_id = manager.submit(
            "dataset_analysis",
            build_analysis_job(
                "sales.csv",
                content,
                history=env.history,
                persistence=env.persistence,
                insights_client=_StubInsightsClient(),
                owner=alice,
            ),
            owner=alice,
            tenant_id="acme",
        )
        status = manager.wait_for(job_id, timeout=60.0)
        assert status["status"] == "succeeded"
        project_id = status["result"]["project_id"]
        dataset_id = status["result"]["dataset_id"]

        boundary_a = SecurityBoundary(alice, persistence=env.persistence, history=env.history)
        boundary_b = SecurityBoundary(bob, persistence=env.persistence, history=env.history)
        assert boundary_a.get_project(project_id) is not None
        assert boundary_a.get_dataset(dataset_id) is not None
        assert boundary_b.get_project(project_id) is None
        assert boundary_b.get_dataset(dataset_id) is None
    finally:
        manager.shutdown()


# ============================================================================
# Schema guarantees
# ============================================================================


def test_tenancy_tables_and_columns_created(env):
    tables = set(inspect(env.db.engine).get_table_names())
    assert {"tenants", "users"} <= tables
    for table, model in (("analyses", AnalysisProject), ("datasets", DatasetRecord), ("jobs", JobRecord), ("reports", ReportRecord)):
        columns = {column["name"] for column in inspect(env.db.engine).get_columns(table)}
        assert {"created_by", "tenant_id"} <= columns, table
    assert {column["name"] for column in inspect(env.db.engine).get_columns("users")} >= {"tenant_id", "username", "role", "enabled", "password_hash"}


def test_tenancy_ddl_compiles_on_postgresql_dialect():
    from sqlalchemy.dialects import postgresql

    generated = [str(CreateTable(table).compile(dialect=postgresql.dialect())) for table in Base.metadata.sorted_tables]
    assert any("CREATE TABLE tenants" in ddl for ddl in generated)
    assert any("CREATE TABLE users" in ddl for ddl in generated)
    assert all(ddl.lstrip().startswith("CREATE TABLE") for ddl in generated)