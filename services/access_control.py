"""Authentication and principal-scoped access enforcement.

Two layers, both independent of the UI:

* :class:`AccessControl` — the identity store. Tenants and users, password
  verification, role validation, and admin-only user management.
* :class:`SecurityBoundary` — the principal-bound data facade. This is the only
  path the application uses to read or write projects, datasets, runs, reports,
  and jobs. Every operation re-checks the principal's role permission and then
  delegates to repositories that enforce tenant + owner scope at the SQL layer.
  Nothing depends on hiding widgets in the UI.
"""

from __future__ import annotations

import os
import re
import time
from typing import Any, Callable, Dict, List, Optional

from auth import (
    ROLE_ADMIN,
    AccessDenied,
    Principal,
    ensure,
    hash_password,
    principal_from_dict,
    principal_to_dict,
    validate_role,
    verify_password,
)
from history import HistoryManager
from persistence.database import Database, get_database
from persistence.models import DEFAULT_TENANT_ID
from persistence.repositories import TenantRepository, UserRepository
from services.persistence_service import PersistenceService

AUTH_ENABLED_VALUES = {"1", "true", "yes", "on"}
MIN_PASSWORD_LENGTH = 8
MAX_FAILED_ATTEMPTS = 6
LOCKOUT_SECONDS = 300
# The historical bootstrap fallback becomes unusable on purpose: multi-user
# deployments must explicitly set AUTH_ADMIN_PASSWORD, never rely on a known
# default. Single-user local mode is unaffected.
_WEAK_DEFAULT_PASSWORD = "change-me"


def auth_enabled() -> bool:
    """Whether the login gate is on (``AUTH_ENABLED=true``). Single-user local
    mode is the default so existing deployments keep working unchanged."""
    return os.getenv("AUTH_ENABLED", "false").strip().lower() in AUTH_ENABLED_VALUES


def slugify_tenant(name: str) -> str:
    slug = re.sub(r"[^a-z0-9-]+", "-", name.strip().lower()).strip("-") or DEFAULT_TENANT_ID
    return slug


class AccessControl:
    """Tenant and user administration plus credential verification."""

    def __init__(
        self,
        database: Database | None = None,
        *,
        max_failed_attempts: int = MAX_FAILED_ATTEMPTS,
        lockout_seconds: int = LOCKOUT_SECONDS,
    ) -> None:
        self.database = database or get_database()
        self.database.create_all()
        self.tenants = TenantRepository(self.database)
        self.users = UserRepository(self.database)
        self.max_failed_attempts = int(max_failed_attempts)
        self.lockout_seconds = int(lockout_seconds)
        self._failed_attempts: Dict[str, List[float]] = {}

    def has_users(self) -> bool:
        return bool(self.users.list())

    def _window(self) -> float:
        return time.time()

    def _is_locked(self, username: str) -> bool:
        """True when recent failed logins for ``username`` exceed the limit."""
        now = self._window()
        recent = [stamp for stamp in self._failed_attempts.get(username, []) if now - stamp < self.lockout_seconds]
        self._failed_attempts[username] = recent
        return len(recent) >= self.max_failed_attempts

    def _record_failure(self, username: str) -> None:
        self._failed_attempts.setdefault(username, []).append(self._window())

    def _clear_failures(self, username: str) -> None:
        self._failed_attempts.pop(username, None)

    def bootstrap_admin(
        self,
        *,
        username: Optional[str] = None,
        password: Optional[str] = None,
        tenant_name: str = "Default",
    ) -> Principal:
        """Create the default tenant and first admin; idempotent by username.

        Security: an admin password is never guessed from a default. When
        ``AUTH_ENABLED=true`` the operator must supply ``AUTH_ADMIN_PASSWORD``
        (at least :data:`MIN_PASSWORD_LENGTH` characters), otherwise startup
        fails closed instead of silently installing ``admin``/``change-me``.
        """
        created = self.users.get_by_username(username or self._env("AUTH_ADMIN_USERNAME", "admin"))
        if created is not None:
            return Principal(
                user_id=created["user_id"],
                tenant_id=created["tenant_id"],
                role=created["role"],
                username=created["username"],
                display_name=created["display_name"],
            )
        self.tenants.get_or_create(DEFAULT_TENANT_ID, tenant_name)
        final_username = username or self._env("AUTH_ADMIN_USERNAME", "admin")
        password_env = os.getenv("AUTH_ADMIN_PASSWORD")
        final_password = password or password_env or ""
        if not final_password or final_password == _WEAK_DEFAULT_PASSWORD:
            raise RuntimeError(
                "AUTH_ADMIN_PASSWORD is not configured. Set AUTH_ADMIN_PASSWORD "
                f"(minimum {MIN_PASSWORD_LENGTH} characters) before enabling AUTH_ENABLED=true."
            )
        if len(final_password) < MIN_PASSWORD_LENGTH:
            raise RuntimeError(
                f"AUTH_ADMIN_PASSWORD must be at least {MIN_PASSWORD_LENGTH} characters; "
                f"got {len(final_password)}."
            )
        user_id = self.users.create(
            username=final_username,
            password_hash=hash_password(final_password),
            role=ROLE_ADMIN,
            tenant_id=DEFAULT_TENANT_ID,
            display_name=final_username.title(),
        )
        return Principal(
            user_id=user_id,
            tenant_id=DEFAULT_TENANT_ID,
            role=ROLE_ADMIN,
            username=final_username,
            display_name=final_username.title(),
        )

    def local_principal(self) -> Principal:
        """Identity for single-user local mode when authentication is disabled."""
        return Principal(
            user_id="local",
            tenant_id=DEFAULT_TENANT_ID,
            role=ROLE_ADMIN,
            username="local",
            display_name="Local session",
        )

    def authenticate(self, username: str, password: str) -> Optional[Principal]:
        creds = self.users.get_credentials(username)
        if creds is None:
            return None
        if self._is_locked(creds["username"]):
            return None
        if not creds["enabled"]:
            return None
        if not verify_password(password, creds["password_hash"]):
            self._record_failure(creds["username"])
            return None
        self._clear_failures(creds["username"])
        self.users.touch_login(creds["user_id"])
        return Principal(
            user_id=creds["user_id"],
            tenant_id=creds["tenant_id"],
            role=creds["role"],
            username=creds["username"],
            display_name=creds["display_name"],
        )

    # --- admin-only user/tenant management -----------------------------------

    def create_user(
        self,
        actor: Principal,
        *,
        username: str,
        password: str,
        role: str,
        display_name: str = "",
        tenant_name: Optional[str] = None,
    ) -> Principal:
        ensure(actor, "user.manage")
        validate_role(role)
        clean_username = username.strip()
        if not clean_username:
            raise ValueError("username is required")
        if len(password) < MIN_PASSWORD_LENGTH:
            raise ValueError(f"password must be at least {MIN_PASSWORD_LENGTH} characters")
        if tenant_name:
            tenant_id = slugify_tenant(tenant_name)
            self.tenants.get_or_create(tenant_id, tenant_name)
        else:
            tenant_id = actor.tenant_id
        user_id = self.users.create(
            username=clean_username,
            password_hash=hash_password(password),
            role=role,
            tenant_id=tenant_id,
            display_name=display_name or clean_username,
        )
        return Principal(
            user_id=user_id,
            tenant_id=tenant_id,
            role=role,
            username=clean_username,
            display_name=display_name or clean_username,
        )

    def list_users(self, actor: Principal) -> List[Dict[str, Any]]:
        ensure(actor, "user.manage")
        return self.users.list(tenant_id=actor.tenant_id)

    def set_user_role(self, actor: Principal, user_id: str, role: str) -> None:
        ensure(actor, "user.manage")
        validate_role(role)
        self.users.set_role(user_id, role)

    def set_user_enabled(self, actor: Principal, user_id: str, enabled: bool) -> None:
        ensure(actor, "user.manage")
        self.users.set_enabled(user_id, enabled)

    def delete_user(self, actor: Principal, user_id: str) -> None:
        ensure(actor, "user.manage")
        if user_id == actor.user_id:
            raise AccessDenied("cannot delete the signed-in user")
        self.users.delete(user_id)

    @staticmethod
    def _env(name: str, default: str) -> str:
        return os.getenv(name, default).strip() or default


class SecurityBoundary:
    """Principal-bound, scope-enforcing facade over the persistence layer.

    Instantiate once per authenticated session and pass it down instead of the
    raw ``HistoryManager``/``PersistenceService``/``JobManager`` singletons so
    every read and write carries the caller's identity.
    """

    def __init__(
        self,
        principal: Principal,
        *,
        database: Database | None = None,
        persistence: Optional[PersistenceService] = None,
        history: Optional[HistoryManager] = None,
        jobs: Any = None,
    ) -> None:
        if not isinstance(principal, Principal):
            principal = principal_from_dict(principal) if isinstance(principal, dict) else None
            if principal is None:
                raise AccessDenied("a valid principal is required")
        self.principal = principal
        self.database = database or get_database()
        self.persistence = persistence or PersistenceService(database=self.database)
        self.history = history or HistoryManager(database=self.database)
        self.jobs = jobs

    # -- shared scope ----------------------------------------------------------

    @property
    def tenant_id(self) -> str:
        return self.principal.tenant_id

    def _scope(self) -> Dict[str, Optional[str]]:
        return {
            "tenant_id": self.principal.tenant_id,
            "created_by": None if self.principal.is_admin else self.principal.user_id,
        }

    def _own(self) -> Dict[str, str]:
        return {"owner": self.principal.user_id, "tenant_id": self.principal.tenant_id}

    def _owned(self, resource: Dict[str, Any]) -> bool:
        if resource.get("tenant_id") != self.principal.tenant_id:
            return False
        return self.principal.is_admin or resource.get("created_by") == self.principal.user_id

    # -- projects (analyses) ---------------------------------------------------

    def list_projects(self, include_archived: bool = False) -> List[Dict[str, Any]]:
        ensure(self.principal, "project.read")
        return self.history.get_analyses(include_archived=include_archived, **self._scope())

    def get_project(self, project_id: str) -> Optional[Dict[str, Any]]:
        ensure(self.principal, "project.read")
        return self.history.get_analysis(project_id, **self._scope())

    def save_project(self, project: Dict[str, Any]) -> str:
        ensure(self.principal, "project.write")
        return self.history.create_analysis(project, **self._own())

    def rename_project(self, project_id: str, name: str) -> None:
        ensure(self.principal, "project.write")
        self.history.rename_analysis(project_id, name, **self._scope())

    def set_pinned(self, project_id: str, pinned: bool) -> None:
        ensure(self.principal, "project.write")
        self.history.set_pinned(project_id, pinned, **self._scope())

    def set_archived(self, project_id: str, archived: bool) -> None:
        ensure(self.principal, "project.write")
        self.history.set_archived(project_id, archived, **self._scope())

    def delete_project(self, project_id: str) -> None:
        ensure(self.principal, "project.delete")
        self.history.delete_analysis(project_id, **self._scope())

    def clear_projects(self) -> None:
        ensure(self.principal, "project.delete")
        self.history.clear_history(**self._scope())

    # -- datasets ----------------------------------------------------------------

    def save_dataset(self, **kwargs: Any) -> str:
        ensure(self.principal, "dataset.write")
        return self.persistence.save_dataset(**kwargs, **self._own())

    def get_dataset(self, dataset_id: str) -> Optional[Dict[str, Any]]:
        ensure(self.principal, "dataset.read")
        return self.persistence.datasets.get(dataset_id, **self._scope())

    def list_datasets(self, limit: int = 50) -> List[Dict[str, Any]]:
        ensure(self.principal, "dataset.read")
        return self.persistence.datasets.list(limit=limit, **self._scope())

    # -- analysis runs (chat) ------------------------------------------------------

    def save_run(self, run: Dict[str, Any], insights: Optional[List[Dict[str, Any]]] = None) -> str:
        ensure(self.principal, "run.write")
        return self.persistence.save_run(run, insights=insights, **self._own())

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        ensure(self.principal, "run.read")
        return self.persistence.runs.get(run_id, **self._scope())

    # -- reports --------------------------------------------------------------------

    def save_report(self, report: Dict[str, Any]) -> str:
        ensure(self.principal, "report.write")
        return self.persistence.save_report(report, **self._own())

    def list_reports(self, limit: int = 50) -> List[Dict[str, Any]]:
        ensure(self.principal, "report.read")
        return self.persistence.reports.list(limit=limit, **self._scope())

    def get_report(self, report_id: str) -> Optional[Dict[str, Any]]:
        ensure(self.principal, "report.read")
        return self.persistence.reports.get(report_id, **self._scope())

    def delete_report(self, report_id: str) -> None:
        ensure(self.principal, "report.delete")
        self.persistence.reports.delete(report_id, **self._scope())

    # -- background jobs ----------------------------------------------------------------

    def submit_job(self, kind: str, task: Callable, *, input_metadata: Optional[Dict[str, Any]] = None) -> str:
        ensure(self.principal, "dataset.write")
        if self.jobs is None:
            raise RuntimeError("SecurityBoundary.jobs is not configured")
        return self.jobs.submit(
            kind,
            task,
            input_metadata=input_metadata,
            owner=self.principal,
            tenant_id=self.principal.tenant_id,
        )

    def job_status(self, job_id: str) -> Optional[Dict[str, Any]]:
        if self.jobs is None:
            return None
        return self.jobs.status(job_id, **self._scope())


__all__ = [
    "AccessControl",
    "AUTH_ENABLED_VALUES",
    "MIN_PASSWORD_LENGTH",
    "SecurityBoundary",
    "auth_enabled",
    "slugify_tenant",
]