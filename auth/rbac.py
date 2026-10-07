"""Roles, permissions, and the authenticated caller identity.

Authorization is enforced at the persistence boundary, never by hiding UI.
Every role is scoped to a tenant: an admin may read and manage anything inside
the admin's own tenant, while analysts and viewers only ever touch resources
they created. Cross-tenant access is rejected for every role, including admin.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


class AccessDenied(Exception):
    """Raised when a principal attempts an operation they are not permitted to do."""


ROLE_ADMIN = "admin"
ROLE_ANALYST = "analyst"
ROLE_VIEWER = "viewer"
ROLES = (ROLE_ADMIN, ROLE_ANALYST, ROLE_VIEWER)

# Resource capabilities -----------------------------------------------------------------
PROJECT_READ = "project.read"
PROJECT_WRITE = "project.write"
PROJECT_DELETE = "project.delete"
DATASET_READ = "dataset.read"
DATASET_WRITE = "dataset.write"
DATASET_DELETE = "dataset.delete"
RUN_READ = "run.read"
RUN_WRITE = "run.write"
REPORT_READ = "report.read"
REPORT_WRITE = "report.write"
REPORT_DELETE = "report.delete"
USER_MANAGE = "user.manage"
TENANT_MANAGE = "tenant.manage"

_VIEWER = frozenset({PROJECT_READ, DATASET_READ, RUN_READ, REPORT_READ})
_ANALYST = _VIEWER | frozenset(
    {
        PROJECT_WRITE,
        PROJECT_DELETE,
        DATASET_WRITE,
        DATASET_DELETE,
        RUN_WRITE,
        REPORT_WRITE,
        REPORT_DELETE,
    }
)
_ADMIN = _ANALYST | frozenset({USER_MANAGE, TENANT_MANAGE})

ROLE_PERMISSIONS = {
    ROLE_VIEWER: _VIEWER,
    ROLE_ANALYST: _ANALYST,
    ROLE_ADMIN: _ADMIN,
}


def validate_role(role: str) -> str:
    if role not in ROLES:
        raise ValueError(f"unknown role: {role!r}")
    return role


def has_permission(role: str, permission: str) -> bool:
    return permission in ROLE_PERMISSIONS.get(role, frozenset())


@dataclass(frozen=True)
class Principal:
    """Authenticated caller identity used by every authorization check."""

    user_id: str
    tenant_id: str
    role: str
    username: str
    display_name: str = ""
    is_admin: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "is_admin", self.role == ROLE_ADMIN)


def ensure(
    principal: Optional[Principal],
    permission: str,
    *,
    owner: Optional[str] = None,
    tenant: Optional[str] = None,
) -> None:
    """Guarantee ``principal`` may perform ``permission`` on the given resource.

    Raises :class:`AccessDenied` when the role lacks the capability, when the
    resource lives in a different tenant (always forbidden), or — for anything
    short of an admin — when the resource belongs to someone else.
    """
    if principal is None:
        raise AccessDenied("unauthenticated")
    if not has_permission(principal.role, permission):
        raise AccessDenied(f"{principal.role!r} lacks permission {permission!r}")
    if tenant is not None and tenant != principal.tenant_id:
        raise AccessDenied("cross-tenant access is forbidden")
    if owner is not None and not principal.is_admin and owner != principal.user_id:
        raise AccessDenied(f"{principal.user_id!r} does not own the resource")


def principal_to_dict(principal: Principal) -> dict:
    return {
        "user_id": principal.user_id,
        "tenant_id": principal.tenant_id,
        "role": principal.role,
        "username": principal.username,
        "display_name": principal.display_name,
    }


def principal_from_dict(payload: Optional[dict]) -> Optional[Principal]:
    if not payload:
        return None
    try:
        return Principal(
            user_id=str(payload["user_id"]),
            tenant_id=str(payload["tenant_id"]),
            role=str(payload["role"]),
            username=str(payload["username"]),
            display_name=str(payload.get("display_name") or ""),
        )
    except KeyError:
        return None


__all__ = [
    "AccessDenied",
    "Principal",
    "ROLE_ADMIN",
    "ROLE_ANALYST",
    "ROLE_VIEWER",
    "ROLES",
    "ROLE_PERMISSIONS",
    "ensure",
    "has_permission",
    "principal_from_dict",
    "principal_to_dict",
    "validate_role",
]