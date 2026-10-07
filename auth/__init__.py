"""Identity and access-control primitives for multi-user deployments."""

from .passwords import PBKDF2_ITERATIONS, hash_password, verify_password
from .rbac import (
    ROLE_ADMIN,
    ROLE_ANALYST,
    ROLE_PERMISSIONS,
    ROLE_VIEWER,
    ROLES,
    AccessDenied,
    Principal,
    ensure,
    has_permission,
    principal_from_dict,
    principal_to_dict,
    validate_role,
)

__all__ = [
    "AccessDenied",
    "PBKDF2_ITERATIONS",
    "Principal",
    "ROLE_ADMIN",
    "ROLE_ANALYST",
    "ROLE_PERMISSIONS",
    "ROLE_VIEWER",
    "ROLES",
    "ensure",
    "hash_password",
    "has_permission",
    "principal_from_dict",
    "principal_to_dict",
    "validate_role",
    "verify_password",
]