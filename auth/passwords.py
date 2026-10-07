"""Password hashing and verification.

Uses PBKDF2-HMAC-SHA256 from the standard library with a per-password random
salt so no new dependencies are required. Stored hashes carry their own
iteration count, making future strengthening possible without a migration.

Format: ``pbkdf2_sha256$<iterations>$<salt_hex>$<digest_hex>``
"""

from __future__ import annotations

import hashlib
import hmac
import secrets

PBKDF2_ITERATIONS = 260_000
_SALT_BYTES = 16
_PREFIX = "pbkdf2_sha256"


def hash_password(password: str, *, iterations: int = PBKDF2_ITERATIONS) -> str:
    """Hash ``password`` with a fresh random salt and return a self-describing string."""
    salt = secrets.token_bytes(_SALT_BYTES)
    return _encode(password, salt, iterations)


def verify_password(password: str, stored: str) -> bool:
    """Return True when ``password`` matches the ``stored`` hash.

    The stored string's own iteration count is honored so old hashes keep
    verifying after defaults are strengthened.
    """
    parts = stored.split("$")
    if len(parts) != 4 or parts[0] != _PREFIX:
        return False
    try:
        iterations = int(parts[1])
        salt = bytes.fromhex(parts[2])
        expected = parts[3]
    except (TypeError, ValueError):
        return False
    if iterations < 1_000:
        return False
    actual = _digest(password, salt, iterations)
    return hmac.compare_digest(actual, expected)


def _encode(password: str, salt: bytes, iterations: int) -> str:
    return f"{_PREFIX}${iterations}${salt.hex()}${_digest(password, salt, iterations)}"


def _digest(password: str, salt: bytes, iterations: int) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations).hex()


__all__ = ["hash_password", "verify_password", "PBKDF2_ITERATIONS"]