"""Phase 23 operational readiness preflight and liveness probe.

Two deliberately separate concerns:

* **Readiness** (``python healthcheck.py``) validates that a deployment is
  configured well enough to start: critical modules import, writable
  directories exist, the database is reachable, and authentication is not left
  in a state that would fail closed on startup. It is a *preflight*, not a
  liveness signal, and it never runs analytics.
* **Liveness** (``python healthcheck.py --live``) asks the running Streamlit
  server whether it is serving. Streamlit already exposes this at
  ``/_stcore/health``; this wrapper only exists so the container healthcheck
  needs nothing beyond CPython.

Design constraints:
* ``app.py`` is deliberately **not** imported. Importing it constructs the
  database, the retention sweeper, the job thread pool, and the OpenAI client,
  and calls ``st.set_page_config``. A health check must be side-effect free.
* No secret value is ever read into the output, only presence booleans.
* No directory or table is created. The application already creates them; the
  check reports whether it is *able* to.

Exit codes: 0 ready, 1 not ready, 2 usage error.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, List

APP_ROOT = Path(__file__).resolve().parent

#: Directories the application writes to at runtime.
REQUIRED_DIRECTORIES = (
    ("data", "SQLite database directory (default DATABASE_URL)"),
    ("data/raw", "persisted raw dataset objects (DATASET_STORAGE_DIR)"),
    ("reports/output", "generated HTML/PDF report artifacts"),
    ("logs", "rotating application logs"),
)

#: Import surface of the running application, grouped by layer.
CRITICAL_MODULES = (
    "domain.models",
    "persistence",
    "auth",
    "analyzer.loader",
    "analyzer.insights",
    "analyzer.inferential",
    "agent.llm_client",
    "agent.tool_registry",
    "agent.agent_loop",
    "services.persistence_service",
    "services.job_manager",
    "services.access_control",
    "services.reporting_service",
    "reports.generator",
)

#: Direct dependencies worth reporting in a readiness payload.
REPORTED_DISTRIBUTIONS = (
    "streamlit",
    "pandas",
    "numpy",
    "scipy",
    "sqlalchemy",
    "reportlab",
    "openai",
    "pypdf",
    "openpyxl",
)

OK = "ok"
WARNING = "warning"
FAIL = "fail"


def _check(name: str, status: str, detail: str) -> Dict[str, str]:
    return {"name": name, "status": status, "detail": detail}


def _dist_versions() -> Dict[str, Any]:
    versions: Dict[str, Any] = {"python": sys.version.split()[0]}
    for dist in REPORTED_DISTRIBUTIONS:
        try:
            versions[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            versions[dist] = None
    return versions


def _relative_to_root(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(APP_ROOT))
    except ValueError:
        return str(path)


def _check_runtime_identity() -> List[Dict[str, str]]:
    """The application resolves several relative paths from the process CWD."""
    cwd = Path.cwd()
    if cwd == APP_ROOT:
        return [_check("working_directory", OK, str(APP_ROOT))]
    return [
        _check(
            "working_directory",
            WARNING,
            f"process CWD is {cwd}, not the application root {APP_ROOT}; "
            "relative DATABASE_URL, DATASET_STORAGE_DIR, and report output paths "
            "will resolve against the CWD",
        )
    ]


def _check_directories() -> List[Dict[str, str]]:
    results: List[Dict[str, str]] = []
    for relative, purpose in REQUIRED_DIRECTORIES:
        target = APP_ROOT / relative
        if not target.exists():
            results.append(
                _check(
                    f"directory:{relative}",
                    WARNING,
                    f"missing; the application creates it on first use ({purpose})",
                )
            )
        elif not target.is_dir():
            results.append(_check(f"directory:{relative}", FAIL, f"exists but is not a directory ({purpose})"))
        elif not os.access(target, os.W_OK):
            results.append(_check(f"directory:{relative}", FAIL, f"not writable ({purpose})"))
        else:
            results.append(_check(f"directory:{relative}", OK, f"writable ({purpose})"))
    return results


def _sqlite_path(database_url: str) -> str | None:
    if ":memory:" in database_url:
        return None
    _, _, remainder = database_url.partition("///")
    if not remainder:
        return None
    # ``sqlite:////abs/path`` keeps a leading slash in the remainder.
    return remainder


def _check_database() -> List[Dict[str, str]]:
    from sqlalchemy import create_engine, inspect, text

    from persistence.database import resolve_database_url

    database_url = resolve_database_url()
    results: List[Dict[str, str]] = []

    if database_url.startswith("sqlite"):
        raw_path = _sqlite_path(database_url)
        if raw_path is None:
            return [_check("database", OK, "in-memory SQLite; nothing to verify on disk")]
        db_path = Path(raw_path)
        if not db_path.is_absolute():
            db_path = Path.cwd() / db_path
        if not db_path.exists():
            return [
                _check(
                    "database",
                    WARNING,
                    f"SQLite file {_relative_to_root(db_path)} does not exist yet; "
                    "schema is created on first application start",
                )
            ]
        if not os.access(db_path.parent, os.W_OK):
            return [_check("database", FAIL, f"SQLite directory for {_relative_to_root(db_path)} is not writable")]
    else:
        db_path = None

    try:
        engine = create_engine(database_url, future=True, poolclass=None, connect_args={"timeout": 5.0} if database_url.startswith("sqlite") else {})
    except Exception as exc:  # missing driver, malformed DSN
        return [_check("database", FAIL, f"cannot create engine for DATABASE_URL: {type(exc).__name__}: {exc}")]

    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        tables = len(inspect(engine).get_table_names())
    except Exception as exc:
        engine.dispose()
        return [_check("database", FAIL, f"cannot reach the database: {type(exc).__name__}: {exc}")]
    engine.dispose()

    location = _relative_to_root(db_path) if db_path is not None else "configured server"
    detail = f"reachable; {tables} table(s) present [{database_url.split('://', 1)[0]} at {location}]"
    return [_check("database", OK if tables else WARNING, detail)]


def _auth_password_configured() -> bool:
    return bool((os.getenv("AUTH_ADMIN_PASSWORD") or "").strip())


def _user_count(engine_url: str) -> int | None:
    """Existing user rows, or None when the schema is not initialized yet."""
    from sqlalchemy import create_engine, text

    try:
        engine = create_engine(engine_url, future=True, connect_args={"timeout": 5.0} if engine_url.startswith("sqlite") else {})
    except Exception:
        return None
    try:
        with engine.connect() as connection:
            return int(connection.execute(text("SELECT COUNT(*) FROM users")).scalar_one())
    except Exception:
        return None
    finally:
        engine.dispose()


def _check_authentication() -> List[Dict[str, str]]:
    from persistence.database import resolve_database_url
    from services.access_control import auth_enabled

    if not auth_enabled():
        return [
            _check(
                "authentication",
                WARNING,
                "AUTH_ENABLED is false: single-user local mode, every session is an admin. "
                "The service must not be exposed beyond loopback in this mode.",
            )
        ]

    if _auth_password_configured():
        return [_check("authentication", OK, "AUTH_ENABLED is true and AUTH_ADMIN_PASSWORD is set")]

    existing = _user_count(resolve_database_url())
    if existing:
        return [
            _check(
                "authentication",
                OK,
                f"AUTH_ENABLED is true and {existing} user(s) already exist; "
                "AUTH_ADMIN_PASSWORD is only needed for first-start bootstrap",
            )
        ]
    return [
        _check(
            "authentication",
            FAIL,
            "AUTH_ENABLED is true but AUTH_ADMIN_PASSWORD is not set and no users exist; "
            "startup will fail closed",
        )
    ]


def _check_llm() -> List[Dict[str, str]]:
    key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY")
    if key:
        return [_check("llm", OK, "an API key is configured; AI interpretation is available")]
    return [
        _check(
            "llm",
            WARNING,
            "no OPENAI_API_KEY/LLM_API_KEY; the application runs with its deterministic fallback summary",
        )
    ]


def _check_imports() -> List[Dict[str, str]]:
    results: List[Dict[str, str]] = []
    for module in CRITICAL_MODULES:
        try:
            importlib.import_module(module)
        except Exception as exc:
            results.append(_check(f"import:{module}", FAIL, f"{type(exc).__name__}: {exc}"))
        else:
            results.append(_check(f"import:{module}", OK, "imported"))
    return results


def collect_readiness() -> Dict[str, Any]:
    """Run every readiness check and return a machine-readable payload."""
    checks: List[Dict[str, str]] = []
    checks.extend(_check_runtime_identity())
    checks.extend(_check_directories())
    checks.extend(_check_imports())
    checks.extend(_check_database())
    checks.extend(_check_authentication())
    checks.extend(_check_llm())

    failed = [check for check in checks if check["status"] == FAIL]
    warned = [check for check in checks if check["status"] == WARNING]
    return {
        "status": "not_ready" if failed else "ready",
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "app_root": str(APP_ROOT),
        "versions": _dist_versions(),
        "summary": {
            "total": len(checks),
            "ok": len(checks) - len(failed) - len(warned),
            "warning": len(warned),
            "fail": len(failed),
        },
        "checks": checks,
    }


def probe_liveness(host: str = "127.0.0.1", port: int | None = None, timeout: float = 5.0) -> Dict[str, Any]:
    """Ask the running Streamlit server whether it is serving.

    Streamlit serves ``/_stcore/health`` itself; this only performs the request
    so the container healthcheck needs no curl/wget.
    """
    resolved_port = port or int(os.getenv("STREAMLIT_SERVER_PORT", "8501"))
    url = f"http://{host}:{resolved_port}/_stcore/health"
    payload: Dict[str, Any] = {"status": "not_live", "url": url, "checked_at": datetime.now(timezone.utc).isoformat()}
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310 - fixed localhost probe
            body = response.read(256).decode("utf-8", "replace").strip()
            payload["status"] = "live" if response.status == 200 else "not_live"
            payload["http_status"] = response.status
            payload["body"] = body
    except urllib.error.HTTPError as exc:
        payload["http_status"] = exc.code
        payload["error"] = f"HTTP {exc.code}: {exc.reason}"
    except Exception as exc:
        payload["error"] = f"{type(exc).__name__}: {exc}"
    return payload


def _render(payload: Dict[str, Any]) -> str:
    lines = [f"status: {payload['status']}"]
    if "summary" in payload:
        summary = payload["summary"]
        lines.append(
            "checks: {total} total, {ok} ok, {warning} warning, {fail} fail".format(**summary)
        )
        lines.append(f"versions: python {payload['versions']['python']}, "
                     f"streamlit {payload['versions']['streamlit']}, "
                     f"pandas {payload['versions']['pandas']}, "
                     f"sqlalchemy {payload['versions']['sqlalchemy']}")
        lines.append(f"checked_at: {payload['checked_at']}")
        lines.append("")
        for check in payload["checks"]:
            if check["status"] == OK:
                continue
            lines.append(f"[{check['status'].upper()}] {check['name']}: {check['detail']}")
    else:
        lines.append(f"checked_at: {payload['checked_at']}")
        if payload.get("error"):
            lines.append(f"error: {payload['error']}")
    return "\n".join(lines)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="AI Data Analyst Agent readiness preflight and liveness probe.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="probe the running Streamlit server at /_stcore/health instead of running the preflight",
    )
    parser.add_argument("--json", action="store_true", help="emit the full JSON payload")
    parser.add_argument("--quiet", action="store_true", help="report readiness only through the exit code")
    parser.add_argument("--host", default="127.0.0.1", help="liveness probe host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="liveness probe port (default: STREAMLIT_SERVER_PORT or 8501)")
    args = parser.parse_args(argv)

    if args.live:
        payload = probe_liveness(host=args.host, port=args.port)
        ready = payload["status"] == "live"
    else:
        payload = collect_readiness()
        ready = payload["status"] == "ready"

    if args.json:
        print(json.dumps(payload, indent=2, default=str))
    elif not args.quiet:
        print(_render(payload))
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
