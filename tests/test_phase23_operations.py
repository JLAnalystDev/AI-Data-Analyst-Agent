"""Phase 23 tests: operational readiness preflight and deployment configuration.

These tests guard the deployment surface that Phase 23 introduced. They are
deliberately cheap: no analytics run, no network access beyond a closed local
port, no Streamlit server, and no reliance on a Docker daemon (none is available
in this environment, which is recorded in phase23/PHASE23_REPORT.md).
"""

from __future__ import annotations

import json
import socket
import tomllib
from pathlib import Path

import pytest

import healthcheck

REPO_ROOT = Path(__file__).resolve().parent.parent
REQUIREMENTS = REPO_ROOT / "requirements.txt"
REQUIREMENTS_VERIFIED = REPO_ROOT / "requirements-verified.txt"
PYPROJECT = REPO_ROOT / "pyproject.toml"
ENV_EXAMPLE = REPO_ROOT / ".env.example"
DOCKERFILE = REPO_ROOT / "Dockerfile"
DOCKERIGNORE = REPO_ROOT / ".dockerignore"
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"

#: Environment variables read by project code (not by Streamlit itself).
PROJECT_ENV_VARS = {
    "OPENAI_API_KEY",
    "LLM_API_KEY",
    "OPENAI_MODEL",
    "LLM_MODEL",
    "DATABASE_URL",
    "DATASET_STORAGE_DIR",
    "DATASET_RETENTION_DAYS",
    "AUTH_ENABLED",
    "AUTH_ADMIN_USERNAME",
    "AUTH_ADMIN_PASSWORD",
}


def _clean_env(monkeypatch: pytest.MonkeyPatch, database_url: str) -> None:
    """Isolate the readiness preflight from the developer's own environment."""
    for name in PROJECT_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DATABASE_URL", database_url)


def _check(payload: dict, name: str) -> dict:
    for entry in payload["checks"]:
        if entry["name"] == name:
            return entry
    raise AssertionError(f"check {name!r} missing from payload: {[c['name'] for c in payload['checks']]}")


def _closed_local_port() -> int:
    """Return a port that was bound and released, so nothing is listening."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _code_lines(path: Path) -> list[str]:
    """Non-blank, non-comment lines of a config file.

    Documentation comments legitimately mention the very patterns the tests
    forbid (for example the Dockerfile's ``-e AUTH_ADMIN_PASSWORD=...`` run
    example), so assertions about configuration content must ignore them.
    """
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            lines.append(stripped)
    return lines


def _prose(path: Path) -> str:
    """Comment markers stripped and whitespace collapsed, for documentation checks."""
    lines = [line.lstrip("#").strip() for line in path.read_text(encoding="utf-8").splitlines()]
    return " ".join(part for part in lines if part)


def _step_block(path: Path, step_name: str) -> str:
    """The raw text of one workflow step, so assertions can be step-scoped."""
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next(index for index, line in enumerate(lines) if line.strip() == f"- name: {step_name}")
    end = next(
        (index for index in range(start + 1, len(lines)) if lines[index].strip().startswith("- name:")),
        len(lines),
    )
    return "\n".join(lines[start:end])


# --- readiness preflight ----------------------------------------------------


def test_readiness_reports_ready_for_a_valid_local_deployment(monkeypatch, tmp_path):
    _clean_env(monkeypatch, f"sqlite:///{tmp_path / 'absent.db'}")

    payload = healthcheck.collect_readiness()

    assert payload["status"] == "ready"
    assert payload["summary"]["fail"] == 0
    assert payload["versions"]["python"]
    assert _check(payload, "database")["status"] == "warning"
    assert "does not exist yet" in _check(payload, "database")["detail"]


def test_readiness_covers_the_full_check_surface(monkeypatch, tmp_path):
    _clean_env(monkeypatch, f"sqlite:///{tmp_path / 'absent.db'}")

    payload = healthcheck.collect_readiness()
    names = {entry["name"] for entry in payload["checks"]}

    for module in healthcheck.CRITICAL_MODULES:
        assert f"import:{module}" in names
    for relative, _purpose in healthcheck.REQUIRED_DIRECTORIES:
        assert f"directory:{relative}" in names
    assert {"working_directory", "database", "authentication", "llm"} <= names
    assert all(entry["status"] in {"ok", "warning", "fail"} for entry in payload["checks"])


def test_readiness_fails_closed_when_auth_is_enabled_without_a_bootstrap_password(monkeypatch, tmp_path):
    _clean_env(monkeypatch, f"sqlite:///{tmp_path / 'absent.db'}")
    monkeypatch.setenv("AUTH_ENABLED", "true")

    payload = healthcheck.collect_readiness()

    assert payload["status"] == "not_ready"
    assert payload["summary"]["fail"] == 1
    assert _check(payload, "authentication")["status"] == "fail"
    assert "fail closed" in _check(payload, "authentication")["detail"]


def test_readiness_accepts_auth_when_a_strong_bootstrap_password_is_configured(monkeypatch, tmp_path):
    _clean_env(monkeypatch, f"sqlite:///{tmp_path / 'absent.db'}")
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("AUTH_ADMIN_PASSWORD", "a-sufficiently-long-password")

    payload = healthcheck.collect_readiness()

    assert _check(payload, "authentication")["status"] == "ok"
    assert payload["status"] == "ready"


def test_readiness_accepts_auth_when_users_already_exist(monkeypatch, tmp_path):
    from sqlalchemy import create_engine, text

    database_path = tmp_path / "existing.db"
    engine = create_engine(f"sqlite:///{database_path}", future=True)
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE users (user_id TEXT PRIMARY KEY)"))
        connection.execute(text("INSERT INTO users (user_id) VALUES ('seeded')"))
    engine.dispose()

    _clean_env(monkeypatch, f"sqlite:///{database_path}")
    monkeypatch.setenv("AUTH_ENABLED", "true")

    payload = healthcheck.collect_readiness()

    assert _check(payload, "authentication")["status"] == "ok"
    assert "1 user(s) already exist" in _check(payload, "authentication")["detail"]
    assert _check(payload, "database")["status"] == "ok"


def test_readiness_reports_an_unreachable_database_as_a_failure(monkeypatch, tmp_path):
    _clean_env(monkeypatch, f"sqlite:///{tmp_path / 'corrupt.db'}")
    (tmp_path / "corrupt.db").write_bytes(b"this is not a sqlite database")

    payload = healthcheck.collect_readiness()

    assert payload["status"] == "not_ready"
    assert _check(payload, "database")["status"] == "fail"


def test_readiness_never_echoes_secret_values(monkeypatch, tmp_path):
    sentinel = "super-secret-admin-password-value"
    _clean_env(monkeypatch, f"sqlite:///{tmp_path / 'absent.db'}")
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("AUTH_ADMIN_PASSWORD", sentinel)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-do-not-log-me")

    payload = healthcheck.collect_readiness()
    rendered = json.dumps(payload)

    assert sentinel not in rendered
    assert "sk-do-not-log-me" not in rendered


def test_readiness_is_side_effect_free(monkeypatch, tmp_path):
    """The preflight must not create the database it inspects."""
    database_path = tmp_path / "untouched.db"
    _clean_env(monkeypatch, f"sqlite:///{database_path}")

    healthcheck.collect_readiness()

    assert not database_path.exists()


def test_authentication_warning_names_the_loopback_risk(monkeypatch, tmp_path):
    _clean_env(monkeypatch, f"sqlite:///{tmp_path / 'absent.db'}")

    payload = healthcheck.collect_readiness()
    detail = _check(payload, "authentication")["detail"]

    assert _check(payload, "authentication")["status"] == "warning"
    assert "loopback" in detail


# --- liveness probe ---------------------------------------------------------


def test_liveness_probe_reports_not_live_when_nothing_is_serving():
    payload = healthcheck.probe_liveness(port=_closed_local_port(), timeout=2.0)

    assert payload["status"] == "not_live"
    assert payload["error"]


def test_liveness_probe_uses_the_streamlit_health_route(monkeypatch):
    monkeypatch.delenv("STREAMLIT_SERVER_PORT", raising=False)
    monkeypatch.setenv("STREAMLIT_SERVER_PORT", "9123")

    payload = healthcheck.probe_liveness(port=None, timeout=1.0)

    assert payload["url"] == "http://127.0.0.1:9123/_stcore/health"


# --- command line contract --------------------------------------------------


def test_cli_exit_code_zero_when_ready(monkeypatch, tmp_path, capsys):
    _clean_env(monkeypatch, f"sqlite:///{tmp_path / 'absent.db'}")

    assert healthcheck.main(["--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ready"


def test_cli_exit_code_one_when_not_ready(monkeypatch, tmp_path, capsys):
    _clean_env(monkeypatch, f"sqlite:///{tmp_path / 'absent.db'}")
    monkeypatch.setenv("AUTH_ENABLED", "true")

    assert healthcheck.main([]) == 1
    assert "not_ready" in capsys.readouterr().out


def test_cli_quiet_mode_prints_nothing(monkeypatch, tmp_path, capsys):
    _clean_env(monkeypatch, f"sqlite:///{tmp_path / 'absent.db'}")

    assert healthcheck.main(["--quiet"]) == 0
    assert capsys.readouterr().out == ""


# --- project configuration --------------------------------------------------


def test_pyproject_configures_pytest_discovery_and_import_path():
    config = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))

    pytest_options = config["tool"]["pytest"]["ini_options"]
    assert pytest_options["pythonpath"] == ["."]
    assert pytest_options["testpaths"] == ["tests"]
    assert "--strict-config" in pytest_options["addopts"]


def test_pyproject_deliberately_declares_no_packaging_metadata():
    """The app is not a distributable package; [project] would duplicate
    requirements.txt and assert an unverified requires-python range."""
    config = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))

    assert "project" not in config
    assert "build-system" not in config


def test_requirements_declare_each_dependency_once():
    entries = [
        line.strip()
        for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]

    names = [entry.split(">=")[0].strip().lower() for entry in entries]

    assert len(names) == len(set(names))
    assert all(">=" in entry for entry in entries)


def test_requirements_exclude_the_unused_plotly_dependency():
    """plotly was removed in Phase 23: 0 references across 94 project files."""
    assert not any("plotly" in line for line in _code_lines(REQUIREMENTS))


def test_requirements_verified_pins_every_direct_dependency():
    declared = {
        line.split(">=")[0].strip().lower()
        for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    pinned = {
        line.split("==")[0].strip().lower()
        for line in REQUIREMENTS_VERIFIED.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }

    assert declared == pinned


def test_postgresql_driver_stays_optional():
    requirements = REQUIREMENTS.read_text(encoding="utf-8").lower()

    assert "psycopg" in requirements
    assert not any(
        line.strip().startswith("psycopg")
        for line in requirements.splitlines()
    )


# --- environment documentation ----------------------------------------------


def test_env_example_documents_every_variable_the_code_reads():
    documented = {
        line.split("=", 1)[0].strip()
        for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines()
        if "=" in line and not line.strip().startswith("#")
    }

    assert PROJECT_ENV_VARS <= documented


def test_env_example_drops_the_unused_llm_base_url_variable():
    assert "LLM_BASE_URL" not in ENV_EXAMPLE.read_text(encoding="utf-8")


def test_env_example_states_that_dotenv_is_not_loaded():
    assert "does not read a .env file" in _prose(ENV_EXAMPLE)


def test_env_example_never_contains_a_credential():
    text = ENV_EXAMPLE.read_text(encoding="utf-8")

    assert "AUTH_ADMIN_PASSWORD=\n" in text
    assert "sk-" not in text


# --- deployment configuration -----------------------------------------------


def test_dockerfile_is_production_shaped():
    code = "\n".join(_code_lines(DOCKERFILE))

    assert code.startswith("FROM python:3.14-slim")
    assert "EXPOSE 8501" in code
    assert "USER analyst" in code
    assert "HEALTHCHECK" in code
    assert 'CMD ["python", "-m", "streamlit", "run", "app.py"]' in code
    assert "python -m pip check" in code


def test_dockerfile_embeds_no_secret_and_no_local_venv():
    """Only executable instructions matter; the run example lives in a comment."""
    code = "\n".join(_code_lines(DOCKERFILE))

    assert "AUTH_ADMIN_PASSWORD" not in code
    assert "OPENAI_API_KEY" not in code
    assert "COPY .venv" not in code
    assert "COPY .env" not in code


def test_dockerignore_excludes_secrets_and_build_noise():
    lines = {
        line.strip()
        for line in DOCKERIGNORE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }

    assert {".env", ".venv/", "__pycache__/", "tests/", "benchmarks/"} <= lines


def test_dockerfile_precreates_the_documented_writable_paths():
    code = "\n".join(_code_lines(DOCKERFILE))

    for path in ("/app/data/raw", "/app/reports/output", "/app/logs"):
        assert path in code


# --- CI configuration -------------------------------------------------------


def test_ci_workflow_exists_and_targets_the_verified_python():
    code = "\n".join(_code_lines(CI_WORKFLOW))

    assert "python-version: ['3.14']" in code
    assert "actions/checkout@v4" in code
    assert "actions/setup-python@v5" in code
    assert "python -m pip install -r requirements.txt" in code


def test_ci_workflow_runs_the_full_suite_without_suppressing_failures():
    code = "\n".join(_code_lines(CI_WORKFLOW))
    test_step = _step_block(CI_WORKFLOW, "Run test suite")

    assert "python -m pytest -q" in code
    assert "continue-on-error" not in code
    assert "--ignore" not in code
    assert " -k " not in code
    # Cleanup steps may legitimately tolerate failure; the test step may not.
    assert "|| true" not in test_step
    assert "set -o pipefail" in test_step


def test_ci_workflow_validates_dependencies_and_readiness():
    code = "\n".join(_code_lines(CI_WORKFLOW))

    assert "python -m pip check" in code
    assert "python -m compileall" in code
    assert "python healthcheck.py" in code
    assert "python healthcheck.py --live --quiet" in code


def test_ci_workflow_uploads_artifacts_and_limits_token_permissions():
    code = "\n".join(_code_lines(CI_WORKFLOW))

    assert "actions/upload-artifact@v4" in code
    assert "if: always()" in code
    assert "contents: read" in code
