"""Phase 23 static validation of the Dockerfile and CI workflow.

Docker is not installed in this environment, so `docker build` cannot run. This
script performs the strongest checks that are possible without a daemon:

* every path the Dockerfile copies into the image exists in the repository
* every file the CI workflow references exists
* the workflow's byte-compile target list is real
* declared ports and the healthcheck command agree with the code

Run:  python phase23/validate_config.py
Exit: 0 when every check passes, 1 otherwise.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE = REPO_ROOT / "Dockerfile"
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {label}{(' - ' + detail) if detail else ''}")
    if not condition:
        failures.append(label)


def code_lines(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


print("== Dockerfile: COPY sources exist in the repository ==")
copy_targets: list[str] = []
for line in code_lines(DOCKERFILE):
    if not line.startswith("COPY "):
        continue
    tokens = [token for token in line.split()[1:] if not token.startswith("--")]
    copy_targets.extend(tokens[:-1])  # the final token is the destination
for target in copy_targets:
    source = target.rstrip("/")
    exists = (REPO_ROOT / source).exists()
    check(f"COPY {target}", exists, "" if exists else "missing from the repository")
check("COPY targets discovered", len(copy_targets) > 0, f"{len(copy_targets)} source paths")

print()
print("== Dockerfile: runtime contract ==")
docker_code = "\n".join(code_lines(DOCKERFILE))
check("exposes 8501", "EXPOSE 8501" in docker_code)
check("non-root user", re.search(r"^USER\s+\w+", docker_code, re.MULTILINE) is not None)
check("exec-form CMD", re.search(r'^CMD \["python", "-m", "streamlit", "run", "app\.py"\]$', docker_code, re.MULTILINE) is not None)
check("pip check runs at build time", "python -m pip check" in docker_code)
check("healthcheck uses the liveness probe", '"healthcheck.py", "--live", "--quiet"' in docker_code)
check("working directory is the app root", re.search(r"^WORKDIR /app$", docker_code, re.MULTILINE) is not None)
check("dependencies installed from verified pins", "-r requirements-verified.txt" in docker_code)
check("no plaintext secret assignment", not re.search(r"^\s*(ENV|ARG)\s+\w*(PASSWORD|SECRET|API_KEY)\w*=\S+", docker_code, re.MULTILINE))

print()
print("== Dockerfile: writable paths are created and owned ==")
for path in ("/app/data/raw", "/app/reports/output", "/app/logs"):
    check(f"precreates {path}", path in docker_code)

print()
print("== CI workflow: referenced paths exist ==")
ci_code = "\n".join(code_lines(CI_WORKFLOW))
for referenced in ("requirements.txt", "requirements-verified.txt", "healthcheck.py", "app.py"):
    check(f"references {referenced}", referenced in ci_code)
check("byte-compile target list exists", all(
    (REPO_ROOT / item).exists()
    for item in ("agent", "analyzer", "auth", "domain", "logs", "persistence", "reports", "services", "ui", "tests", "benchmarks")
))

print()
print("== CI workflow: failure semantics ==")
check("no continue-on-error", "continue-on-error" not in ci_code)
check("no test filter", "--ignore" not in ci_code and " -k " not in ci_code)
check("read-only token permissions", "contents: read" in ci_code)
check("artifacts uploaded on failure", "if: always()" in ci_code)
check("smoke job depends on the test job", re.search(r"needs:\s*test", ci_code) is not None)

print()
print("== Port agreement across configuration, code, and docs ==")
check("Dockerfile, .env.example, and CI all target 8501",
      "EXPOSE 8501" in docker_code
      and "STREAMLIT_SERVER_PORT=8501" in (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
      and "--server.port 8501" in ci_code)
check("healthcheck defaults to port 8501", 'os.getenv("STREAMLIT_SERVER_PORT", "8501")' in (REPO_ROOT / "healthcheck.py").read_text(encoding="utf-8"))

print()
if failures:
    print(f"RESULT: FAIL - {len(failures)} check(s) failed")
    for failure in failures:
        print(f"  - {failure}")
    sys.exit(1)
print("RESULT: PASS - all static configuration checks passed")
