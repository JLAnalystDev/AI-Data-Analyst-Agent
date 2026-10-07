# Operations Guide

Operational contract for the AI Data Analyst Agent: installation, configuration,
startup, persistence, health, deployment, and CI.

Phase 23 established this document. Everything marked **VERIFIED** was executed
in this repository; everything else is labelled. Verification evidence lives in
`phase23/PHASE23_REPORT.md` and `phase23/*.log`.

**Phase 24 documentation audit.** Every claim in this document was re-checked
against the code and configuration on 2026-09-29. One correction was required
(§2, the module count behind the `plotly` removal). Everything else verified
exactly as written, including: all 8 environment-variable defaults, the
`gpt-4o-mini` fallback (`agent/llm_client.py:109`), the 8-character minimum
password (`services/access_control.py:39`), the 6-attempt / 300-second login
lockout (`services/access_control.py:40-41`), `max_workers=2`
(`services/job_manager.py:46`), the three rotating log files, the 22 readiness
check names and their warn/fail semantics, both `runs-on: ubuntu-latest` jobs,
the exact fail-closed error strings, the 6-row upload-limit table, every
`compileall` target, and both Streamlit port bindings.

---

## 1. Runtime prerequisites

| Item | Requirement | Evidence |
| --- | --- | --- |
| Python | CPython **3.14.5** is the only verified interpreter | VERIFIED — baseline and post-change suites both ran on 3.14.5 |
| OS | Windows 11 (10.0.26200) verified; Linux assumed only by CI | VERIFIED on Windows; CI exercises `ubuntu-latest` |
| Package manager | `pip` (standard `venv` layout, no conda/poetry) | VERIFIED |
| Docker | **Not installed in the development environment** | Dockerfile is CONFIGURED BUT NOT EXECUTED |
| Git | Client 2.50.0 available; **the repository is not a git working tree** | No `git init` was run (see §10) |

No other Python version is claimed as supported. CI pins `3.14` and must prove a
new version green before the documentation is changed.

---

## 2. Installation

Open ranges (normal use):

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Exact reproduction of the verified environment:

```bash
python -m pip install -r requirements-verified.txt
```

Both paths were executed from a clean virtual environment in Phase 23 (§8 of the
Phase 23 report). The open-range install resolved to *newer* releases than the
verified set (notably `openai 3.20.0` vs `3.7.0` and `streamlit 1.64.0` vs
`1.63.0`) and still passed 376 tests, which is why both files exist.

`plotly` was removed from `requirements.txt` in Phase 23: a search of the 94
project `.py` files that existed before Phase 23 found zero references, and a
re-run of that search during the Phase 24 audit across all **98** project `.py`
files in the tree today still finds zero *application* references — the only
occurrences of the string are inside the test that asserts its absence
(`tests/test_phase23_operations.py`). It is no longer installed. If a future
feature needs it, add it back explicitly.

PostgreSQL is **not** installed by default. `psycopg[binary]` stays commented out
because no PostgreSQL code path is exercised by the current architecture (§5).

---

## 3. Configuration

`.env.example` is the variable reference. **The application does not read a
`.env` file** — there is no dotenv loader in the codebase, and `start_local.ps1`
does not source one either. Export variables in the shell, the service manager,
or the container environment. Copying `.env.example` to `.env` changes nothing.

### Application variables (read by project code)

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | `sqlite:///data/analysis_history.db` | SQLAlchemy DSN. A relative SQLite path resolves against the **process working directory**. PostgreSQL form: `postgresql+psycopg://user:pass@host/db` (requires `psycopg`). |
| `DATASET_STORAGE_DIR` | `data/raw` | Root for persisted raw dataset objects. Metadata lives in the database. |
| `DATASET_RETENTION_DAYS` | `30` | Raw-object retention window. `0` keeps objects forever. Enforced once at application start. |
| `AUTH_ENABLED` | `false` | `true` enables the login gate with per-user and per-tenant isolation. |
| `AUTH_ADMIN_USERNAME` | `admin` | Username for the first-start bootstrap administrator. |
| `AUTH_ADMIN_PASSWORD` | *(unset)* | **Required** on first start with `AUTH_ENABLED=true`; minimum 8 characters. Startup fails closed without it. |
| `OPENAI_API_KEY` / `LLM_API_KEY` | *(unset)* | Optional. Without a key the app uses its deterministic fallback summary. |
| `OPENAI_MODEL` / `LLM_MODEL` | `gpt-4o-mini` | Model identifier for AI interpretation. |

### Streamlit variables (read by Streamlit itself)

| Variable | Local script | Container | Note |
| --- | --- | --- | --- |
| `STREAMLIT_SERVER_HEADLESS` | `true` | `true` | No browser is opened. |
| `STREAMLIT_SERVER_ADDRESS` | `127.0.0.1` | `0.0.0.0` | See the exposure warning below. |
| `STREAMLIT_SERVER_PORT` | `8502` | `8501` | Ports differ by design; both are documented in §4. |
| `STREAMLIT_BROWSER_GATHER_USAGE_STATS` | — | `false` | Disabled in the image. |
| `STREAMLIT_SERVER_FILE_WATCHER_TYPE` | — | `none` | Avoids inotify exhaustion in containers. |

### Exposure warning

With `AUTH_ENABLED=false` **every session is an admin**: there is no login and no
tenant isolation. `start_local.ps1` binds `127.0.0.1` for exactly this reason.
Never publish that mode on a routable address. The container image binds
`0.0.0.0`; before publishing it, set `AUTH_ENABLED=true` and a strong
`AUTH_ADMIN_PASSWORD`, and terminate TLS in front of it.

---

## 4. Running the application

```bash
# Windows helper: installs dependencies, then binds 127.0.0.1:8502
powershell -ExecutionPolicy Bypass -File start_local.ps1
# or
start_local.bat

# Direct invocation (run from the repository root)
python -m streamlit run app.py --server.headless true --server.port 8501
```

`python -m streamlit` is the canonical invocation used by the container, CI, and
Phase 23 verification. The `streamlit` console-script shim behaved unreliably in
the development shell, so a single invocation path is used everywhere.

| Path | Port | Binding |
| --- | --- | --- |
| `start_local.ps1` / `.bat` | 8502 | `127.0.0.1` |
| `python -m streamlit run app.py` | 8501 | `localhost` |
| Container image | 8501 | `0.0.0.0` |

**Working directory matters.** Several paths resolve against the process CWD:
the default SQLite path, `DATASET_STORAGE_DIR`, and `reports/output`. Always
start the app from the repository root (`WORKDIR /app` in the image). The
readiness preflight warns when the CWD is not the application root.

### Startup sequence (what happens before the UI renders)

1. `configure_logging()` — creates `logs/` and attaches three rotating handlers.
2. `PersistenceService()` — resolves the database, runs `create_all()`, and the
   additive ownership-column migration.
3. `enforce_retention(...)` — deletes lapsed raw dataset objects and metadata.
4. `JobManager(max_workers=2)` — starts the in-process thread pool.
5. `OpenAIAnalysisClient(...)` — no network call; the key is only read.
6. `AccessControl(...)` — with `AUTH_ENABLED=true` and no users, the bootstrap
   administrator is created or startup raises.

Steps 2–4 mean importing `app.py` is **not** side-effect free. That is why the
health check deliberately never imports it.

---

## 5. Persistence

* **SQLite (default):** one file at `data/analysis_history.db`. Back up by
  copying the file while the app is stopped. `create_all()` creates missing
  tables; `_migrate_ownership_columns()` adds `created_by` / `tenant_id` to
  pre-tenancy databases in place.
* **PostgreSQL (optional):** set `DATABASE_URL` to a `postgresql+psycopg://` DSN
  **and** install the driver, which is intentionally not a default dependency:
  `python -m pip install "psycopg[binary]>=3.3.0"`. No PostgreSQL path is covered
  by the test suite; verify connectivity with `python healthcheck.py` after
  switching.
* **Object storage:** raw dataset bytes under `DATASET_STORAGE_DIR` (default
  `data/raw/<dataset_id>/dataset.csv`). Metadata stays in the database.
* **Report artifacts:** `reports/output/*.html` and `*.pdf`. Stored paths are
  re-resolved under that root, so a tampered stored path cannot escape it.

### Persistent state that must be backed up

| Path | Contents | Loss impact |
| --- | --- | --- |
| `data/analysis_history.db` | Projects, datasets, runs, reports, jobs, users, tenants | Total metadata loss |
| `data/raw/` | Raw dataset objects | Datasets can no longer be re-analysed |
| `reports/output/` | Generated reports | Generated artifacts lost; records remain |
| `logs/` | `app.log`, `analysis.log`, `error.log` | Diagnostics lost |

---

## 6. Authentication and tenancy

`AUTH_ENABLED=false` is single-user local mode with an implicit local admin.
`AUTH_ENABLED=true` requires `AUTH_ADMIN_PASSWORD` on first start, enables the
login gate, and isolates data by `tenant_id` and `created_by`. Repeated failed
logins are rate limited and locked out in-process (6 attempts / 300 s), so the
counter resets when the process restarts.

---

## 7. Asynchronous jobs

`services/job_manager.py` runs analysis jobs on a `ThreadPoolExecutor` with
`max_workers=2` and persists status to the `jobs` table. Durable rows hold
compact JSON-safe metadata; the rich result object (which may contain a pandas
DataFrame) is **in-memory only**. After a restart, a job row survives but its
result must be reloaded. Do not scale this deployment horizontally: there is no
cross-process job coordination, and no Redis/Celery/RQ layer exists by design.

---

## 8. Health and readiness

Two distinct checks, deliberately not merged.

### Liveness — is the server serving?

```bash
python healthcheck.py --live          # human readable
python healthcheck.py --live --json   # machine readable
python healthcheck.py --live --quiet  # exit code only
```

Streamlit serves `/_stcore/health` itself; `healthcheck.py --live` performs the
request with CPython only (no curl/wget needed). It reads
`STREAMLIT_SERVER_PORT` (default 8501) and exits `0` when live, `1` otherwise.

### Readiness — is the deployment configured well enough to start?

```bash
python healthcheck.py
```

22 checks across runtime identity, writable directories, the import surface of
every application layer, database reachability, authentication bootstrap state,
and LLM configuration. Exit `0` ready, `1` not ready. It creates nothing, reads
no secret value, and runs no analytics.

Current result on a healthy local deployment: `status: ready`, 22 checks, 0 fail,
2 warning (auth disabled, no LLM key — both are informational for local use).

Use readiness as a container **startup gate** and before a release, for example:

```bash
python healthcheck.py || exit 1
```

| Check | Behaviour |
| --- | --- |
| `working_directory` | Warns when the CWD is not the application root |
| `directory:*` | Warns when a runtime directory is missing (the app creates it), fails when it is not writable |
| `import:*` | Fails on any application-layer import error |
| `database` | Warns when a SQLite file does not exist yet, fails when unreachable or corrupt |
| `authentication` | Fails when `AUTH_ENABLED=true`, no `AUTH_ADMIN_PASSWORD`, and no users exist |
| `llm` | Warns when no API key is configured (deterministic fallback) |

**Known limitation:** there is no readiness signal inside the running server.
Streamlit's health route reports process liveness only; it does not reflect
database or storage state. A true in-process readiness endpoint would require
architectural change to the Streamlit server, which is outside Phase 23.

---

## 9. Container deployment

**CONFIGURED BUT NOT EXECUTED — no Docker daemon exists in this environment.
`docker build` and `docker run` were never run.**

```bash
docker build -t ai-data-analyst:phase23 .

docker run --rm -p 8501:8501 \
  -e AUTH_ENABLED=true \
  -e AUTH_ADMIN_PASSWORD='<strong-password>' \
  -v analyst-data:/app/data \
  -v analyst-reports:/app/reports/output \
  -v analyst-logs:/app/logs \
  ai-data-analyst:phase23
```

Image properties: `python:3.14-slim-bookworm`, non-root user `analyst`
(uid 10001), dependencies installed from `requirements-verified.txt` followed by
`pip check`, `EXPOSE 8501`, `HEALTHCHECK` calling `healthcheck.py --live`, exec
form `CMD ["python", "-m", "streamlit", "run", "app.py"]`. `.dockerignore`
excludes `.env`, `.venv/`, `tests/`, `benchmarks/`, and runtime state, so no
secret or local virtualenv can enter the build context.

Verification that *was* performed without Docker: the exact CMD, environment,
working directory, and non-Docker code paths were executed locally, and
`healthcheck.py` was validated in both modes. What remains unverified is the
image build itself (base-image availability, wheel availability for the pinned
set on `linux/amd64`, layer permissions, and container start-up).

Limitations by design: single container, single process, no reverse proxy, no
TLS termination, no horizontal scaling (see §7), and SQLite storage only unless
`DATABASE_URL` is changed.

---

## 10. CI

**CI CONFIGURATION VALIDATED LOCALLY — the workflow has not been executed by
GitHub Actions, because this repository is not a git remote.**

Workflow: `.github/workflows/ci.yml`

| Item | Value |
| --- | --- |
| Triggers | `push` to `main`/`master`, `pull_request`, `workflow_dispatch` |
| Permissions | `contents: read` only |
| Concurrency | Grouped per ref; superseded runs are cancelled |
| `test` job | ubuntu-latest, Python 3.14, pip cache, `pip install -r requirements.txt`, `pip check`, `compileall`, readiness preflight, full `python -m pytest -q` with `--junitxml`, artifact upload `if: always()` |
| `smoke` job | Boots `python -m streamlit run app.py`, polls `healthcheck.py --live` up to 60 s, fails the job on timeout with the application log attached |

No test filtering, no `continue-on-error`, and no `|| true` in the test step
exists anywhere in the workflow; these properties are enforced by
`tests/test_phase23_operations.py` so they cannot silently regress.

Locally reproducing what CI runs:

```bash
python -m pip install -r requirements.txt
python -m pip check
python -m compileall -q app.py history.py healthcheck.py agent analyzer auth domain logs persistence reports services ui tests benchmarks
python healthcheck.py
python -m pytest -q
```

### Git policy

The repository has no Git working tree and Phase 23 did not create one. GitHub
Actions configuration does not require a local repository, and inventing history
would be dishonest. `git init` remains a decision for the owner.

---

## 11. Upload limits (do not change)

Enforced by `DatasetSafetyConfig` in `analyzer/loader.py`:

| Limit | Value |
| --- | --- |
| File size | 50 MB |
| Rows | 200,000 |
| Columns | 200 |
| Cells | 5,000,000 |
| String length | 100,000 characters |
| Cardinality | 100,000 distinct values |

These are product safety limits. The 10M-row benchmark datasets bypass them by
loading files directly, and that does **not** mean production accepts them.

---

## 12. Known operational limitations

1. **No readiness signal inside the server** — see §8.
2. **Container image is unbuilt and untested** — see §9.
3. **CI has never executed on a runner** — see §10.
4. **`.env` is not auto-loaded** — configuration must be exported.
5. **Working-directory dependence** — the report generator writes to the
   CWD-relative `reports/output` while `app.py` re-resolves the returned paths
   against the application directory. Supported startup paths all use the
   repository root, so this is currently unreachable, but running the app from
   another directory would write reports to the wrong tree. Phase 23 documented
   the requirement instead of changing report behaviour.
6. **Job results are in-memory** — see §7.
7. **SQLite is the only tested database** — see §5.
8. **Login lockout state is per process** — see §6.
9. **Single Python version is verified** — see §1.

---

## 13. Troubleshooting

| Symptom | Likely cause | Action |
| --- | --- | --- |
| App starts on the wrong port | `start_local.ps1` uses 8502, everything else 8501 | Use the documented URL for the path you started |
| Reports missing or generated in the wrong tree | Process CWD is not the repository root | Start from the repository root; `python healthcheck.py` warns about this |
| `RuntimeError: AUTH_ADMIN_PASSWORD is not configured` | `AUTH_ENABLED=true` with no bootstrap password | Set `AUTH_ADMIN_PASSWORD` (min 8 chars) and restart |
| `PDF generation failed: reportlab is not installed` | Report dependency missing | `python -m pip install -r requirements.txt` |
| Inferential analytics raise a dependency error | SciPy missing | `python -m pip install "scipy>=1.11.0"` |
| AI insights are generic text | No API key configured | Set `OPENAI_API_KEY`; otherwise the deterministic fallback is used |
| `ModuleNotFoundError` when running `pytest` directly | CWD not on `sys.path` | Use `python -m pytest`, or rely on `pythonpath = ["."]` in `pyproject.toml` |
| Container exits immediately | Missing writable volume for `data/` | Mount the documented volumes and check the container log |
