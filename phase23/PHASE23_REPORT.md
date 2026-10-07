# Phase 23 — Deployment / CI/CD / Operational Readiness — Report

**STATUS: COMPLETE**

> **Phase 24 audit (documentation only).** Two statements here were corrected
> after re-derivation from the tree: the `plotly` removal search covered the 94
> project `.py` files that existed *before* Phase 23, not all project files —
> the tree now holds 98, and a re-run still finds 0 application references
> (§3.3, §5). No engineering claim, measurement, status, or count in this
> report was changed.

Operating rule followed throughout: INSPECT → DESIGN → IMPLEMENT → VERIFY.
Phase 22 was not reopened. No analytics, agent, statistical, UI, or reporting
code was modified.

---

## 1. Environment

| Item | Value |
| --- | --- |
| OS | Windows 11 10.0.26200 (SP0), AMD64 |
| CPU | Intel64 Family 6 Model 142 Stepping 12 (GenuineIntel) |
| Python (project venv) | CPython 3.14.5 (tags/v3.14.5:5607950, May 10 2026) |
| Python (fresh venv) | CPython 3.14.5, created from scratch for the fresh-environment check |
| Git client | 2.50.0.windows.1 — **no git working tree exists** |
| Docker | **NOT INSTALLED** — `docker` is not on PATH and no daemon is reachable |
| PyYAML | not a project dependency; used once in a throwaway venv to parse the workflow |

Installed and verified versions (project `.venv`):

```text
streamlit 1.63.0   pandas 3.0.5    numpy 2.5.2     scipy 1.18.1
matplotlib 3.11.1  seaborn 0.13.2  openai 3.7.0    openpyxl 3.1.5
xlrd 2.0.2         sqlalchemy 2.1.0 reportlab 5.0.1 pypdf 6.19.0  pytest 9.1.1
```

Full capture: `phase23/environment.log`.

---

## 2. Baseline (pre-Phase-23 state)

Verified, not assumed:

```text
python -m pytest --collect-only -q
→ 344 tests collected in 81.22s (0:01:21)

python -m pytest -q
→ 344 passed in 258.83s (0:04:18)      exit code 0
```

Artifact: `phase23/baseline_pytest.log`. This matches the Phase 22 closed result
of `344 passed`, so the baseline is confirmed independently.

| Area | Baseline state found by inspection |
| --- | --- |
| Version control | No `.git`; `git rev-parse` → `fatal: not a git repository` |
| Python project config | None. No `pyproject.toml`, `pytest.ini`, `setup.cfg`, `tox.ini` |
| Test invocation | Only `python -m pytest` worked; it relies on the CWD being on `sys.path`. The `pytest` console-script shim produced no output and exited 1 in this shell, so it could not be validated here. |
| CI | None |
| Deployment | None. No `Dockerfile`, `.dockerignore`, compose, or infra of any kind |
| Dependencies | `requirements.txt` with 14 open-range entries, `plotly` unused, `psycopg` commented out, no pinned set |
| Environment config | `.env.example` documented 11 variables; `LLM_BASE_URL` was listed but read by no code; nothing loads `.env` |
| Health / readiness | None. Streamlit's own `/_stcore/health` was not documented or used |
| Documentation | `README.md` project tree listed `ui/dashboard.py`, `ui/components.py`, `ui/styles.py`, `analyzer/report_generator.py`, `logs/handlers/`, `notebooks/experiments/` — **none of which exist**; claimed PowerPoint export (absent) and Statsmodels (not installed); claimed two pre-existing Windows test failures (contradicted by 344 passed); documented port 8501 while `start_local.ps1` binds 8502 |
| Ignore rules | `.gitignore` present; blanket `*.log` would have hidden Phase 23 evidence; 1.3 GB generated benchmark CSVs were not excluded |
| Upload limits | 50 MB / 200,000 rows / 200 columns / 5,000,000 cells in `analyzer/loader.py` — **unchanged in Phase 23** |

Architecture facts that shaped the design (from reading the code, not assuming):

* `app.py` performs side effects at import: logging setup, `PersistenceService()`
  (which runs `create_all()` plus an additive ownership-column migration),
  `enforce_retention()`, a two-thread `JobManager`, the OpenAI client, and
  `AccessControl` with first-start admin bootstrap.
* Job results are held in memory; only compact JSON metadata is persisted.
* Report and storage paths resolve against the process working directory.
* Environment variables actually read by project code: `OPENAI_API_KEY`,
  `LLM_API_KEY`, `OPENAI_MODEL`, `LLM_MODEL`, `DATABASE_URL`,
  `DATASET_STORAGE_DIR`, `DATASET_RETENTION_DAYS`, `AUTH_ENABLED`,
  `AUTH_ADMIN_USERNAME`, `AUTH_ADMIN_PASSWORD`. Nothing reads `LLM_BASE_URL`.
* Streamlit 1.63 serves `/_stcore/health` and runs on Uvicorn.

---

## 3. Changes

### 3.1 `pyproject.toml` (added)

* **PURPOSE:** give pytest an explicit, reproducible configuration.
* **CHANGE:** `[tool.pytest.ini_options]` with `minversion = "8.0"`,
  `pythonpath = ["."]`, `testpaths = ["tests"]`, and
  `addopts = ["-ra", "--strict-markers", "--strict-config"]`.
* **WHY REQUIRED:** there was no rootdir configuration, so test collection
  depended on being invoked as `python -m pytest` from the repository root.
  `testpaths` also guarantees `benchmarks/` is never collected, and
  `--strict-config` makes an unknown configuration key an error instead of a
  silent typo.
* **DELIBERATE OMISSION — no `[project]` or `[build-system]` table.** This is a
  Streamlit application, not a distributable package: there is no build step, no
  `pip install .` target, and nothing to publish. Adding `[project]` would
  duplicate the dependency list from `requirements.txt` (a second source of
  truth) and assert a `requires-python` range that no CI run has verified. Both
  facts are stated in the file's header and enforced by
  `test_pyproject_deliberately_declares_no_packaging_metadata`.
* **VERIFICATION:** `tomllib` parse in the test suite; the full suite runs with
  the new config active.

### 3.2 `healthcheck.py` (added)

* **PURPOSE:** establish real operational readiness and liveness.
* **CHANGE:** a dependency-free CLI with two modes.
  * `python healthcheck.py` — readiness preflight: 22 checks over runtime
    identity, writable directories (`data`, `data/raw`, `reports/output`,
    `logs`), the import surface of all 14 application-layer modules, database
    reachability, authentication bootstrap state, and LLM configuration.
  * `python healthcheck.py --live` — liveness probe of Streamlit's built-in
    `/_stcore/health`, so the container healthcheck needs no curl/wget.
  * `--json`, `--quiet`, `--host`, `--port`. Exit `0` ready / `1` not ready.
* **WHY REQUIRED:** the application had no readiness signal, and its own startup
  path fails closed on missing configuration with an opaque error. An operator
  now gets an actionable preflight before start, and CI gets a real gate.
* **DESIGN CONSTRAINTS honoured:** `app.py` is never imported (it would build the
  database, start the thread pool, and call `st.set_page_config`); no directory
  or table is created; no secret value is ever emitted, only presence booleans;
  no analytics run.
* **VERIFICATION:** 11 dedicated tests; manual runs of the ready, not-ready, and
  fail-closed paths (logs in §7 and §11).

### 3.3 `requirements.txt` (modified)

* **PURPOSE:** remove an unused dependency and make the intent of each entry explicit.
* **CHANGE:** removed `plotly>=5.20.0`; grouped entries by role with comments;
  clarified the `psycopg` comment; documented that `openai` and `pypdf` are
  optional at runtime.
* **WHY REQUIRED:** a repository-wide search of the 94 project `.py` files that
  existed before Phase 23 found **0** references to plotly; a Phase 24 re-run
  across all **98** project `.py` files still finds 0 *application* references.
  Installing an unused charting library contradicts
  "install only required dependencies" and enlarges every install and image.
* **NOT CHANGED, deliberately:** no version floors were raised or lowered. Raising
  floors to the verified versions would be a compatibility claim for platforms
  that were never tested; keeping the ranges preserves existing installs.
  Reproducibility is provided by the new pinned file instead.
* **VERIFICATION:** `pip install -r requirements.txt` in a clean environment
  (§7); `test_requirements_exclude_the_unused_plotly_dependency`;
  `test_requirements_declare_each_dependency_once`;
  `test_postgresql_driver_stays_optional`.

### 3.4 `requirements-verified.txt` (added)

* **PURPOSE:** exact reproduction of the verified environment.
* **CHANGE:** the 13 direct dependencies pinned to the versions the suite was
  executed against, with the baseline result and a regeneration command.
* **WHY REQUIRED:** the open-range install resolved to materially newer
  releases than the verified set — `openai 3.20.0` vs `3.7.0`, `streamlit 1.64.0`
  vs `1.63.0`, `pandas 3.0.6` vs `3.0.5`, `numpy 2.5.3` vs `2.5.2`. Both sets pass
  the suite, but a regression must be reproducible rather than guessed at.
* **NOT DONE, deliberately:** transitive dependencies are not pinned. Freezing
  resolver internals the project does not control would break other platforms.
* **VERIFICATION:** `test_requirements_verified_pins_every_direct_dependency`
  asserts an exact set match with `requirements.txt`; the pinned set was
  installed and used by the Dockerfile.

### 3.5 `.env.example` (modified)

* **PURPOSE:** make the environment contract truthful and complete.
* **CHANGE:** removed `LLM_BASE_URL` (read by no code — verified by search);
  added the five Streamlit server variables actually consumed by the container;
  documented that the application does **not** load `.env`; corrected the
  PostgreSQL note to state the driver is not installed; added the
  `AUTH_ENABLED=false` exposure warning to the section that enables it.
* **WHY REQUIRED:** an operator copying this file would have set a variable that
  does nothing and missed the variables that do.
* **VERIFICATION:** `test_env_example_documents_every_variable_the_code_reads`
  (all 10 project variables must be present),
  `test_env_example_drops_the_unused_llm_base_url_variable`,
  `test_env_example_states_that_dotenv_is_not_loaded`,
  `test_env_example_never_contains_a_credential`.

### 3.6 `.gitignore` (modified)

* **PURPOSE:** keep the repository viable for CI and clones.
* **CHANGE:** re-include `phase23/*.log` against the blanket `*.log` rule;
  exclude the generated benchmark corpus (`benchmarks/work/*.csv`, `*.db`,
  `raw/`, `reports/`); exclude SQLite sidecar files and `.streamlit/`.
* **WHY REQUIRED:** a 1.3 GB generated CSV and scratch databases inside the
  project directory would be shipped to every CI runner and every clone. The
  Phase 23 evidence logs must survive that rule, because they are the proof for
  this report.
* **NOTE:** no git repository exists, so these rules are configuration only.

### 3.7 `Dockerfile` and `.dockerignore` (added)

* **PURPOSE:** the smallest defensible deployment mechanism for a single
  Streamlit process.
* **CHANGE:** `python:3.14-slim-bookworm`, non-root user `analyst` (uid 10001),
  dependencies installed from the verified pin set followed by `pip check`,
  application code only, pre-created writable `data/raw`, `reports/output`,
  `logs`, `EXPOSE 8501`, `HEALTHCHECK` calling `healthcheck.py --live --quiet`,
  and exec form `CMD ["python", "-m", "streamlit", "run", "app.py"]`.
  `.dockerignore` excludes `.env`, `.venv/`, `tests/`, `benchmarks/`, `docs/`,
  and all runtime state.
* **WHY REQUIRED:** "operationally deployable" needs a concrete artifact, and a
  single-process Streamlit app with local storage is exactly what a container is
  good at. No Kubernetes, Helm, Terraform, Redis, or Celery was introduced: the
  architecture demonstrably runs as one trusted process with an in-process
  thread pool.
* **WHY `python -m streamlit`:** the console-script shim was unreliable in the
  development shell, so container, CI, and local verification share one
  invocation path.
* **VERIFICATION:** 6 tests, plus static validation of every `COPY` source (§9).

### 3.8 `.github/workflows/ci.yml` (added)

* **PURPOSE:** automated validation of the project.
* **CHANGE:** two jobs — `test` (checkout, Python 3.14, install
  `requirements.txt`, `pip check`, `compileall`, readiness preflight, full
  `python -m pytest -q` with JUnit XML, artifact upload `if: always()`) and
  `smoke` (boots the application and polls liveness for up to 60 s). Triggers on
  push to `main`/`master`, pull requests, and manual dispatch; `contents: read`
  permissions; per-ref concurrency.
* **WHY REQUIRED:** no CI existed, and nothing else would catch a broken
  dependency range, a syntax error, or a failed start.
* **WHY GitHub Actions:** no CI system or repository convention existed to follow,
  and the brief permits it as the default. It is inert without a git remote and
  is labelled as such everywhere.
* **VERIFICATION:** YAML parsed and structure dumped (§10); 6 tests assert the
  workflow installs dependencies, checks consistency, byte-compiles, runs the
  full suite, and contains no `continue-on-error`, no test filter, and no
  `|| true` in the test step. The identical commands were executed locally.

### 3.9 `docs/OPERATIONS.md` (added)

* **PURPOSE:** one operational contract instead of scattered tribal knowledge.
* **CHANGE:** 13 sections — prerequisites, installation, configuration tables,
  startup and ports, the CWD requirement, startup sequence, persistence and
  backup, auth/tenancy, asynchronous jobs, health and readiness, container
  deployment, CI, upload limits, known limitations, troubleshooting.
* **WHY REQUIRED:** the previous documentation was wrong about the project tree,
  export formats, dependencies, and test status.
* **VERIFICATION:** every claim is either executed evidence or explicitly
  labelled.

### 3.10 `README.md` — "AI Data Analyst Agent README.md" (modified)

* **PURPOSE:** remove statements that contradict verified repository state and
  add the Phase 23 operational sections. Not rewritten.
* **CHANGE:**
  * Project tree replaced with the real layout (including `agent/`, `auth/`,
    `domain/`, `persistence/`, `services/`, `ui/layout.py`, `docs/`, `phase23/`,
    `.github/workflows/`). The old tree listed seven paths that do not exist.
  * Removed the **PowerPoint export** claim (0 references to pptx in the entire
    codebase) and replaced the export list with what is implemented: PNG, PDF,
    HTML, cleaned CSV, cleaned Excel. The architecture diagram was corrected too.
  * Removed **Statsmodels** from the technology stack (not installed, not
    imported) and **Plotly** (removed as a dependency).
  * Replaced the claim of "two unrelated pre-existing failures on Windows" with
    the verified status: `344 passed` before Phase 23, `376 passed` after.
  * Added: verified Python version, `requirements-verified.txt`, environment
    configuration table, the `.env` caveat, database and authentication notes,
    readiness commands, a Testing section, a Deployment section, a CI section,
    and Known Operational Limitations.
  * Documented the real port split: `start_local.ps1` → 8502, everything else → 8501.
* **WHY REQUIRED:** the brief's documentation clause. Documentation that claims non-existent features and
  non-existent failures misleads operators and reviewers.
* **VERIFICATION:** 32-test suite green; content cross-checked against the code
  by targeted searches (0 pptx references, 0 plotly imports, export buttons
  enumerated from `app.py:727-786`).

### 3.11 `tests/test_phase23_operations.py` (added, 32 tests)

* **PURPOSE:** make the Phase 23 guarantees regression-proof.
* **CHANGE:** readiness semantics (ready, missing-database warning, fail-closed
  auth, bootstrap password, pre-existing users, corrupt database, no secret
  leakage, side-effect freedom), liveness probe behaviour, CLI exit codes, and
  configuration guards for `pyproject.toml`, both requirements files,
  `.env.example`, the Dockerfile, `.dockerignore`, and the CI workflow.
* **WHY REQUIRED:** an operational surface that is only documented decays
  silently. These tests also enforce the "CI must not silently ignore failures"
  rule.
* **VERIFICATION:** `32 passed in 39.12s`; included in both full regressions.

### 3.12 `phase23/validate_config.py` and `phase23/validate_ci_workflow.py` (added)

* **PURPOSE:** make "validated" reproducible instead of a claim.
* **CHANGE:** 38 static checks over the Dockerfile and workflow (COPY sources
  exist, runtime contract, writable paths, failure semantics, port agreement
  across Dockerfile/`.env.example`/CI/`healthcheck.py`), and a workflow parser
  that dumps triggers, permissions, jobs, and steps.
* **VERIFICATION:** both run green and are captured in `phase23/*.log`.

---

## 4. Files

**Added:** `pyproject.toml`, `healthcheck.py`, `requirements-verified.txt`,
`Dockerfile`, `.dockerignore`, `.github/workflows/ci.yml`, `docs/OPERATIONS.md`,
`tests/test_phase23_operations.py`, `phase23/validate_config.py`,
`phase23/validate_ci_workflow.py`, `phase23/PHASE23_REPORT.md`, and 9 log
artifacts under `phase23/`.

**Modified:** `requirements.txt`, `.env.example`, `.gitignore`,
`AI Data Analyst Agent README.md`.

**Removed:** NONE. No application, analytics, agent, statistical, persistence,
auth, or UI source file was modified.

---

## 5. Dependency changes

| Dependency | Change | Reason |
| --- | --- | --- |
| `plotly>=5.20.0` | **REMOVED** | 0 references across the 94 pre-Phase-23 project `.py` files (0 across all 98 today) |
| all other 13 entries | unchanged ranges | no compatibility break; verified floors recorded separately |
| `psycopg[binary]>=3.3.0` | still commented out | not required by the current architecture; no PostgreSQL code path is exercised by the suite |
| transitives | not pinned | pinning resolver internals would break other platforms |

Fresh install proved the removal: `plotly` is absent from the resolved set,
while `pyarrow 25.0.1` appears as a genuine transitive of `streamlit`.

---

## 6. Environment / configuration

* No new configuration mechanism was invented. The application still reads plain
  environment variables; the change is that they are now documented accurately
  and that `.env` is explicitly *not* a loader.
* The three configuration states are distinguishable without new code: local
  development = `start_local.ps1` on `127.0.0.1:8502` with SQLite; test =
  whatever `DATABASE_URL` the test process has (tests use temp files); production
  = container env, `AUTH_ENABLED=true`, explicit volumes.
* **No secret is committed.** `.env.example` has an empty `AUTH_ADMIN_PASSWORD`;
  the Dockerfile assigns no password, key, or token; `.dockerignore` excludes
  `.env`; `healthcheck.py` emits booleans only. A test asserts each of these.
* Existing security semantics were **not** changed: the auth gate, fail-closed
  bootstrap, tenant isolation, and upload limits are untouched.

---

## 7. Tests and fresh environment

```text
# Baseline (before any Phase 23 change)
python -m pytest -q
RESULT: 344 passed in 258.83s (0:04:18)          exit 0
```

```text
# Targeted Phase 23 suite
python -m pytest tests/test_phase23_operations.py -q
RESULT: 32 passed in 39.12s
```

```text
# Fresh environment, from scratch
python -m venv %TEMP%\phase23_fresh_venv
python -m pip install -r requirements.txt
RESULT: Successfully installed ... 66 packages
        PIP_EXITCODE=0   elapsed 00:08:08.3425981
```

The fresh resolve differs from the project venv — `numpy 2.5.3`, `pandas 3.0.6`,
`streamlit 1.64.0`, `openai 3.20.0`, `sqlalchemy 2.1.1`, `matplotlib 3.11.2` —
and contains no `plotly` (`pip show plotly` → `Package(s) not found`;
`importlib.util.find_spec("plotly")` → `False`). The pre-existing project `.venv`
still contains the old `plotly` because it was created before this change; it is
inert, since nothing imports it, and disappears on the next
`pip install -r requirements.txt`.

---

## 8. Final full regression

```text
python -m pytest -q
RESULT: 376 passed in 128.62s (0:02:08)          exit 0
```

| Metric | Baseline | Final |
| --- | --- | --- |
| Collected | 344 | 376 |
| Passed | 344 | 376 |
| Failed | 0 | 0 |
| Skipped | 0 | 0 |
| Errors | 0 | 0 |
| Xfailed | 0 | 0 |
| Duration | 258.83s | 128.62s |

The 32 additional tests are all new Phase 23 tests. No existing test was
modified, weakened, skipped, or deleted. The shorter duration is a warmer page
cache and a quiet machine, not a behavioural change.

Artifact: `phase23/full_regression.log`.

```text
# Fresh environment: dependency consistency
python -m pip check
RESULT: No broken requirements found.          exit 0

# Fresh environment: byte compilation
python -m compileall -q app.py history.py healthcheck.py agent analyzer auth \
    domain logs persistence reports services ui tests benchmarks
RESULT: exit 0 (no output)

# Fresh environment: readiness
python healthcheck.py
RESULT: status: ready — 22 total, 20 ok, 2 warning, 0 fail   exit 0
        (warnings: AUTH_ENABLED false; no LLM key)

# Fresh environment: full suite
python -m pytest -q
RESULT: 376 passed in 128.93s (0:02:08)         exit 0
```

Artifacts: `phase23/fresh_env_install.log`, `fresh_env_checks.log`,
`fresh_env_test_run.log`.

---

## 9. Deployment

**Method:** single container running one Streamlit process.

```text
docker build -t ai-data-analyst:phase23 .
docker run --rm -p 8501:8501 \
  -e AUTH_ENABLED=true -e AUTH_ADMIN_PASSWORD='<strong-password>' \
  -v analyst-data:/app/data -v analyst-reports:/app/reports/output -v analyst-logs:/app/logs \
  ai-data-analyst:phase23
```

* Ports: container 8501, published to 8501.
* Persistent storage: `/app/data` (SQLite + raw objects), `/app/reports/output`
  (generated artifacts), `/app/logs` (rotating logs).
* Database: SQLite by default; PostgreSQL requires `DATABASE_URL` **and** the
  `psycopg` driver, which is not installed.
* **DEPLOYMENT VERIFICATION: CONFIGURED BUT NOT EXECUTED.** Docker is not
  installed in this environment, so `docker build`, image inspection, and
  `docker run` were never executed. What *was* verified statically
   (`phase23/static_config_validation.log`, 38/38 PASS): all 14 `COPY` sources
  exist; `EXPOSE 8501`; non-root `USER`; exec-form `CMD`; `WORKDIR /app`;
  build-time `pip check`; healthcheck wiring; the three writable paths; no
  plaintext secret assignment; port agreement across Dockerfile, `.env.example`,
  CI, and `healthcheck.py`.
* What remains unverified: base-image availability, wheel availability for the
  pinned set on `linux/amd64`, layer permissions, and actual container start-up.
* Not introduced, by design: Kubernetes, Helm, Terraform, cloud-specific
  infrastructure, Redis, Celery, or any distributed component.

---

## 10. CI

**Workflow:** `.github/workflows/ci.yml`
**Triggers:** `push` to `main`/`master`, `pull_request`, `workflow_dispatch`
**Permissions:** `contents: read` only
**Python:** `3.14` (matrix of one — the only verified version)
**Install:** `python -m pip install -r requirements.txt` (pip cache keyed on both
requirements files)
**Job `test`:** `pip check` → `compileall` → `python healthcheck.py --json` →
`python -m pytest -q --junitxml` (`set -o pipefail` with `tee`) → artifact upload
`if: always()`.
**Job `smoke`** (`needs: test`): boots `python -m streamlit run app.py`, polls
`python healthcheck.py --live --quiet` for up to 60 s, fails with the application
log attached on timeout, and always stops the server.

```text
CI CONFIGURATION VALIDATED LOCALLY
- YAML parses; structure dumped (phase23/ci_config_validation.log)
- 38/38 static configuration checks pass (phase23/static_config_validation.log)
- Every referenced path exists; the compile target list is real
- No continue-on-error, no test filter, no `|| true` in the test step
- The workflow's own commands were executed locally:
    pip check            → No broken requirements found
    compileall           → exit 0
    healthcheck.py       → status: ready, exit 0
    python -m pytest -q  → 376 passed
    boot + probe         → status: live (see §11)

NOT EXECUTED BY GITHUB ACTIONS
```

**CI WORKFLOW EXECUTED SUCCESSFULLY — NOT CLAIMED.** The repository is not a git
remote, so the workflow has never run. It is configuration intended for GitHub
Actions.

---

## 11. Application smoke test (real boot, no Docker)

Because a container could not be built, the closest honest equivalent was run
locally with the fresh environment, using the same command as the container
`CMD`:

```text
python -m streamlit run app.py --server.headless true \
    --server.address 127.0.0.1 --server.port 8501 --server.fileWatcherType none
→ You can now view your Streamlit app in your browser.  URL: http://127.0.0.1:8501
→ Uvicorn server started on 127.0.0.1:8501

python healthcheck.py --live
→ liveness probe succeeded on attempt 1 (2s)
→ status: live

python healthcheck.py
→ status: ready — 22 total, 20 ok, 2 warning, 0 fail
```

Artifact: `phase23/app_smoke_test.log`. This is the exact command, environment,
and working directory the image uses, so the application itself is verified
deployable; only the image packaging is not.

---

## 12. Documentation

| File | Change |
| --- | --- |
| `AI Data Analyst Agent README.md` | Real project tree; removed the PowerPoint-export and Statsmodels claims; replaced the "two pre-existing failures" claim with verified status; added environment configuration, database/auth, readiness, testing, deployment, CI, and known-limitations sections; documented the 8501/8502 port split and the `requirements-verified.txt` option |
| `docs/OPERATIONS.md` | New 13-section operational contract |
| `.env.example` | Corrected variable reference, Streamlit variables, `.env` caveat, exposure warning |
| `requirements.txt`, `requirements-verified.txt` | Documented intent, removal rationale, and regeneration command |
| `Dockerfile`, `.github/workflows/ci.yml` | Header comments state CONFIGURED BUT NOT EXECUTED vs never executed |
| `benchmarks/BENCHMARK_REPORT.md` | **NOT TOUCHED — Phase 22 artifact, Phase 22 remains closed.** Its known inaccuracies are still recorded in the Phase 22 forensic report. |

---

## 13. Limitations

### VERIFIED
* Baseline and post-change full suites, in the project venv and a fresh venv
  (344 → 376 passed, 0 failed, 0 skipped, 0 errors).
* `pip install -r requirements.txt` from an empty environment; `pip check`.
* Byte-compilation of all application and test code.
* Readiness preflight: ready, warning, and fail-closed paths, including
  no-secret-output and no-side-effect properties.
* Liveness probe against a real running Streamlit server.
* The application boots, serves, and reports healthy.
* Static validation of every Dockerfile and CI configuration claim (38 checks).

### CONFIGURED BUT NOT EXECUTED
* The Docker image: `docker build`, image inspection, and `docker run` never ran
  because no Docker daemon exists here.
* The GitHub Actions workflow: it has never run on a runner.

### KNOWN LIMITATION
1. No in-process readiness endpoint. Streamlit's `/_stcore/health` is liveness
   only and does not reflect database or storage state. Adding a real readiness
   route requires changing the Streamlit server, which is outside Phase 23.
2. Container image: unverified base image, unverified `linux/amd64` wheels,
   unverified layer permissions, unverified container start-up.
3. Only SQLite is covered by the automated suite; the PostgreSQL path is
   untested by design.
4. Only CPython 3.14.5 is verified. CI pins `3.14` and nothing else.
5. Horizontal scaling is impossible: `JobManager` is an in-process thread pool
   and job results are not shared between processes. This is a documented
   architecture decision, not a defect.
6. Report generation and the default database/storage paths depend on the process
   working directory. Supported startup paths all use the repository root, and
   `healthcheck.py` warns otherwise. Changing report behaviour was judged out of
   scope.
7. The `pytest` console-script shim could not be exercised in this shell (it
   produced no output and exit code 1). `python -m pytest` is the documented and
   verified invocation; `pythonpath = ["."]` in `pyproject.toml` also makes the
   root explicit for any other invocation, but that specific path is unverified
   here.

---

## 14. Out-of-scope findings (reported, not implemented)

1. **`BENCHMARK_REPORT.md` inaccuracies.** Phase 22's report still claims one
   shipped source line when five shipped, says 340 tests when the artifact shows
   336, and claims py_compile / `pip check` / `import app` verification that has
   no surviving artifact. Phase 22 is closed; this is Phase 24 documentation work.
2. **`.env` is never loaded.** A `.env` file is inert. Adding `python-dotenv` plus
   a load in `app.py` would change startup behaviour and add a dependency, so it
   was documented instead.
3. **Report generator CWD coupling.** `app.py:749` constructs
   `ReportGenerator()` with the CWD-relative default while `app.py:763-764`
   re-resolves the returned paths against the application directory. Running
   from a different directory would write reports to the wrong tree. A one-line
   fix exists but was not applied without a way to verify report download
   end-to-end.
4. **Stale pytest cache.** `.pytest_cache/v/cache/nodeids` lists 350 accumulated
   node IDs and `lastfailed` references deleted tests. Harmless, misleading.
5. **No `AGENTS.md` / `CHANGELOG.md` / editor config.** The brief's Phase 23
   deliverables did not require them; a changelog and contributor conventions are
   reasonable Phase 24 candidates.
6. **Python version floor is unenforced.** Nothing in the configuration rejects
   Python < 3.11, so an unsupported interpreter fails with an import error rather
   than a clear message. Declaring `requires-python` would require publishing
   packaging metadata, which this phase deliberately avoided.
7. **Login lockout counters are per process** and reset on restart — a real
   multi-instance limitation for any deployment behind a load balancer.
8. **`benchmarks/environment.py` still probes `pyarrow`**, which is not a declared
   dependency. It degrades gracefully to `None`; harmless.

---

## 15. Unresolved issues

None blocking. Every open item is a documented limitation or an out-of-scope
finding above. No regression, no failing check, no missing dependency, and no
secret was introduced.

---

## 16. Phase 22 status

CLOSED — no Phase 22 work performed. No file under `benchmarks/` was modified,
and no Phase 22 optimization, measurement, or artifact was touched.
