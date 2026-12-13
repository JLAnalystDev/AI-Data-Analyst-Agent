# AI Data Analyst Agent

A deterministic-first, AI-assisted data analytics platform built with Python and Streamlit. Upload a dataset and get automated profiling, data-quality assessment, statistical analysis, evidence-backed business insights, professional reports, and a conversational AI analyst — all grounded in deterministic computation, with the AI acting strictly as an interpretation layer.

> TODO (portfolio): add a hero screenshot or 60–90s GIF walkthrough here (upload → dashboard → chat question → report export).

---

## Why This Is Interesting

- **Deterministic-first agent.** Every number comes from validated Python analytics functions. The AI never calculates; it explains, recommends, and answers from tool-produced evidence.
- **Claim-gated synthesis.** A `ClaimValidator` checks AI-generated claims against the deterministic evidence ledger, and recoverable failures trigger a bounded replanning pass (`max_replans=2`) — claims that fail validation are rejected or replanned rather than shown.
- **Evidence you can inspect.** Every chat response carries its evidence and an expandable execution trace (tool used, routing rationale, status, timing).
- **Security hygiene by default.** Markdown-sink escaping, PII redaction before LLM calls, fail-closed file loading, and per-user/per-tenant isolation when auth is enabled.
- **Honest operations.** Readiness preflight, container definition, and CI are all documented with what was and was not verified (see [Known Operational Limitations](#known-operational-limitations)).

---

## Quickstart

### Clone Repository

```bash
git clone <repository-url>
cd AI-Data-Analyst-Agent
```

TODO: replace <repository-url> after the first push

### Create Virtual Environment

```bash
python -m venv .venv
```

### Activate Environment

Windows:

```bash
.venv\Scripts\activate
```

Linux/Mac:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

To reproduce the exact environment the test suite was verified against, install the pinned set instead:

```bash
python -m pip install -r requirements-verified.txt
```

CPython 3.14.5 is the only verified interpreter. The PostgreSQL driver is not installed by default; add `psycopg[binary]` only when `DATABASE_URL` targets PostgreSQL. `plotly` is not a dependency because nothing imports it.

### Run

```bash
python -m streamlit run app.py
```

Windows helper (installs dependencies, then binds loopback only):

```bash
powershell -ExecutionPolicy Bypass -File start_local.ps1
```

| Startup path | URL |
| --- | --- |
| `start_local.ps1` / `start_local.bat` | http://127.0.0.1:8502 |
| `python -m streamlit run app.py` | http://localhost:8501 |
| Container image | http://localhost:8501 (binds `0.0.0.0` inside) |

Always start from the repository root: the default database path, dataset storage directory, and report output directory resolve against the working directory.

### Try It

1. Open the app and upload a CSV or Excel file with a numeric measure and a category column (e.g., sales by region).
2. Browse the dashboard tabs: profile, quality, statistics, trends, insights.
3. Open the **AI Chat Analyst** tab and ask:
   - "What region has the highest profit?"
   - "How much higher is it than the second region?" (follow-ups reuse bounded conversation context)
   - "What stands out in this data?"
4. Export a PDF or HTML report from the reporting tab.

---

## Features

### Data Ingestion

- CSV file upload
- Excel file upload (.xlsx, .xls)
- Automatic dataset validation
- Dataset handling within documented upload limits (50 MB file size, 200,000 rows, 200 columns — see `docs/OPERATIONS.md`)
- Dataset metadata extraction

### Data Profiling

- Dataset overview
- Column profiling
- Data type detection
- Cardinality analysis
- Unique value analysis
- Memory usage estimation

### Data Quality Assessment

- Missing value detection
- Duplicate record detection
- Invalid value identification
- Outlier detection
- Data consistency checks
- Automated quality scoring

### Statistical Analysis

- Descriptive statistics
- Distribution analysis
- Correlation analysis
- Trend detection
- Feature relationship discovery

### Inferential Statistics

- Independent T-Test (Welch's)
- Chi-Square Test
- ANOVA
- Correlation Significance Testing
- Effect Size Calculation
- Statistical Interpretation Engine

### Automatic Analytics Discovery

The platform automatically detects:

- Binary group comparisons
- Multi-group comparisons
- Categorical relationships
- Significant correlations
- Time-based analytical opportunities

and recommends appropriate statistical tests.

### Time Series Analytics

When datetime fields are detected:

- Monthly trends
- Quarterly trends
- Growth rates
- Peak periods
- Seasonal pattern detection
- Trend analysis

### AI Insights Engine

- AI-generated business insights
- Evidence-backed findings
- Recommendation generation
- Confidence scoring
- Structured insight cards
- Human-readable explanations

### Visualization Engine

- Chart recommendations
- Correlation visualizations
- Distribution charts
- Trend analysis charts
- Comparative analysis visuals

### Reporting

Generate professional reports containing:

- Executive Summary
- Dataset Profile
- Data Quality Assessment
- Statistical Findings
- Visualizations
- AI Insights
- Recommendations

Export options (as implemented):

- PNG chart images
- PDF reports (ReportLab)
- HTML reports
- Cleaned CSV and Excel (openpyxl) downloads

### Monitoring & Logging

Rotating log system:

- app.log
- analysis.log
- error.log

Tracks:

- Dataset uploads
- Analysis execution
- Agent interactions
- System errors
- AI service failures

---

## Architecture

```text
User Upload
     │
     ▼
Data Validation
     │
     ▼
Analytics Engine
     │
     ├── Data Profiling
     ├── Data Quality
     ├── Statistics
     ├── Inferential Statistics
     ├── Correlation Analysis
     └── Time Series Analysis
     │
     ▼
Insight Generation
     │
     ├── Deterministic Findings
     ├── AI Interpretation
     └── Business Recommendations
     │
     ▼
Dashboard & Reports
     │
      ├── Interactive Dashboard
      ├── PNG / HTML / PDF Report
      └── Cleaned CSV / Excel
```

## AI Chat Analyst

After a dataset is uploaded, the **AI Chat Analyst** tab exposes the deterministic `DataAgent` through a conversational interface. Questions, answers, timestamps, evidence, confidence, and execution traces are retained in `st.session_state` for the current dataset. Changing the uploaded file clears this conversational memory.

### Agent Workflow

```mermaid
flowchart TD
      Q[User question] --> C[ChatAnalyst]
      C --> A[DataAgent]
      A --> R[ToolRegistry]
      R --> T[Profiler, Quality, Statistics, Correlation, Inferential, Time Series]
      T --> E[Structured result envelope]
      E --> C
      C --> V[Evidence response card and execution trace]
```

The chat layer does not replace the agent or duplicate the dashboard analytics. It formats the existing result envelope into five user-facing fields: answer, evidence, business interpretation, recommended next action, and confidence.

### Tool Routing

| Question type                                   | Routed tool             | Evidence source                   |
| ----------------------------------------------- | ----------------------- | --------------------------------- |
| Rows, columns, overview                         | `profile_dataset`       | Dataset profile                   |
| Missing values, duplicates, quality             | `quality_check`         | Quality analyzer                  |
| Highest, lowest, totals, category rankings      | `aggregate_by_category` | Grouped numeric values            |
| Average, summary, descriptive statistics        | `describe_statistics`   | Numeric statistics                |
| Single-metric aggregate over any dimension      | `aggregate_metric`      | One metric over one dimension     |
| Correlation and variable relationships          | `correlation_analysis`  | Correlation significance          |
| Significant differences and group comparisons   | `inferential_analysis`  | Statistical opportunity discovery |
| Monthly, quarterly, trend, and growth questions | `time_series_analysis`  | Date-resampled numeric totals     |
| Explicit trend-period questions                 | `detect_trend_periods`  | Change-point periods in a series  |
| "Which group drives the total?"                 | `contribution_analysis` | Share of total per group          |
| "What does missingness cost?"                   | `missingness_impact`    | Complete-case size reduction      |
| Chart requests                                  | `build_visualizations`  | Chart specifications              |
| "What stands out?" / anomalies                  | `anomaly_detection`     | Deterministic outlier scan        |
| "What will next month be?" / forecasting        | `forecast_analysis`     | Naive / seasonal-naive / MA baselines with backtest validation |
| "What should I look at?"                        | `insight_discovery`     | Ranked insight candidates         |

All 15 tools are registered in `agent/tool_registry.py`; the table lists every one. The execution trace always names the tool that actually ran.

Each assistant response includes an expandable **Agent Execution Trace** showing the selected tool, routing rationale, status, execution time, and number of returned records. Raw internal tool payloads are not rendered.

### Analytical Query Validation

Grouped questions are validated before execution. The agent resolves the requested dimension and metric from the question, determines the aggregation, sort order, and limit, and records them in execution metadata. Exact semantic matches such as `Region` and `Profit` take precedence over column order. Identifier-like fields such as `Row ID`, `Order ID`, `Customer ID`, and `Postal Code` are rejected as implicit business dimensions unless the user explicitly asks for that field.

The validation contract also checks group cardinality and includes `dimension_match`, `metric_match`, `reasonable_group_count`, and `high_cardinality_warning` flags. If a requested field is absent or the selected grouping is suspicious, the agent returns a specific evidence-unavailable response and does not expose an intermediate result. (Detection internals are recorded in `docs/VERIFICATION.md`.)

### Query History and Context

The current browser session stores `chat_messages` and `query_history`. The history panel shows prior questions, selected tools, and execution time; **Clear chat** removes both. Recent conversation turns are supplied to the agent as bounded context, allowing follow-ups such as “How much higher is it than the second region?” to compare the top two groups.

### Example Conversations (illustrative output — example only; numbers are placeholders, not real results)

```text
User: What region has the highest profit?
Assistant: West has the highest aggregated value in the requested measure (154,200.00).
Evidence: Top group: West; value: 154,200.00; groups analyzed: 4.

User: How much higher is it than the second region?
Assistant: West is 21,400.00 higher than the second-ranked group.
```

Time-series routing requires a parsed datetime column and a numeric measure. Inferential analytics require SciPy and use SciPy's Welch independent t-test, one-way ANOVA, chi-square, and Student's t distribution implementations. Install it with `pip install -r requirements.txt`; the statistical engine raises an actionable dependency error rather than silently degrading when SciPy is unavailable.

### Screenshots

> TODO (portfolio): add screenshots of the dashboard and AI Chat Analyst tabs here after launching the app with `start_local.ps1` and uploading a dataset.

---

## Project Structure

```text
ai-data-analyst/
│
├── app.py                      # Streamlit entrypoint (startup side effects live here)
├── LICENSE                     # MIT License
├── healthcheck.py              # Readiness preflight + liveness probe
├── history.py                  # Local analysis history manager
├── requirements.txt            # Open dependency ranges
├── requirements-verified.txt   # Exact versions verified by the test suite
├── pyproject.toml              # Pytest configuration (no packaging metadata)
├── Dockerfile / .dockerignore  # Container definition
├── .env.example                # Environment variable reference (not auto-loaded)
├── start_local.ps1 / .bat      # Local launcher (127.0.0.1:8502)
│
├── agent/          # agent.py, agent_loop.py, tool_registry.py, chat_analyst.py,
│                   # llm_client.py, planner.py, semantic.py, evidence.py, validation.py,
│                   # insights.py, forecast.py, anomaly.py, rca.py, eval.py, query_intent.py
├── analyzer/       # loader.py, profiler.py, quality.py, statistics.py, inferential.py,
│                   # trends.py, insights.py, anomaly.py, forecast.py, visualization.py,
│                   # cleaner.py, type_inference.py, progress.py
├── auth/           # passwords.py, rbac.py
├── domain/         # models.py
├── persistence/    # database.py, models.py, repositories.py, storage.py, retention.py
├── services/       # analysis_service.py, analysis_jobs.py, job_manager.py,
│                   # persistence_service.py, reporting_service.py, access_control.py
├── reports/        # generator.py, output/ (generated artifacts, git-ignored)
├── ui/             # layout.py, sanitize.py (Markdown escaping for sinks)
├── logs/           # config.py, telemetry.py, rotating app/analysis/error logs
├── data/           # raw/ (dataset objects), processed/, analysis_history.db (git-ignored)
├── benchmarks/     # Benchmark harness, A/B scripts, artifacts, BENCHMARK_REPORT.md
├── docs/           # OPERATIONS.md (operational contract), VERIFICATION.md (audit trail)
├── tests/          # Test suite (see Testing below)
├── phase23/        # verification artifacts and reports
├── phase24/        # verification artifacts and reports
└── .github/workflows/ci.yml    # CI: test + application smoke test
```

---

## Testing

```bash
python -m pytest              # 476 passed, 0 failed (~4 minutes on a laptop-class machine)
python -m pytest -q tests/test_phase22_performance.py   # Performance suite
python -m pytest -q tests/test_phase23_operations.py    # Operational/deployment-configuration suite
```

The suite covers phase behavior, cross-cutting concerns, and hardening (PII redaction of the LLM payload, Markdown-sink escaping, fail-closed loading, claim-gated synthesis, strict evidence matching, bounded replanning). Use `python -m pytest` (not a bare `pytest`) so the project root is on `sys.path`; `pyproject.toml` also declares it explicitly. Verification history is preserved in `docs/VERIFICATION.md`.

---

## Security

What is implemented (and covered by tests):

- **Untrusted-text handling.** Dynamic content is HTML-escaped; Markdown-active characters in dataset values, user questions, chat history, evidence, validator messages, and LLM text are backslash-escaped for Streamlit sinks, and `javascript:`/`data:`/`vbscript:` URL schemes are neutralized.
- **PII minimization.** Columns whose names or first-100-values content look like personal identifiers are flagged; flagged values are replaced with `[REDACTED_*]` placeholders on detached payload copies before any LLM context is built. Detection is heuristic — review flags before sending sensitive datasets to a third-party model.
- **Fail-closed loading.** Unparseable, empty, or header-only uploads raise a user-facing error instead of becoming placeholder data.
- **Upload limits.** File size, row/column/cell counts, string length, and cardinality are capped (see `docs/OPERATIONS.md`); oversized files are rejected, not truncated.
- **Access control.** With `AUTH_ENABLED=true`, a login gate with per-user and per-tenant isolation is enforced; repeated failed logins are rate-limited and locked out in-process. With `AUTH_ENABLED=false` every session is an admin, so the service must not be exposed beyond loopback.

---

## Environment Configuration

`.env.example` is the variable reference, but **the application does not read a `.env` file** — there is no dotenv loader. Export variables in your shell or service manager before starting the app. The essentials:

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | `sqlite:///data/analysis_history.db` | SQLAlchemy DSN; relative SQLite paths resolve against the working directory |
| `DATASET_STORAGE_DIR` | `data/raw` | Persisted raw dataset objects |
| `DATASET_RETENTION_DAYS` | `30` | Raw-object retention window; `0` keeps objects forever |
| `AUTH_ENABLED` | `false` | `true` enables the login gate and tenant isolation |
| `AUTH_ADMIN_USERNAME` / `AUTH_ADMIN_PASSWORD` | `admin` / unset | First-start bootstrap administrator; password required (min 8 chars) when auth is enabled |
| `OPENAI_API_KEY` | unset | Optional; without it the app uses its deterministic fallback summary |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model used for AI interpretation |

With `AUTH_ENABLED=false` every session is an admin, so the service must not be exposed beyond loopback. The full contract, including the Streamlit server variables, is in [`docs/OPERATIONS.md`](docs/OPERATIONS.md).

### Database and Authentication

SQLite at `data/analysis_history.db` is the default; tables are created on first start and pre-tenancy databases are migrated in place. Set `DATABASE_URL=postgresql+psycopg://...` plus the `psycopg` driver for PostgreSQL — that path is not covered by the test suite. Multi-user mode is `AUTH_ENABLED=true`; it fails closed when no bootstrap password is configured.

### Operational Readiness

```bash
python healthcheck.py            # readiness: imports, paths, database, auth config
python healthcheck.py --live     # liveness: probes the running server
```

---

## Deployment (Container)

**CONFIGURED BUT NOT EXECUTED.** No Docker daemon was available in the verification environment, so `docker build` was never run.

```bash
docker build -t ai-data-analyst:latest .
docker run --rm -p 8501:8501 \
  -e AUTH_ENABLED=true -e AUTH_ADMIN_PASSWORD='<strong-password>' \
  -v analyst-data:/app/data -v analyst-reports:/app/reports/output -v analyst-logs:/app/logs \
  ai-data-analyst:latest
```

The image runs as a non-root user on `python:3.14-slim-bookworm`, exposes 8501, health-checks itself, and contains no secret. See [`docs/OPERATIONS.md`](docs/OPERATIONS.md) for volumes, limitations, and what was and was not verified.

---

## CI

`.github/workflows/ci.yml` runs on pushes to `main`/`master`, pull requests, and manual dispatch. It installs dependencies, runs `pip check`, byte-compiles the code, executes the readiness preflight, runs the **full** test suite with no filtering or failure suppression, and then boots Streamlit to probe liveness. Artifacts (test log, JUnit XML, readiness payload) are uploaded even on failure.

**CI CONFIGURATION VALIDATED LOCALLY — the workflow has not run on GitHub Actions, because this repository is not a git remote.** Run the same steps locally with the commands in [`docs/OPERATIONS.md`](docs/OPERATIONS.md).

---

## Known Operational Limitations

1. No readiness signal inside the running server; liveness only (`/_stcore/health`).
2. The container image is configured and statically validated but has never been built. (Locally verified instead: readiness preflight `22 checks, 0 fail`, plus a real Streamlit boot with a passing liveness probe on CPython 3.14.5.)
3. CI configuration is locally validated but has never run on GitHub Actions.
4. `.env` is a reference only — variables must be exported by the process.
5. Report generation and the default database/storage paths depend on the process working directory.
6. Analysis jobs run in a two-thread in-process pool; results are in-memory and do not survive a restart.
7. Only SQLite is covered by the automated suite.
8. Only CPython 3.14 is verified.
9. PII detection is heuristic (name/content patterns, first-100-values window); flagged values are redacted from the LLM payload, but review flags before sending sensitive datasets to a third-party model.

Full detail, including remediation guidance, is in [`docs/OPERATIONS.md`](docs/OPERATIONS.md).

---

## Future Roadmap

The AI Chat Analyst, natural-language querying, anomaly detection, and baseline forecasting described above are already implemented and are not listed here. Not-yet-built items:

- Automated Dashboard Generation (layout is currently fixed in `ui/layout.py`)
- Learned forecasting models (only naive / seasonal-naive / moving-average baselines ship today)
- Multi-Dataset Analysis (one dataset per session)
- Database Connectors beyond the SQLAlchemy DSN already supported
- Cloud Deployment Support (only a local `Dockerfile` exists; no managed-service configuration, orchestration, or IaC)
- Team Collaboration Features (per-user isolation exists; no sharing, comments, or assignment model)
- Scheduled Report Generation
- In-process readiness endpoint and a CI runner that has actually executed

---

## Technology Stack

- **Frontend:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Statistics:** SciPy
- **Visualization:** Matplotlib, Seaborn
- **Reporting:** ReportLab, pypdf (optional PDF readability verifier)
- **Persistence:** SQLAlchemy; SQLite (default); PostgreSQL via the optional `psycopg` driver
- **AI Integration:** OpenAI API (optional; deterministic fallback when absent), custom agent framework
- **Testing:** Pytest
- **Logging:** Python Logging, RotatingFileHandler

---

## License

Released under the MIT License. See [LICENSE](LICENSE) for details.
