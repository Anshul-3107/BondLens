# BondLens engineering audit

Audit date: 2026-12-05. Baseline commit: `356996b`. Work remains local and uncommitted. DCF remains the approved estimator. All market observations and reported accuracy measurements are synthetic.

## Findings and resolution

| Severity | Original issue and root cause | Resolution and evidence |
|---|---|---|
| High | `valid_unchecked` could be actionable because the service accepted both checked and unchecked statuses. Dashboard review filtering omitted unchecked and suppressed results. | Require verified OOD, positive finite supported estimates, finite intervals and no data-quality warnings. Queue all non-actionable results. Singleton/batch parity regression passes. |
| High | Very large JSON integers could overflow during float conversion; derived nonfinite intervals could reach JSON serialization. | Catch input conversion overflow, reject malformed inputs with 422, suppress nonfinite valuation outputs with a reason code. Regression tests cover both. |
| Medium | Requests were parsed without a body-size bound and allowed oversized serving batches. | ASGI body limit of 2 MiB, including streamed bodies, and serving cap of 1,000 items. Dashboard uploads/batches have corresponding bounds. Oversized requests return 413. |
| Medium | Unexpected errors lacked an application-level sanitized response and unready access raised an internal error. | Generic 500 response, exception-class-only error logging, 503 for an uninitialized bundle and startup-ready logging. Tests verify no private diagnostic is returned. |
| Medium | Financial sensitivity used the first 100 validation rows, concentrating dates and coverage. | Stable, deterministic marginal-stratum sampling over dates, ratings, liquidity, maturity and regimes; expanded shock diagnostics. Existing selection thresholds and ranking remain unchanged. |
| Medium | Constant-width uncertainty misses subgroup risk; marginal conformal coverage does not guarantee subgroup coverage. | Preserve calibrated artifacts; expose saved subgroup counts and gaps in the dashboard and README. Document a future residual-scale protocol. No recalibration or model selection used the holdout. |
| Medium | Artifacts and reports were primarily local, making a clone hard to interpret and serving provenance difficult to transfer. | Allowlisted aggregate evidence, export/source checksums, a local versioned release copy, manifest verification and setup instructions. No artifact upload or publication. |
| Medium | Docker mixed serving/testing concerns and lacked separate dashboard orchestration. | Separate API, dashboard and test targets; non-root users, health checks, read-only artifact mounts and local-only Compose port bindings. Builds remain unverified locally. |
| Medium | No complete automated source verification workflow. | GitHub Actions installs hash-locked dependencies, checks formatting/static correctness, runs non-training tests, audits runtime dependencies and builds containers. Hosted execution remains pending. |
| Low | Malformed/missing reports could interrupt dashboard diagnostics. | Guard report loading and required top-level report fields; use tracked aggregate evidence when local reports are absent. Tests cover malformed JSON and missing-artifact UI. |
| Low | Compact date strings and unbounded identifier strings were accepted. | Require ISO date shape and cap strings at 256 characters. Existing valid request shapes are preserved. |

## Financial and statistical review

DCF discounts supported fixed cash flows and reports clean value after accrual. Inputs retain explicit decimal rates, basis-point spreads, currency prices and price-per-100 units. Positive fixed cash flows decrease in value with an additive discount spread. Coupon clean-price sensitivity is conditional on accrued interest; maturity has no universal direction. Diagnostics hold historical trade features fixed under immediate shocks.

The supplementary diagnostic loads existing candidates and uses validation rows only. Its sample covers all ten validation dates. Shocks are 1, 10 and 100 bp for rates, credit increments, liquidity proxies and coupons, plus one/two-year maturity extensions within support. A 10 bp liquidity-proxy shock changes the assumed premium by 3 bp. At 10 bp, violation counts for rates/credit/liquidity/coupon were DCF 0/0/0/0, ridge 0/0/18/0, forest 17/13/33/14, XGBoost 7/3/37/0 and hybrid 6/3/16/4. These sampled checks do not establish global guarantees. Marginal sampling does not ensure every joint stratum is represented.

The next owner-run training workflow will use stratified rows at the existing selection gate. This is an explicit diagnostic sampling change, so future selection results may differ. The frozen selection was not rerun or promoted. Expanded shock sizes remain supplemental. Original reports are preserved.

Conformal review found the current implementation uses exact finite-sample order-statistic ranks, rejects invalid inputs and represents unsupported ranks as unbounded. Existing tests cover ties, rank boundaries, nesting and nonfinite values. Mathematical fixture tests create no calibration artifacts. No defect requiring modification of the fingerprinted conformal implementation was found.

Existing holdout summaries show 90% interval coverage of 87.0% overall, 61.2% for CCC (278 observations) and 82.1% in stress (548). All stress observations were flagged by OOD. Constant widths and heteroskedastic risk explain plausible mechanisms, not a proven causal attribution. Serial dependence and shift weaken exchangeability. OOD scores are review signals, not probabilities, and do not repair conformal coverage.

`adaptive_fixed` is an unvalidated experiment candidate. Its heuristic coefficients and missing explicit rating/maturity scale effects warrant preregistered comparison. Learn any scale from training data, choose architecture on validation, then freeze before calibration. Never optimize against the already inspected holdout. See [financial and data strategy](engineering_strategy.md) for structural spread learning, implied-spread labels, monotonic total-price derivatives, leakage controls and authorized real-data acquisition.

## Implementation inventory

Behavioral changes to existing Python files are limited to:

- `src/api/app.py`: limits, error handling, readiness and logging.
- `src/inference/schemas.py` and `service.py`: input validation, actionability and numerical failure isolation.
- `src/inference/benchmark.py`: future review masks use actionability consistently; saved benchmarks are unchanged.
- `src/ml/evaluation.py` and `training.py`: stratified sensitivity integration.
- `src/dashboard/app.py` and `helpers.py`: limits, review visibility, report fallback and subgroup evidence.

New implementation files are `src/api/limits.py`, `src/ml/diagnostics.py`, `scripts/engineering_diagnostics.py`, `scripts/export_evidence.py`, `scripts/package_release.py` and `tests/test_engineering.py`.

Configuration changes include `Dockerfile`, `.dockerignore`, `.gitignore`, `.gitattributes`, `compose.yaml`, `.github/workflows/ci.yml`, `pyproject.toml` and `requirements-dev.txt`. Runtime dependencies remain unchanged; Ruff and pip-audit were added as development tools. README and SUBMISSION describe current evidence. New documentation comprises this report, `engineering_strategy.md` and `evidence/README.md`; the AI assistance log records verified corrections. New tracked candidates include the label-free request sample, sanitized evidence and `releases/v1/manifest.json`.

Other modified Python files are formatter-only. AST comparison against the baseline confirmed behavioral equivalence for those files. Formatting excludes the six source files used by artifact runtime fingerprints. `.gitattributes` fixes those files to LF so Git checkout cannot invalidate their hashes. Existing tracked small synthetic smoke fixtures were retained; large generated datasets, model binaries, reports and release binaries remain ignored. A complete local Git file inventory accompanies the ignored audit reports.

## Verification

| Check | Executed result |
|---|---|
| Original non-training suite | 90 passed, 5 deselected, 2 upstream warnings; 8.67 s |
| Final non-training suite | 98 passed, 5 deselected, 2 upstream warnings; 21.36 s |
| Artifact-free source snapshot | 94 passed, 2 artifact-dependent skips, 5 deselected before the last two API regressions were added |
| Ruff static correctness | Passed configured E9/F63/F7/F82 checks |
| Ruff formatting | 55 eligible Python files conform; six fingerprinted files excluded |
| Python bytecode compilation | Passed for source and scripts |
| Installed dependency consistency | `pip check`: no broken requirements |
| Runtime advisory scan | pip-audit: no known vulnerabilities found in the locked runtime requirements |
| Trusted local release | Checksums, model/calibration compatibility and runtime fingerprint verification passed |
| Original model/report preservation | SHA-256 comparison: all 52 original files unchanged |
| Whitespace validation | `git diff --check` passed |

Eight new non-training regressions cover unchecked actionability and singleton/batch parity; API body/batch limits, huge integers and ISO dates; nonfinite output suppression; order-independent marginal sampling; multiple shocks and unchanged history; malformed reports and subgroup support; chunked body bounds; and unready/sanitized failure responses.

The existing suite also exercises conformal mathematics, trusted existing-artifact API routes, input failures, single/batch consistency, dashboard helpers and Streamlit AppTest startup. Artifact-free verification copied the intended source files into a temporary directory without models, reports or datasets and used the installed Python environment. This verifies source independence; a completely fresh dependency installation on Linux remains for CI. Tiny synthetic test fixtures are separate from the locked final holdout. No locked final evaluation was executed.

The two warnings come from upstream OpenTelemetry logging and Starlette/httpx deprecations. They remain visible. Timings are test execution durations, not model-serving benchmarks. Published model/serving metrics come from preserved existing reports; the audit did not rerun the full benchmark.

## Remaining limits and readiness

The project is ready for portfolio review as a documented synthetic-data engineering demonstration. API and dashboard behavior have local automated verification. Production deployment readiness is conditional: Docker builds, container health checks and hosted CI have not executed because Docker is absent locally and changes remain unpushed. No external deployment occurred.

The API is a local demonstration service without authentication, TLS termination or an operational rate limiter. Body/batch bounds and Uvicorn concurrency limits reduce resource exposure but do not establish internet-facing readiness. Dependency scanning is a dated advisory check, not a security certification. Ruff is focused static analysis, not a full type checker. The base image is digest-pinned; the libgomp1 OS package is not independently version-pinned.

Checksum verification detects changed files but cannot make an untrusted pickle safe. Only owner-produced artifacts may be loaded. Binaries are intentionally absent from Git and must be supplied locally for inference. The local release and its manifest must travel together through an authorized channel. No real-market accuracy, universal monotonicity or subgroup coverage guarantee is claimed.

Recommended owner-authorized work is a preregistered residual-scale comparison and a structurally constrained spread learner with DCF final pricing, followed by a separately authorized calibration/evaluation protocol. Authorized transaction history, point-in-time terms/ratings and availability-aware curves are prerequisites for real-data validation. MIT is recommended for consideration, with no license selected or installed on the owner's behalf.

No training, calibration artifact generation, locked-holdout reevaluation, model promotion, commit, push, release publication or deployment was performed.
