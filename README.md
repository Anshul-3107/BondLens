# BondLens

**Illiquid corporate bond valuation with explicit uncertainty and review decisions.**

BondLens combines fixed-income cash-flow pricing, validation-based model comparison, split conformal prediction and out-of-distribution diagnostics in a Python service and Streamlit workbench. It was developed for VIT × Yubi Problem 2.

**All current market observations are synthetic. DCF is the approved frozen point estimator.** Measured results describe the simulator and recorded experiments. They establish no real-market valuation accuracy or unconditional financial coverage guarantee.

## What the project demonstrates

- Typed bond inputs, ACT/365F schedules, clean/dirty pricing and numerical failure handling.
- Chronological train/validation/calibration/test separation and explicit inference feature allowlists.
- Ridge, Random Forest, direct XGBoost and residual XGBoost challengers, assessed against DCF.
- Exact finite-sample conformal order statistics at 80%, 90%, 95% and 99% coverage.
- Isolation Forest and reference-range checks with manual-review reasons.
- One singleton/batch inference path shared by FastAPI and Streamlit.
- Hash-locked dependencies, artifact checksums, mathematical tests and CI configuration.

## Problem and architecture

Illiquid bonds may have stale trades, sparse observations and changing credit or liquidity conditions. A point estimate alone hides how weak the available evidence can be. BondLens returns a clean-price estimate, transaction-price prediction intervals, and explicit reliability status.

```mermaid
flowchart LR
  A[Synthetic point-in-time panel] --> B[Chronological partitions]
  B --> C[Financial DCF and ML validation]
  C --> D[Frozen DCF]
  B --> E[Owner-only calibration and OOD fitting]
  D --> F[Verified inference bundle]
  E --> F
  F --> G[Shared valuation service]
  G --> H[FastAPI]
  G --> I[Streamlit]
  G --> J[Price, intervals and review reasons]
```

Python 3.11, NumPy, pandas, SciPy, scikit-learn, XGBoost, Joblib, FastAPI/Pydantic, Streamlit, Matplotlib, Pytest/Hypothesis and Ruff form the implementation stack. CPU execution is the default. Optional GPU training applies to XGBoost and remains owner-operated.

## Financial methodology

Supported instruments are performing USD fixed-rate bullet bonds with regular annual, semiannual or quarterly coupons, including zero coupons. Cash flows use ACT/365 Fixed accrual. Settlement equals valuation date and excludes same-day payments. Maturity-anchored dates preserve month-end behavior.

Dirty price is the sum of future payments discounted by continuously compounded zero rates plus assumed credit and liquidity spreads. Clean price subtracts accrued interest. Curves interpolate continuous zero rates over 0, 1, 5 and 30 years. Extrapolation is explicit. ML targets and interval calculations use clean price per 100 face, then convert to currency amounts at inference. [Financial assumptions](docs/financial_assumptions.md)

## Model comparison and selection

Recorded validation contains 3,756 trades, including 458 stressed trades. Errors below are price points per 100 face.

| Candidate | MAE | RMSE | R² |
|---|---:|---:|---:|
| DCF | 1.995013 | 3.143456 | 0.979918 |
| Ridge | 1.374981 | 2.602998 | 0.986230 |
| Random Forest | 1.097247 | 2.621691 | 0.986031 |
| Direct XGBoost | 1.131561 | 2.500885 | 0.987289 |
| Hybrid XGBoost | 1.125259 | 2.351572 | 0.988762 |

The original selection gates rejected every learned challenger for sampled financial direction violations, leaving DCF eligible. DCF also had lower stress MAE than the challengers. The engineering audit adds deterministic sampling across all ten validation dates and multiple shock magnitudes. It preserves the frozen selection and artifacts. R² measures explained target variation. [Recorded comparison](evidence/phase3/comparison.json) · [Selection audit](docs/phase3_1_audit.md)

![Measured validation model comparison](evidence/phase3/validation.png)

## Uncertainty, OOD and actionability

For n calibration residuals and coverage c, conformal radius uses order statistic ceil((n+1)c), without interpolation. Insufficient sample support produces an explicitly unbounded interval. Bounds remain unclipped. Exchangeability is required for the usual finite-sample marginal guarantee; dependent financial panels and distribution shift can violate it.

Isolation Forest fits training features only. A threshold selected from validation features, numeric reference ranges and categorical vocabularies identifies unfamiliar inputs. Anomaly scores are not probabilities of correctness and do not alter interval widths.

Actionability requires verified OOD assessment, a positive finite supported estimate, finite intervals and no data-quality warnings. Disabled OOD remains valid_unchecked and non-actionable. Unsupported inputs suppress estimates. The dashboard review queue includes every non-actionable valuation. Actionability is an operational review flag, never an investment recommendation. [Uncertainty methodology](docs/uncertainty_methodology.md)

## Recorded benchmark evidence

The existing fresh synthetic holdout contains 2,840 trades across 300 unseen bonds and 30 unseen issuers. DCF normalized MAE is 3.832 and RMSE is 5.051. The 90% interval covered 87.0% overall, 61.2% of CCC trades and 82.1% of stressed trades. All 548 stress observations were flagged for review. These gaps remain visible and the holdout has not been reused for tuning. [Saved holdout evaluation](evidence/phase6_holdout/final_evaluation.json)

| Nominal coverage | Observed coverage | Mean width per 100 |
|---|---:|---:|
| 80% | 76.4% | 11.620 |
| 90% | 87.0% | 15.624 |
| 95% | 93.4% | 19.426 |
| 99% | 99.9% | 36.118 |

The recorded Windows/i5-12500H serving benchmark measured 12.03 ms median singleton latency, 16.70 ms FastAPI TestClient latency and 375.2 rows/second at batch size 1,000. Its 480-row sample took 1.270 seconds, excluding interpreter startup, dataset generation and training. It is a serving-sample measurement; complete submission and container timing remain unverified. [Benchmark](evidence/phase6/performance_benchmark.json)

## Install and verify after cloning

```powershell
Set-Location D:\BondLens
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install --require-hashes -r requirements-dev.txt
.\.venv\Scripts\python -m pytest -m "not training"
.\.venv\Scripts\python -m ruff check .
.\.venv\Scripts\python -m ruff format --check .
```

Linux uses python3.11 and .venv/bin/python. Source-only tests use deterministic mathematical fixtures. Tests requiring local trained artifacts skip when those artifacts are absent. Training-dependent tests are explicitly opt-in under AGENTS.md. CI never fits models or opens the locked holdout dataset.

The repository contains aggregate evidence and a label-free request fixture. Large datasets and inference binaries remain outside Git. To serve, obtain the owner-produced local bundle matching releases/v1/manifest.json and place its point/ and uncertainty/ folders beneath artifacts/releases/v1. The manifest is a checksum record, not an authorization to deserialize arbitrary files.

```powershell
.\.venv\Scripts\python -m scripts.package_release verify --trust-local-artifacts
$env:BONDLENS_TRUST_LOCAL_ARTIFACTS = "1"
$env:BONDLENS_POINT_DIR = "artifacts/releases/v1/point"
$env:BONDLENS_UNCERTAINTY_DIR = "artifacts/releases/v1/uncertainty"
.\.venv\Scripts\python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000 --limit-concurrency 16
```

For the existing owner's models, scripts.package_release prepare --trust-local-artifacts copies and verifies a new release without fitting. It rejects existing release paths. A source-only clone can also follow the manual generation guides after owner authorization. [Manual training](docs/phase3_manual.md) · [Manual calibration](docs/uncertainty_methodology.md)

## API usage

GET /health returns startup-verified bundle metadata. POST /v1/predict/single accepts one bond; POST /v1/predict accepts an items array and preserves order. Interactive OpenAPI documentation is available at /docs. Requests accept finite numeric values and ISO dates. Invalid fields return 422, bodies over 2 MiB or batches over 1,000 return 413, unready service returns 503, and unexpected failures return a generic 500 response.

```powershell
$bond = Get-Content -Raw samples/request.json
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/v1/predict/single -Method Post -ContentType application/json -Body $bond
$batch = @{items = @($bond | ConvertFrom-Json)} | ConvertTo-Json -Depth 10
Invoke-RestMethod http://127.0.0.1:8000/v1/predict -Method Post -ContentType application/json -Body $batch
```

The sample request contains USD face value, decimal coupon, issue/maturity/valuation dates, four decimal zero rates, basis-point spreads and strictly prior trade indicators. Predictions include baseline, ML adjustment, intervals, OOD flags and reason codes. Extra target fields are ignored for compatibility and never become predictive features.

## Dashboard and Docker

```powershell
.\.venv\Scripts\python -m streamlit run src/dashboard/app.py
```

The workbench presents single/batch valuations, intervals, review queues, model comparisons, saved serving benchmarks and subgroup coverage gaps. Missing artifacts receive explicit messages. Aggregate reports fall back to evidence/ on a fresh clone. No dashboard screenshots are claimed; the embedded figure above is an actual validation plot.

```powershell
docker compose up --build
docker compose --profile test run --build --rm tests
```

Compose serves API on localhost:8000 and dashboard on localhost:8501, with explicit read-only artifact mounts, non-root users, health checks, dropped capabilities and temporary writable /tmp. Dockerfile targets api, dashboard and test separate serving from development dependencies. The runtime lock currently contains dependencies for both serving applications. Docker is unavailable on the development host, so builds and runtime are delegated to the configured CI and remain locally unverified. The libgomp1 OS package is fetched from the base distribution repository and is not separately version-pinned.

## Repository layout

```text
src/pricing/       Bond schedules, curve and DCF
src/data/          Simulation, validation and features
src/ml/            Candidates, selection and diagnostics
src/uncertainty/   Conformal, OOD and artifact contracts
src/inference/     Shared schemas and serving engine
src/api/           FastAPI endpoints
src/dashboard/     Streamlit workbench
scripts/           Owner-run workflows and release verification
tests/             Non-training and opt-in fitting tests
evidence/          Sanitized measured summaries and plots
releases/v1/       Inference release checksum manifest
samples/           Label-free API example
docs/              Methods, assumptions and engineering audits
```

[Detailed engineering audit](docs/engineering_audit.md) covers findings, regression tests, preservation checks and deployment limits.

## Limitations and next steps

Synthetic discrete states, repeated issuers, MNAR trades and simplified recovery limit generalization. Fixed conformal widths under-cover lower-rated and stressed subgroups. The optional adaptive_fixed heuristic is unvalidated and omits explicit credit-rating and maturity scaling. Frozen artifacts remain unchanged during engineering fixes.

Next experiments should preregister a training/validation-only residual scale study and a financially structured spread learner, then use a new calibration protocol and future evaluation data after approval. Acquire authorized transaction history with point-in-time terms and ratings before making real-market claims. [Experiment and data strategy](docs/engineering_strategy.md)

An open-source license is pending owner approval. MIT is recommended for consideration as a permissive code license. Financial data and third-party artifacts require their own rights review. [License terms](https://choosealicense.com/licenses/mit/)
