# BondLens

Phase 1 foundation for VIT × Yubi Problem 2. The proposed CPU engine estimates a clean price per 100 face and reports 90% and 95% prediction intervals for illiquid corporate bonds. The current executable checks cover repository contracts only.

## Run foundation checks

From the repository root on Windows with CPython 3.11.9:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install --require-hashes -r requirements-dev.txt
.\.venv\Scripts\python -m pytest
```

On Linux use `python3.11 -m venv .venv` and substitute `.venv/bin/python`. With Docker installed run `docker build -t bondlens-foundation .` then `docker run --rm bondlens-foundation`. Docker verification is pending. The final one-command valuation sample and three-minute timing gate are scheduled for integration.

The planned flow runs point-in-time inputs through a financial baseline and a validation-selected estimator, then attaches calibration bounds and OOD diagnostics. See [architecture](docs/architecture.md), [conventions](docs/financial_assumptions.md), [data strategy](docs/data_strategy.md), [delivery and tests](docs/development_plan.md) and [AI audit](docs/ai_audit_log.md).

The original assignment PDF was absent at initialization. Requirements and scoring currently follow the supplied brief. Verify the official template and deadline before freeze.

## Phase 2 execution

The implemented runtime uses Python standard-library double-precision arithmetic and seeded simulation. Development dependencies retain the verified hash lock. Use the following commands from the repository root on Windows.

```powershell
.\.venv\Scripts\python -m scripts.phase2 --size smoke --output data/sample/smoke
.\.venv\Scripts\python -m scripts.phase2 --size benchmark --output reports/benchmark
.\.venv\Scripts\python -m scripts.phase2 --size stress --seed 91 --output reports/stress
.\.venv\Scripts\python -m scripts.phase2 --input data/sample/smoke/observations.jsonl --output reports/repriced
.\.venv\Scripts\python -m pytest
```

Each phase2 command generates or loads a panel, validates it, prices it, measures baseline errors and saves JSONL plus benchmark.json. SimulationConfig additionally exposes issuer count, bond count, horizon, start date, stress interval and namespace through Python. The benchmark preset is 1,000 bonds and 104 weeks.

Docker retains the test default. After building, run `docker run --rm bondlens-foundation python -m scripts.phase2 --size smoke` for the sample. Bind-mount /bondlens/reports to retain container reports. Docker verification remains pending.

See [implemented conventions](docs/financial_assumptions.md) and [dataset schema](docs/dataset_schema.md). The actual implementation reports clean currency amounts for supplied face value. Phase 1 per-100 and 30/360 proposals are superseded. Prediction intervals and model training remain later phases.

## Phase 3 manual execution

The feature, preprocessing, candidate training, validation selection, persistence and point-prediction implementation is available. Follow docs/phase3_manual.md for exact PowerShell commands, arguments and outputs. Training results are PENDING MANUAL EXECUTION. Default pytest skips all fitting tests. The owner enables them with --run-training.

## Phase 4 uncertainty implementation

Standard split conformal, optional fixed adaptive scaling, Isolation Forest diagnostics and combined DCF interval inference are implemented. Manual execution commands and statistical limitations are in docs/uncertainty_methodology.md. Phase 4 artifact generation and OOD fitting must be executed by the owner. Test results from Phase 2 already exposed the eventual test period through all-panel baseline diagnostics, so final independent evaluation requires a fresh locked holdout.
