# BondLens

CPU valuation, uncertainty quantification, API, and dashboard system for VIT × Yubi Problem 2. BondLens estimates clean prices and calibrated 80%, 90%, 95%, and 99% prediction intervals with Isolation Forest out-of-distribution (OOD) review gating for illiquid fixed-rate bullet USD corporate bonds.

See [architecture](docs/architecture.md), [financial conventions](docs/financial_assumptions.md), [data strategy](docs/data_strategy.md), [dataset schema](docs/dataset_schema.md), [delivery plan](docs/development_plan.md), [Phase 3.1 audit](docs/phase3_1_audit.md), [uncertainty methodology](docs/uncertainty_methodology.md), [AI audit log](docs/ai_audit_log.md), and [submission summary](SUBMISSION.md).

## Environment setup

From the repository root on Windows with CPython 3.11.9:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --require-hashes -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest
```

On Linux use `python3.11 -m venv .venv` and `.venv/bin/python`. Default `pytest` runs all non-training tests (`90` tests) and skips `@pytest.mark.training` (`5` tests) per [AGENTS.md](AGENTS.md). Owner-authorized fitting tests run with `--run-training`.

## Pipeline execution (Phases 2–7)

### Phase 2 — Pricing & synthetic market panel
```powershell
.\.venv\Scripts\python.exe -m scripts.phase2 --size smoke --output data/sample/smoke
.\.venv\Scripts\python.exe -m scripts.phase2 --size benchmark --output reports/benchmark
.\.venv\Scripts\python.exe -m scripts.phase2 --size stress --seed 91 --output reports/stress
```

### Phase 3 & 3.1 — Feature audit, candidate training & consistency audit
Executed manually by the owner on `reports/benchmark/observations.jsonl` (`--device cpu --variants 2 --seed 42`). All four learned challengers failed sampled directional counterfactual checks, so `dcf` was verified and selected in `models/phase3/selected.json` (see [docs/phase3_1_audit.md](docs/phase3_1_audit.md)).
```powershell
.\.venv\Scripts\python.exe -m scripts.phase3 audit --input reports/benchmark/observations.jsonl --output reports/phase3
.\.venv\Scripts\python.exe -m scripts.phase3 train --input reports/benchmark/observations.jsonl --output reports/phase3 --models models/phase3 --device cpu --variants 2
.\.venv\Scripts\python.exe -m scripts.audit_selection
```

### Phase 4 — Split conformal calibration & OOD diagnostics
Executed manually by the owner (`models/phase4/`, `reports/phase4/`), verified compatible with `models/phase3/dcf`:
```powershell
.\.venv\Scripts\python.exe -m scripts.phase4 inventory
.\.venv\Scripts\python.exe -m scripts.phase4 build --method standard --coverage 0.8 0.9 0.95 0.99 --ood-acceptance 0.95 --seed 42 --trust-local-artifacts
.\.venv\Scripts\python.exe -m scripts.phase4 verify --trust-local-artifacts
```

### Phase 5 — FastAPI valuation service (`src/api/` + `src/inference/`)
```powershell
$env:BONDLENS_TRUST_LOCAL_ARTIFACTS = "1"
.\.venv\Scripts\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```
Routes: `GET /health`, `POST /v1/predict` (ordered batch, including 1-item lists), and `POST /v1/predict/single`.

### Phase 6 — Serving benchmark & authorized fresh holdout evaluation
```powershell
.\.venv\Scripts\python.exe -m scripts.phase6 benchmark --trust-local-artifacts --output reports/phase6
.\.venv\Scripts\python.exe -m scripts.phase6 evaluate-holdout --mode fresh_holdout --output reports/phase6_holdout --seed 2026 --trust-local-artifacts --authorize-final-evaluation
```

### Phase 7 — Streamlit dashboard (`src/dashboard/`)
```powershell
$env:BONDLENS_TRUST_LOCAL_ARTIFACTS = "1"
.\.venv\Scripts\python.exe -m streamlit run src/dashboard/app.py
```

### Docker note
[Dockerfile](Dockerfile) pins `python:3.11.9-slim` by SHA-256 digest and installs hash-locked `requirements-dev.txt`. Docker CLI is not installed on this Windows host, so container build and in-container runtime remain unverified locally.
