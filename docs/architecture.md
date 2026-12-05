# Valuing a bond without a current trade

At a valuation cutoff, infer the clean transaction-price proxy per 100 face for a performing fixed-rate bullet bond. A later observed trade supplies a noisy evaluation label. A confidence statement about latent intrinsic value would require different evidence.

```mermaid
flowchart TD
  A[Timestamped terms, trades and curves] --> B[Point-in-time panel]
  B --> C[Chronological train slice]
  C --> D[DCF and candidate regressors]
  D --> E[Select on validation MAE]
  E --> F[Score untouched calibration slice]
  C --> G[Fit feature support and Isolation Forest]
  F --> H[Versioned inference bundle]
  G --> H
  H --> I[Evaluate once on later test slice]
  H --> J[Shared single and batch engine]
  K[Validated as-of request] --> J
  J --> L[FastAPI price, intervals and review reasons]
```

## Offline estimation

Data owns point-in-time joins and deduplication. Keep entire timestamps together across train, validation, calibration and test. Purge labels whose observation window crosses a boundary. Apply report-time cutoffs to corrections and embargo overlapping targets. Fit encoders, imputers, scales, spreads and OOD detector on training rows. Preserve split manifests and source hashes. Include an unseen-issuer diagnostic.

Pricing builds cash flows and discounts on a spot curve with credit and liquidity spreads. ML compares DCF alone, linear regression, random forest, direct XGBoost and XGBoost trained on price minus baseline. Generate training residuals with expanding-window out-of-fold spread estimates if learned from trade labels. Score candidates on identical validation rows. Select by MAE in price points with simpler model as tie-break. Freeze before calibration.

Uncertainty stores sorted absolute calibration errors from the selected predictor. For coverage p and n scores use rank ceil((n+1)p), one-indexed, without interpolation. Compute ranks using exact rational levels. If rank exceeds n, the formal radius is infinite. Return unavailable finite bounds and review status. Otherwise return prediction plus/minus the ranked error. Marginal coverage relies on exchangeable calibration and future scores conditional on the trained rule. Serial dependence, endogenous trading and regime drift can break it. Report realized coverage, mean width, counts and review rate overall and by liquidity, credit rating and regime. Selection into the accepted subset can also alter coverage.

## Online contract

Inference loads a trusted versioned bundle containing schema, units, feature order, cutoff, trained transforms, model, radii and support thresholds. Training and inference share the same as-of feature builder. API uses Pydantic and FastAPI with one batch path including singleton requests. Preserve request order and IDs. Return baseline, adjustment (selected estimate minus baseline), price, both bounds, model version, status and explanatory reason codes. Cache the read-only bundle per worker.

Reject malformed fields, nonfinite numbers and impossible dates with field errors. Flag unsupported instruments, unseen categories, unavailable curves, isolation scores beyond a validation-selected threshold, and failed economics for review. Suppress actionable estimates for unsupported cases. Keep interval calibration unchanged on flagged cases and expose status. Report invalid numeric outputs without clipping. Fail startup for inconsistent bundle metadata.

Hard invariants include as-of availability, finite positive accepted prices, ordered nested intervals containing the point, deterministic CPU predictions within stated tolerance and agreement of batch and singleton outputs. Accuracy and coverage require measurement.

## Cost and trade-offs

Measure cold startup, warmed p50/p95 latency, batch throughput, peak memory and elapsed end-to-end sample time on a named CPU with fixed thread count, batch size and seed. Include input loading and output serialization in the sample. Cache curve transformations by date and vectorize discounting when profiling warrants it. In-memory panels and per-worker model copies constrain scale. A local artifact and one service avoid database and network dependencies. Add a dashboard only after the core passes its gates.

## Phase 2 implementation status

src/pricing/engine.py implements validated immutable Bond and YieldCurve objects, ACT/365F cash flows, interpolation and single/batch DCF. src/data/simulation.py implements generation, observable spread assumptions, feature validation, the ML allowlist and chronological splits. scripts/phase2.py connects generation, full-panel validation, baseline pricing and JSON reports. tests cover independent pricing examples, financial invariants and simulation integrity.

The implemented target and baseline are clean currency prices for each face value. This supersedes the initial per-100 architecture assumption. The curve uses linear zero-rate interpolation. Actual conventions and feature boundaries are documented in financial_assumptions.md and dataset_schema.md. Runtime remains standard-library-only for reproducible CPU execution.

## Phase 3 implementation

Feature engineering is in src/data/features.py. src/data/audit.py loads development splits and audits public fields while excluding held-out labels from statistics. src/ml/models.py defines candidate preprocessing and persistence, src/ml/training.py fits only when explicitly invoked, and src/ml/evaluation.py produces measured diagnostics. scripts/phase3.py offers audit, train and plots actions. See phase3_manual.md for normalization, bounded selection, inference contracts and artifact metadata.

## Phase 4–7 implementation status

- **Phase 4 (`src/uncertainty/`)**: `conformal.py` implements exact order-statistic mathematics; `data.py` handles date inventory and pre-test partition loading; `ood.py` implements owner-only Isolation Forest fitting and reference support scoring; `artifacts.py` validates frozen model, runtime source, and feature identities via `UncertaintyEngine`; `evaluation.py` computes overall and subgroup interval metrics; `workflow.py` and `scripts/phase4.py` execute calibration builds (`models/phase4/`, `reports/phase4/` verified).
- **Phase 5 (`src/inference/`, `src/api/`)**: `schemas.py` enforces strict Pydantic v2 validation; `service.py` exposes `ValuationBundle` and `load_valuation_bundle` with shared batch/singleton execution, `baseline_price`, `ml_adjustment`, suppressed unsupported estimates, and machine-readable `reason_codes`; `app.py` serves `GET /health`, `POST /v1/predict`, and `POST /v1/predict/single` with startup bundle verification and non-finite 422 sanitization.
- **Phase 6 (`src/inference/benchmark.py`, `scripts/phase6.py`)**: Implements un-instrumented CPU serving latency/throughput/memory benchmarks (`1.270s` end-to-end smoke sample vs. `180s` gate) and write-once, owner-authorized fresh holdout evaluation (`reports/phase6_holdout/`).
- **Phase 7 (`src/dashboard/`)**: `app.py` and `helpers.py` provide a three-tab Streamlit UI supporting single-bond presets, batch review queues, and Phase 3.1/4/6 diagnostic inspection.
