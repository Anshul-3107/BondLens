# Phase 3 manual training guide

Status: EXECUTED BY OWNER AND AUDITED IN PHASE 3.1. `dcf` is the frozen selected model (`models/phase3/selected.json`, `50.24s` end-to-end). See [docs/phase3_1_audit.md](phase3_1_audit.md) for measured comparison tables and counterfactual diagnostics. Default pytest continues to skip `@pytest.mark.training` unless `--run-training` is passed by the owner.

## PowerShell commands

Run these from D:\BondLens in your own terminal. Activation is optional when using the explicit interpreter path.

```powershell
Set-Location D:\BondLens
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python -m pip install --require-hashes -r requirements-dev.txt
# Only if the benchmark dataset needs to be recreated
.\.venv\Scripts\python -m scripts.phase2 --size benchmark --output reports/benchmark
# Validate development history and audit public fields throughout the panel
.\.venv\Scripts\python -m scripts.phase3 audit --input reports/benchmark/observations.jsonl --output reports/phase3
# CPU fitting, bounded search, comparison, selection, persistence and reports
.\.venv\Scripts\python -m scripts.phase3 train --input reports/benchmark/observations.jsonl --output reports/phase3 --models models/phase3 --device cpu --variants 2
# Run tests including the small fitting tests
.\.venv\Scripts\python -m pytest --run-training
# Regenerate plots from the completed measured report
.\.venv\Scripts\python -m scripts.phase3 plots --output reports/phase3
```

Optional GPU run uses a fresh output and model directory.

```powershell
.\.venv\Scripts\python -m scripts.phase3 train --device cuda --output reports/phase3_gpu --models models/phase3_gpu --variants 2
```

Only XGBoost candidates use CUDA. Ridge and forest remain CPU. The runner checks XGBoost CUDA build support and nvidia-smi before fitting. GPU memory use is bounded through shallow trees and max_bin=128, but 4 GB suitability requires measurement. If GPU execution fails, rerun with --device cpu and a fresh --models directory. No automatic refitting occurs. CPU is the reproducible default with one estimator worker. GPU numerical results can differ.

For a fast manually executed sample, use --input data/sample/smoke/observations.jsonl --variants 1 and fresh --output and --models paths. Total timing is saved after execution. The full training three-minute requirement remains unverified.

The optional --extra-validation JSONL must be an independently declared validation scenario with disjoint issuer IDs. Existing reports/stress/observations.jsonl is an available synthetic distribution-shift scenario. Its labels then participate in selection, so it cannot be reused as an independent test. --seed defaults to 42. Existing model directories are rejected to preserve frozen artifacts. All commands expose help through --help.

## Features and conventions

Target = observed clean USD transaction price / face_value × 100. Prediction currency amount = normalized prediction × face_value / 100. Hidden latent values remain excluded. Residual target = normalized observed price minus normalized DCF. The hybrid adds its predicted residual to the same DCF at inference.

The ordered allowlist contains 19 numerical and three categorical columns.

| Features | Availability and transformation |
|---|---|
| coupon_rate, coupon_frequency | Known contractual terms |
| remaining_maturity_years, bond_age_years | ACT/365F date differences |
| zero_0, zero_1, zero_5, zero_30 | Current observable continuous zero curve |
| curve_slope | Five-year minus one-year zero rate |
| credit_bps, liquidity_bps | Existing observable baseline assumptions |
| market_volatility | Observable simulated market state |
| days_since_last_trade, historical_trade_frequency | Strictly prior trades |
| volume_face_multiple | Prior 90-day volume divided by face |
| bid_ask_spread_proxy_bps | Pre-trade indicative proxy |
| last_price_100 | Prior clean execution divided by face times 100 |
| baseline_100, accrued_100 | Recomputed financial price and accrual divided by face times 100 |
| sector, credit_rating, market_regime | Published/as-of categorical information |

Raw IDs, face value, current target, current execution volume, hidden state and stored baseline_price are excluded. Face is used only for normalization and currency conversion. Optional sector can be missing or unseen. Missing prior trade values are imputed. Financially essential rating, dates, curve and liquidity inputs remain required because DCF depends on them. NaN/inf in raw required fields are rejected. Nullable optional fields use JSON null. General categorical imputers handle missing categories, but unsupported ratings are rejected at the financial schema boundary.

ColumnTransformer applies median imputation with missing indicators to numerical features, followed by StandardScaler for Ridge only. Categories use constant Unknown imputation and one-hot encoding with unseen-category tolerance. Empty training features retain their columns. All learned transformations fit only on training trades and are serialized with the estimator.

## Candidates and selection

DCF reuses the existing engine. Ridge tests alpha 1 and 10. Random forest uses 120 trees, leaf size 5, depth 10 or 16. Direct and residual XGBoost use up to 400 histogram trees, depth 3 or 5, learning rate 0.05, minimum child weight 5, L2 penalty 10, 128 bins and early stopping after 30 validation rounds. The variants option bounds the search to one or two settings per learned model. Training-only transforms are fitted separately for each trial.

Candidate hyperparameters are chosen by normalized validation MAE. Final candidate selection rejects nonpositive validation predictions and sampled rate, spread or coupon directional violations. The score adds 0.25 times the worst supported liquidity/regime subgroup MAE (minimum 20 rows) and optional 0.25 extra-validation MAE. Within 2% prefer DCF, Ridge, forest, direct XGBoost, then hybrid. Latency and artifact size are recorded for review. Thresholds are explicit engineering assumptions, selected before measured fitting results.

Finite sensitivity shocks recompute dependent DCF features for rates +10 bp, credit +10 bp, bid-ask proxy +10 bp, coupon +10 bp, and maturity +one year. Maturity has no universal directional assertion. Stale trade prices remain fixed. Unconstrained models have no global monotonicity guarantee. The future inference layer should route unsupported inputs and failed financial checks to review. Current point output marks nonpositive estimates review_required and rejects nonfinite outputs without clipping.

## Isolation and audit

Whole timestamps use Phase 2 60/10/15/15 boundaries. Calibration/test labels are not retained by the loader or summarized in Phase 3. Public features across all timestamps are audited descriptively without fitting. Development labels and historical summaries are validated using the complete train-plus-validation history. Full-panel label integrity was checked in Phase 2. The source JSONL is decoded to identify partitions, so isolation is logical rather than encrypted storage.

The validation interval contains 3,298 normal and 458 stressed executed observations. Its repeated identities measure temporal generalization. Optional independent scenarios measure unfamiliar issuers and distribution shift. Synthetic discrete liquidity levels, perfectly observable regimes, persistent prior prices and a shared contractual cash-flow schedule simplify prediction. Results cannot establish real-market accuracy.

## Output locations

reports/phase3/dataset_audit.json contains observed audit statistics. baseline_validation.json contains measured DCF-only validation diagnostics from audit. After manual training, comparison.json includes trials, normalized/currency metrics, subgroup counts, sensitivity, latency, throughput, importance weights and selection rationale. predictions.csv contains validation predictions. validation.png and error_*.png show measured results. execution.json records total elapsed time including loading, fitting and reporting.

models/phase3/{dcf,ridge,forest,xgboost,hybrid}/ contains model.joblib and metadata.json. XGBoost candidates additionally save booster.ubj. The joblib stores fitted preprocessing together with the estimator. selected.json points to the winning directory. Metadata includes schema, seed, dependency versions, target conventions, train dates, fingerprint, parameters and validation evidence. Reload predictions are compared with rtol=1e-7 and atol=1e-8. Load only trusted local artifacts with load_model(path, trusted=True), once per process. PointModel.predict handles singleton or batches and exposes baseline, adjustment and total. Feature weights describe associations, with no causal interpretation.

## Verification boundary and Phase 4

Default pytest skips marked fitting tests. --run-training is reserved for the owner. Importing CLI or model modules performs no fitting. Existing financial tests and non-fitting allowlist, normalization, malformed-input, chronology, sensitivity and reconstruction tests are safe.

The original assignment PDF remains absent and Docker verification remains pending. Phase 4 starts after manual results are reviewed and model selection is frozen. It should implement finite-sample split conformal bounds on the reserved calibration partition, evaluate coverage and widths, and finally assess the untouched test partition. Any auxiliary fitting or Isolation Forest training remains subject to the manual policy.


After manual training, point prediction uses the selected artifact once per process.

```powershell
.\.venv\Scripts\python -m scripts.predict --models models/phase3 --input data/sample/smoke/observations.jsonl --output reports/point_predictions.json --trust-local-artifact
```
