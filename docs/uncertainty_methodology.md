# Phase 4 uncertainty methodology and manual execution

PHASE 4 IMPLEMENTATION COMPLETE — AWAITING MANUAL CALIBRATION AND OOD TRAINING.

DCF remains the approved point predictor. No calibration artifact, auxiliary fit, Isolation Forest fit or final-test evaluation was executed during implementation. Learned challengers remain preserved.

## Statistical contract

Intervals concern observable clean transaction prices per 100 face. Currency endpoints multiply by face/100. They do not estimate confidence intervals for latent fair value.

Standard nonconformity is abs(y - DCF). For n calibration trades and coverage c, k = ceil((n+1)c). The kth sorted score uses one-based indexing with no interpolation. Decimal coverage is converted to a rational number before rank arithmetic. Ties and zero scores are retained. Empty scores, malformed vectors, nonfinite inputs and invalid coverage are rejected. If k exceeds n, the mathematical interval is (-infinity, +infinity). JSON output uses null endpoints with explicit unbounded status and review_required. Finite endpoints remain unclipped, including negative lower endpoints. No target-support intersection is applied.

The standard coverage list is 0.80, 0.90, 0.95 and 0.99. Users may supply other distinct levels strictly between zero and one. Increasing levels produce nested intervals for the same method and point. Positive finite scales are required.

An optional adaptive_fixed method uses scale = 1 + stale_days_or_90/90 + bid_ask_proxy_bps/100 + market_volatility/0.01. This is a fixed positive observable heuristic in normalized price units. Its coefficients are modelling choices, frozen before calibration labels are loaded. It fits no auxiliary estimator. Scores divide absolute error by this scale, then interval radius multiplies the calibrated order statistic by the query scale. Standard conformal is always generated as the reference. No superiority is assumed, and calibration diagnostics cannot be used to choose between methods. The owner selects the architecture before running build. A learned residual-scale model is deferred until a separate training/validation experiment is approved.

Finite-sample marginal split-conformal coverage requires exchangeable calibration and future scores conditional on frozen choices. This financial panel has temporal dependence, repeated bonds/issuers, changing regimes and liquidity-dependent trade observation. Missing trades are missing not at random. Neither nominal coverage nor subgroup coverage is guaranteed under these conditions. Marginal coverage does not imply issuer-, bond- or regime-conditional coverage. Accepted-only coverage can differ after OOD filtering. All-row metrics therefore include flagged observations. These limitations apply even when the predictor is deterministic. [Conformal overview](https://arxiv.org/abs/2107.07511)

Rolling windows may respond to drift but require delayed labels and a fixed update policy. Block methods require a justified dependence/block structure and reduce effective sample support. Neither automatically restores an exchangeability guarantee. This phase retains a fixed chronological calibration period and monthly/regime diagnostics.

## Isolation and previous test exposure

The date-only inventory finds 62,000 train snapshots from 2022-01-03 through 2023-03-06, 10,000 validation snapshots from 2023-03-13 through 2023-05-15, 16,000 calibration snapshots from 2023-05-22 through 2023-09-04, and 16,000 test snapshots from 2023-09-11 through 2023-12-25.

Inventory extracts dates before JSON decoding. The build first loads only train/validation and validates complete historical features, lifetimes, identities and duplicates. Its training-trade fingerprint must match the frozen DCF artifact. It fits OOD preprocessing only on training snapshots and determines the threshold using validation features. Method, seed, threshold and scale definition are fixed before loading calibration labels. A second load validates all pre-test history and computes calibration residuals only from observed calibration trades. Every snapshot count and partition fingerprint is recorded. Test rows are never decoded by this loader. Dataset fingerprints cover train, validation and calibration separately.

Phase 2 already evaluated the financial baseline across all observed trades, including observations in the eventual test period. Its all-panel and subgroup results were published. Thus the existing test period is not genuinely untouched, despite later Phase 3/3.1 isolation. Recommend a new independent synthetic holdout generated only after point, uncertainty, OOD and reporting policies are frozen, with a precommitted seed and later dates/regime schedule. Do not tune on that holdout. A later authorized phase should generate and evaluate it once. This implementation neither generates nor evaluates such a holdout.

## OOD policy

Isolation Forest uses the same explicit 22-feature inference allowlist as Phase 3, with training-only median imputation, missing indicators and unknown-tolerant one-hot encoding. It uses 100 trees, max_samples=min(256, training snapshots), one CPU worker and seed 42 by default. No target, residual, hidden simulator state or raw identifier enters the detector.

Anomaly score is negative sklearn score_samples, so larger values mean more unusual observations. The threshold is the configurable validation-feature acceptance quantile, default 0.95, using the higher order statistic. This percentile is an OOD operating choice, unrelated to a conformal quantile. It uses no validation target. Reference minima/maxima and category vocabularies come exclusively from training. An anomaly score above threshold, an out-of-range numeric feature or an unseen category triggers review. Missing optional fields emit quality warnings. The observed review rate can exceed 5% because deterministic checks are additional gates. [Isolation Forest API](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html)

The combined engine distinguishes invalid_input, review_required, within_reference and valid_unchecked when OOD is disabled. Invalid rows receive no valuation and retain batch position. Nonpositive DCF estimates and unbounded intervals require review. Valid unfamiliar rows retain their computed intervals with flags; anomaly scores never widen intervals. Statistical scores are not correctness probabilities, and within-reference status is not a reliability guarantee. Essential pricing fields remain required. Unknown ratings are unsupported financial inputs, while an unfamiliar sector can be scored and flagged.

## Artifacts and compatibility

models/phase4 is separate from models/phase3. New builds reject existing artifact or report directories. metadata.json is the artifact completion marker and contains schema version, levels, sample size, ranks, radii, score/scale definitions, active method, point model identifier and fingerprint, split fingerprints, dates/counts, feature order, OOD settings/threshold, seed, dependency versions, training identity sets and environment.

ood.joblib contains fitted preprocessing, Isolation Forest and reference ranges/categories. Its hash is validated before loading. Joblib files require explicit local trust. Loader checks versions, feature order, preprocessing identifier, quantile ranks/nesting and frozen point identity. A source fingerprint additionally protects pricing, feature, point-wrapper, conformal and OOD implementations. Even source edits that preserve semantics may require an explicit artifact compatibility review. No automatic regeneration occurs.

Unbounded radii are stored as null with unbounded status. In diagnostic JSON, infinite width/score values serialize to null and unbounded_count explains their meaning. CSV retains infinity for transparent numerical analysis. Calibration metadata is written after OOD persistence, so incomplete runs fail loading. Use a new directory after an interrupted build.

## Evaluation and reports

interval_metrics and subgroup_metrics accept supplied observations without loading datasets. They compute all-observation and accepted coverage, coverage gap (empirical minus nominal), lower/upper misses, mean/median width, nearest-rank width percentiles, Winkler score, OOD and review rates, and unbounded counts. Empty accepted subsets report null accepted coverage. Subgroups cover liquidity, regime, rating, maturity, trade staleness, known/unseen bonds and issuers, and month. Every group includes count and a minimum-support flag at 20 rows. Small groups remain visible.

The manual build reports calibration construction diagnostics only. Interval widths are in price points per 100 face. Plots show score distributions, nominal versus calibration coverage, finite widths, liquidity/regime coverage and OOD scores. The adaptive option generates comparison diagnostics for both methods without selecting a winner. Example valuations show normalized and currency bounds. No independent evaluation is run.

Timing instrumentation records quantile generation, OOD fit/threshold, artifact load, combined singleton/batch valuation, OOD scoring and interval arithmetic. Total build timing includes reading, validation and reports but excludes interpreter/import startup and the final timing-file write. It excludes dataset generation and the earlier point-model training. Full submission runtime remains unverified.

## Owner PowerShell commands

From D:\BondLens, execute these in your own terminal.

```powershell
Set-Location D:\BondLens
.\.venv\Scripts\Activate.ps1
python -m pytest -m "not training"
python -m scripts.phase4 inventory
# Manual calibration and Isolation Forest fitting
python -m scripts.phase4 build --method standard --coverage 0.8 0.9 0.95 0.99 --ood-acceptance 0.95 --seed 42 --trust-local-artifacts
# Owner-only Phase 4 fitting and artifact integration test
python -m pytest tests/test_uncertainty.py --run-training
# Verify saved artifacts without fitting or recalibration
python -m scripts.phase4 verify --trust-local-artifacts
# Regenerate measured calibration diagnostic plots
python -m scripts.phase4 reports
```

Use --no-ood for conformal-only generation. To preselect the fixed adaptive architecture, use --method adaptive_fixed with new --artifacts and --reports directories. This changes the architecture before calibration access. Do not repeatedly select architectures based on calibration outcomes. --input defaults to reports/benchmark/observations.jsonl and --point to models/phase3/dcf.

After manual artifact generation, load once per inference process using load_artifacts(Path('models/phase4'), Path('models/phase3/dcf'), trusted=True) from src.uncertainty.artifacts. Its predict(rows) handles individual and batch valuations and never fits.

Expected artifacts are models/phase4/metadata.json and models/phase4/ood.joblib. Expected reports are reports/phase4/construction_diagnostics.json, calibration_diagnostics.csv, calibration_diagnostics.png, example_valuations.json and timing.json. None of these outputs has been fabricated.

## Repository and completion state

The assignment PDF is still absent. Docker verification is pending. Git has no tracked baseline; recommend an owner-reviewed commit checkpoint covering source, lockfiles and documentation, plus an artifact hash manifest and reproducible generation commands. No automatic commit or push is performed.

The Phase 3.1 selector defect concerned missing diagnostic counts and nonfinite report scores, which now fail fast. It did not cause DCF selection. All learned candidates had reproduced directional violations. The prior incorrect normal-only validation description was corrected to 3,298 normal and 458 stressed trades.

All calibration generation and OOD fitting remains pending manual execution, including the marked integration test. After reviewing manual diagnostics and artifact verification, freeze the complete inference configuration, then agree on a fresh final holdout and its one-time evaluation. Calibration coverage alone is insufficient to approve production uncertainty.

