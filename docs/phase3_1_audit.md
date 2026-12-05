# Phase 3.1 selection and financial consistency audit

DCF is the sole eligible candidate under the recorded policy. All four learned candidates fail directional diagnostics. Scores and simplicity tolerance never compete across rejected candidates. Saved validation predictions and all 100-row directional counts were reproduced using existing trusted artifacts. The training-data fingerprint matches saved metadata. SHA-256 hashes confirm all model files remained unchanged.

## Candidate eligibility

All price errors, scores and violations use normalized clean price per 100 face. Additional validation was absent for every candidate. Scores for rejected candidates are calculated for audit only.

| model | mae | rmse | worst_liquidity_mae | worst_regime_mae | extra_validation_mae | composite_score | nonpositive | rates | credit | liquidity | coupon | maximum_violation | eligible | rejection |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dcf | 1.995013 | 3.143456 | 3.542724 | 4.230097 | unavailable / not supplied | 3.052537 | 0 | 0 | 0 | 0 | 0 | 0.000000 | True | none |
| ridge | 1.374981 | 2.602998 | 1.849739 | 4.559357 | unavailable / not supplied | 2.514820 | 0 | 0 | 0 | 23 | 0 | 0.040394 | False | liquidity direction violations=23 |
| forest | 1.097247 | 2.621691 | 1.796131 | 5.299931 | unavailable / not supplied | 2.422229 | 0 | 10 | 8 | 49 | 12 | 0.214725 | False | rates direction violations=10; credit direction violations=8; liquidity direction violations=49; coupon direction violations=12 |
| xgboost | 1.131561 | 2.500885 | 1.680115 | 4.917573 | unavailable / not supplied | 2.360954 | 0 | 29 | 5 | 40 | 2 | 0.395760 | False | rates direction violations=29; credit direction violations=5; liquidity direction violations=40; coupon direction violations=2 |
| hybrid | 1.125259 | 2.351572 | 1.597404 | 4.607124 | unavailable / not supplied | 2.277040 | 0 | 10 | 2 | 10 | 1 | 0.666582 | False | rates direction violations=10; credit direction violations=2; liquidity direction violations=10; coupon direction violations=1 |

Score = aggregate MAE + 0.25 ? max(worst liquidity MAE, worst regime MAE), plus optional 0.25 ? extra-validation MAE. Supported groups require at least 20 observations. Severe liquidity has 233 observations and stress has 458. Missing groups contribute nothing, with aggregate MAE used only when no group qualifies. This fallback cannot establish missing-regime robustness. The 2% band is relative to the best eligible composite score with a 1e-12 numeric allowance. The fixed complexity ordering is DCF, Ridge, forest, direct XGBoost, hybrid. Latency and size are secondary keys after a unique model rank, so they cannot change ordering in the current one-candidate-per-family implementation.

## Reproduced counterfactual examples

- ridge, main-B35, 2023-03-13, liquidity. Price moves from 87.835330471 to 87.875724935, an adverse change of 0.040394464. This example lies outside at least one marginal training feature range.
- forest, main-B135, 2023-03-13, credit. Price moves from 68.638299561 to 68.853024874, an adverse change of 0.214725312. This example lies outside at least one marginal training feature range.
- xgboost, main-B21, 2023-03-13, rates. Price moves from 61.672992706 to 62.068752289, an adverse change of 0.395759583. This example lies outside at least one marginal training feature range.
- hybrid, main-B8, 2023-03-13, rates. Price moves from 72.081452166 to 72.748033769, an adverse change of 0.666581603. This example lies outside at least one marginal training feature range.

Full changed-feature values and all per-scenario examples are in reports/phase3_1/audit.json. Marginal-range diagnostics include existing temporal extrapolation as well as effects of the shock. They are descriptive support checks and cannot certify joint distribution support. There are also violations inside all marginal ranges, including 8 Ridge liquidity, 35 forest liquidity, 19 direct-XGBoost rate and 7 hybrid rate cases.

## Financial interpretation

For fixed positive cash flows and unchanged accrual, dP/ds = -sum(t ? cashflow ? discountfactor), strictly negative before maturity. This is a mathematical property of the discounted cash-flow price. A parallel rate bump and additive credit spread increase preserve that relationship. The current learned transaction-price functions are empirical approximations and do not inherit it automatically.

The rate shock increases all four zero rates by 10 bp, with the one-year reference and DCF recomputed. Curve slope remains fixed up to floating-point roundoff. The credit shock adds 10 bp to the market credit increment, which increases estimated credit spread by 10 bp. The liquidity shock changes the observable bid-ask proxy by 10 bp and thus increases the estimated premium by 3 bp, because its coefficient is 0.3. It also changes the separate ML bid-ask feature. This is a proxy counterfactual with two dependent features, not an isolated 10-bp premium shock.

Normalization is consistent and face value is unchanged. The feature builder recomputes DCF and accrual from contractual terms for every scenario. Past execution price, activity and volume are held fixed as conditional stale observations. This is defensible for an immediate market shock. Altering a contract coupon while retaining its past trade price is a hypothetical contract comparison with an artificial fixed-history assumption. It can leave the joint training support.

Coupon dirty-price sensitivity is positive when positive future accrual periods are discounted. Clean-price derivative subtracts accrued days from the discounted remaining coupon accrual sum. At extreme discount rates late in a coupon period this can be negative, so universal clean-price coupon monotonicity is not a hard invariant. For these sampled contracts the recomputed DCF coupon changes are positive. The existing gate is a conditional business criterion for this sample. No legitimate rate/spread invariant was relaxed. Remaining maturity has no universal sign and is diagnostic only.

The 1e-8 normalized-price threshold is conservative for float64 DCF. XGBoost uses lower-precision outputs, so such a small cutoff does not by itself distinguish floating noise around leaf thresholds. Maximum adverse changes here range from 0.040394 to 0.666582 and are materially larger than float32 price rounding. Thus the observed rejection cannot be explained solely by numerical noise. Future diagnostics should report both raw and dtype-aware counts before any policy change.

The first 100 validation trades all occur on 2023-03-13. The sample is deterministic but provides limited regime/date coverage. It does not prove global monotonicity or general stress robustness. Original sensitivity reports lacked support flags and detailed examples; the added audit supplies these without changing the stored selection.

## Software review and correction

No score arithmetic or ranking bug explains DCF selection. Nonfinite predictions raise during prediction/metrics, and nonpositive estimates are counted. However, the report-level selector did not validate nonfinite scores or missing violation counts. A None count could be treated as false, and invalid scores could silently distort eligibility. Added fail-fast validation for finite nonnegative aggregate/supported-subgroup/extra scores and integer nonnegative diagnostic counts. Existing valid reports still select DCF. Regression tests cover invalid metrics, missing diagnostics, 2% boundaries and the 20-observation group threshold.

The earlier normal-only validation claim was incorrect. Actual validation contains 3,298 normal and 458 stressed observations. Documentation is corrected. The source loader only retains train/validation labels for selection. This audit extracts dates before JSON decoding and excludes all calibration/test rows, including their labels. The original Phase 3 file loader decodes rows to partition them but discards held-out labels. There is no final-test evaluation in selection.

## Alternatives and recommendation

Retain DCF as the current defensible frozen candidate. Its stress MAE of 4.230097 also beats all four learned models in this recorded validation, despite worse aggregate MAE. Deterministic DCF can receive split conformal calibration after approval; no learned point model is required. Calibration assumptions under serial dependence still need explicit treatment.

A monotonic direct XGBoost prototype is a possible later experiment. Constrain every co-moving path, including the zero-rate features, estimated spread features, bid-ask proxy and positively oriented baseline feature. An unconstrained derived curve slope or accrued-interest feature can defeat a coordinate constraint. Coupon clean-price and maturity constraints require conditional reasoning. Constraints must align with transformed feature names and order. Coordinate monotonicity alone does not establish arbitrary end-to-end counterfactual behavior. [XGBoost monotonic constraints](https://xgboost.readthedocs.io/en/stable/tutorials/monotonic.html)

The most promising structural alternative is a learned effective spread used inside DCF. For P = DCF(r + s(x)), a uniform rate change has derivative proportional to -(1 + ds/dr), and a credit shock similarly requires 1 + ds/dcredit >= 0 when added to the baseline spread. Excluding shocked rates and credit/liquidity variables, and their descendants, from the learned correction can hold that correction fixed for those counterfactuals. Bounded corrections alone do not control these derivatives. Coupon sensitivity also requires fixing learned spread and respecting the clean-price accrual condition. This design trades flexibility for auditable financial structure and warrants a separately approved implementation experiment.

Training-only implied effective spread labels could solve sum(CF ? exp(-(r(t)+s)t)) = observed_clean + accrued. Positive cash flows give a continuous strictly decreasing function of s. A finite economic bracket must straddle the target; invalid prices, unsupported instruments, failed brackets and nonconvergence should be flagged and excluded with counts. The current nonnegative spread API cannot represent all possible market-implied corrections without a deliberate extension. Root tolerances should be checked by price repricing error. Implied labels and their contemporaneous yields must never enter inference features. [SciPy brentq](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.brentq.html)

## Timing and reproducibility

Saved timings are 40.902592 seconds before final comparison/plot report output, 43.094390 seconds including those outputs, and 50.244989 seconds including loading and audit. They include feature engineering, DCF calculations, candidate fitting, validation, selection, inference benchmarks, serialization and reload checks. They exclude dataset generation and interpreter/import startup. The outer timer is sampled before its final execution.json write. The original workflow loads a pre-existing dataset. These measurements do not establish the complete intended Yubi sample runtime.

## Changes and verification

Changed src/ml/training.py and added tests/test_selection_audit.py, scripts/audit_selection.py and docs/phase3_1_audit.md. Updated prior documentation and AI audit notes. Local outputs are reports/phase3_1/eligibility.csv, audit.json and artifact_hashes.json. All paths are relative to D:/BondLens. Git reports the repository files as untracked, so git diff has no tracked baseline.

Executed python -m scripts.audit_selection using .venv/Scripts/python and the complete non-training pytest suite. Result was 36 passed, 4 training-dependent tests skipped in 2.08 seconds. Saved artifacts were hashed before and after and remained identical. No retraining is needed for the minimal selector correction. No calibration or final-test evaluation was started.