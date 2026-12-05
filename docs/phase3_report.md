# Phase 3 implementation report

Status: HISTORICAL PRE-EXECUTION IMPLEMENTATION SNAPSHOT (superseded by owner training run and [docs/phase3_1_audit.md](phase3_1_audit.md)). Final training comparison (`reports/phase3/comparison.json`, `models/phase3/selected.json`) selected `dcf` as the sole eligible model after all four learned challengers failed directional counterfactual diagnostics.

Existing implementation audit passed 22 tests before modification. Final non-training suite passed 29 tests with 4 training-dependent tests skipped in 1.92 seconds. Syntax compilation, import checks, CLI help, GPU discovery and dependency compatibility passed. The existing dataset audit and DCF validation command completed successfully. No learned preprocessing or estimator fitting was executed.

Model comparison, winner, fitted artifacts, training duration, model latency, model subgroup results and complete training sample duration are PENDING MANUAL EXECUTION. The four marked tests cover Ridge, forest, direct XGBoost and hybrid fitting, serialization, determinism, missing/unseen handling and preprocessing isolation.

## Actual audit

```json
{
  "rows": 104000,
  "bonds": 1000,
  "issuers": 100,
  "start": "2022-01-03",
  "end": "2023-12-25"
}
```

Public feature distributions are in reports/phase3/dataset_audit.json. Training and validation target distributions are included there. Calibration and test labels are excluded from summaries and model selection. All public snapshots passed instrument lifetime and feature consistency validation. Train and validation histories passed full historical-feature validation.

## Financial baseline validation

```json
{
  "normalized": {
    "count": 3756,
    "mae": 1.9950129777546115,
    "rmse": 3.1434558048596433,
    "median_absolute_error": 1.1116101691590785,
    "mean_signed_error": -0.9843615904521889,
    "r_squared": 0.9799181338965319
  },
  "currency": {
    "count": 3756,
    "mae": 107.17457816052284,
    "rmse": 201.36306866141143,
    "median_absolute_error": 44.10378442062165,
    "mean_signed_error": -54.92497812372377,
    "r_squared": 0.9969493259905667
  },
  "sensitivity": {
    "rates": {
      "count": 100,
      "mean_change": -0.5266708041458419,
      "min_change": -1.1499464984113672,
      "max_change": -0.15838516970079297,
      "violations": 0
    },
    "credit": {
      "count": 100,
      "mean_change": -0.5266708041458418,
      "min_change": -1.1499464984113672,
      "max_change": -0.15838516970079297,
      "violations": 0
    },
    "liquidity": {
      "count": 100,
      "mean_change": -0.15844557251819374,
      "min_change": -0.3463213039690629,
      "max_change": -0.04754667481937247,
      "violations": 0
    },
    "coupon": {
      "count": 100,
      "mean_change": 0.55179256426365,
      "min_change": 0.1682323659299243,
      "max_change": 1.0750530117913115,
      "violations": 0
    },
    "maturity": {
      "count": 100,
      "mean_change": -1.3277266876440583,
      "min_change": -7.158245487420686,
      "max_change": 3.6360711632306675,
      "violations": null
    }
  }
}
```

These results cover 3,756 synthetic validation executions. Calibration and final test metrics were not evaluated in Phase 3. The baseline is a comparison candidate; no winning model has been selected.

## Implementation and commands

See phase3_manual.md for all 22 features, normalized clean target conventions, model hyperparameters, preprocessing, bounded search, selection rules, exact PowerShell commands and artifact paths. Training is manual under AGENTS.md. The CLI supports audit/train/plots, --input, --output, --models, --device cpu/cuda, --seed, --variants 1/2 and --extra-validation. A separate scripts.predict command loads the selected trusted artifact for point predictions.

## Files created or modified

All paths are relative to D:/BondLens.

- AGENTS.md
- pyproject.toml
- requirements.txt
- requirements-dev.txt
- src/data/simulation.py
- src/data/features.py
- src/data/audit.py
- src/ml/models.py
- src/ml/training.py
- src/ml/evaluation.py
- scripts/phase3.py
- scripts/predict.py
- tests/conftest.py
- tests/test_ml.py
- README.md
- docs/architecture.md
- docs/data_strategy.md
- docs/financial_assumptions.md
- docs/development_plan.md
- docs/ai_audit_log.md
- docs/phase3_manual.md
- docs/phase3_report.md

Generated local reports are reports/phase3/dataset_audit.json and reports/phase3/baseline_validation.json. Expected trained artifacts are documented in phase3_manual.md and have not been created.

## Corrections and limitations

Corrected nonnumeric transaction validation, NaN metadata serialization and unfitted estimator truthiness. Details and verification are recorded in ai_audit_log.md. Optional numerical history is imputable, while pricing-essential fields remain required. Full training integration, GPU fitting and serialization of trained candidates require manual verification. Validation includes 458 stress observations; inspect subgroup performance separately. The optional independent validation scenario is allowed only with disjoint issuer IDs. The original PDF is absent and Docker remains unverified.

Phase 4 should begin after owner training results and validation-based selection are reviewed. Freeze the predictor, calibrate finite-sample prediction intervals on the reserved calibration slice, and then evaluate the final test set. Auxiliary model fitting and Isolation Forest remain manual.