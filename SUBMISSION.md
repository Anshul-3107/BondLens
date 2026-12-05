# BondLens — Problem 2

Provisional outline pending the original assignment template. Keep the final submission within 800 words.

## Team and frozen revision

Pending team details, verified deadline and final commit hash.

## Approach and assumptions

Fixed-rate bullet corporate bonds. Summarize data provenance, price convention, selected estimator and calibration assumptions after implementation.

## Reproduction

Insert verified sample command, image identifier, CPU configuration and measured runtime.

## Evidence and limitations

Insert held-out errors, coverage, widths, subgroup counts, OOD behavior and test results. Record distribution-shift and transaction-selection limitations.

## AI assistance

Reference docs/ai_audit_log.md and summarize verified corrections.

## Implemented uncertainty design

DCF remains the frozen point model. Split conformal uses exact finite-sample order statistics in clean price per 100 face, with explicitly unbounded intervals for insufficient samples. Optional Isolation Forest diagnostics flag unfamiliar inputs without changing interval widths. Calibration and OOD artifacts await manual execution. Financial dependence and regime shift limit exchangeability assumptions. Phase 2 exposed test-period baseline results, so genuinely independent final evaluation requires a fresh locked holdout. See docs/uncertainty_methodology.md for commands and limitations.
