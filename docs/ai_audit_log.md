# AI assistance audit

Record observed mistakes with the proposed change, symptom, diagnosis, correction and verification. Keep missing inputs and environment limitations separate from AI mistakes.

Phase 1 assistance covered workspace inspection, environment setup, data-source research, architecture, scaffolding and foundation checks. No prediction or benchmark evidence exists in this phase.

The first Dockerfile revision identified the base image only by its version tag. Reviewing the reproducibility requirement exposed a mutable input. A registry manifest HEAD request returned the digest for python:3.11.9-slim, and the corrected FROM line pins that digest. Verification covers the registry identity only. A container build and run still require Docker.

Phase 2 review found the first inference-row validator accepted incorrectly typed numeric strings because its finite check ran only on existing numbers. Added validate_features with required numeric type checks, date consistency and matching prior-trade fields, and invoked it from both inference baseline and panel validation. Regression tests cover malformed values. No financial test failures were observed in the first executed suite. A documentation patch also failed because it attempted delete and add operations on one path in a single patch; the tool made no change and the document was written through a single replacement.

Phase 3 inspection found that nonnumeric transaction targets and volumes could reach numeric comparisons in validate_panel and raise TypeError. Added explicit finite-number validation before positivity checks. The regression test verifies rejection as ValueError. This change does not fit a model or alter generated target values.

Phase 3 review also caught two persistence/logging defects before training. XGBoost parameter metadata contains a NaN sentinel that strict JSON rejects, so report serialization now maps undefined metadata values to null. A regression test verifies that conversion. Estimator truthiness in logging could invoke an unfitted forest's __len__; replaced those checks with explicit is not None. Candidate construction and parameter inspection are verified without fitting.

Phase 3.1 corrected the prior normal-only validation assertion after saved subgroup reports showed 3,298 normal and 458 stressed trades. The selection function also lacked finite-score and complete-diagnostic validation. Added fail-fast checks and seven non-fitting regression cases. Reproduced all saved prediction and sensitivity counts, confirmed DCF selection, and verified artifact hashes unchanged. See docs/phase3_1_audit.md.

Phase 4 non-fitting tests exposed a pandas warning from object-dtype missing staleness imputation. Casting the optional staleness column to float before filling removes version-dependent downcasting. Review also showed that a DCF joblib hash alone does not detect changes in its code-backed pricing implementation, so compatibility metadata now includes pricing, feature and uncertainty source hashes. No calibration or OOD model artifacts were generated during implementation.
