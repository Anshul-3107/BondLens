# BondLens development rules

Read existing code and preserve its behavior. Keep pricing, learning, calibration and delivery independently testable. Use type hints, meaningful names and docstrings for public interfaces and mathematical algorithms. Prefer the smallest dependency set and simplest abstractions that support a live technical defense.

Seed stochastic operations and record versions. Label synthetic observations throughout. Report only measured performance. Guard every feature by its availability timestamp. Fit preprocessing on training data only. Reserve validation for selection, calibration for interval scores and test for final evaluation. Never train, tune or calibrate on test data or hardcode evaluation predictions.

Specify units for rates, spreads, prices and time. Document assumptions and instrument support. Validate missing fields, NaN, infinity and invalid economics. Surface failed predictions without silent clipping.

Write automated tests alongside each implementation and run relevant tests after every phase. Claim passes only for executed tests. Log genuine AI errors, diagnosis and verified corrections. Report blockers and trade-offs. Exclude credentials, secrets and unnecessary generated files from commits. Never automatically push to GitHub.

## Manual Model Training Policy

All model training, retraining, hyperparameter optimization, and training-dependent test execution must be performed manually by the project owner in their own terminal. Codex may implement, inspect, review, and debug training code but must never initiate training without explicit authorization. This includes tiny smoke fits, learned preprocessing, auxiliary models in conformal calibration workflows and Isolation Forest training. Run only tests without training unless explicitly authorized. The owner enables fitting tests with --run-training.

Phase 4 calibration artifact generation is also owner-only, including deterministic quantile artifact creation. Codex may run mathematical fixture tests that create no calibration artifacts. Final test evaluation requires separate authorization.
