# Delivery gates

The supplied brief assigns 35% to correctness and invariants, 25% to engineering, 20% to performance and quantitative depth, and 20% to technical defense. Reconcile these and the deadline with the original PDF when available.

1. Foundation. Validate pins, test discovery and document interfaces. Confirm official submission headings.
2. Data and pricing. Gate a small licensed or public extract on rights, dated terms, publication times and reproducible joins. Otherwise build a seeded labeled simulator. Implement validated schedules, curves, accrual and DCF. Hand-check par, premium, discount and zero-coupon fixtures before fitting.
3. Features and ML. Freeze chronological splits. Run five candidates on CPU with fixed seeds and compare validation MAE. Preserve selection table, feature names and artifact manifest.
4. Calibration and support. Freeze selected estimator, calibrate both levels, validate OOD thresholds and report coverage, widths and abstentions by subgroup.
5. Inference and API. Exercise single and batch inputs through the same implementation. Persist reason codes and model provenance.
6. Verification. Run unit, integration, property and adversarial suites. Measure cold and warm performance and run a one-command offline sample within 180 seconds in the pinned Docker image.
7. Optional Streamlit only after core acceptance.
8. Reconcile official template, check 800-word limit, document measured results and audit evidence, rehearse defense and freeze final Git commit before the verified deadline. Push only with authorization.

## Planned tests

| Gate | Evidence |
|---|---|
| Cash flows | Hand-computed coupon schedule, single principal, coupon-date boundary, zero coupon and accrued interest. |
| Price invariants | Hypothesis generates supported schedules. Raising the whole discount curve lowers dirty price for positive future payments. Check long tenor, near-zero rates and explicit overflow failure. |
| Input validation | Missing fields, malformed dates, NaN, infinity, impossible maturity, unsupported currency or structure. |
| Leakage | Mutating future trades, revisions or ratings leaves earlier features and fitted transforms unchanged. Check disjoint timestamps, cutoff purging and unseen identifiers. |
| Intervals | Hand-sort tied scores and check exact ranks at n=8,9,18,19,20. Verify nesting, ordering and explicit unbounded handling. |
| Serving | Reload bundle, repeat CPU requests, permute batches, compare singleton results, verify reason codes and invalid artifact failure. |
| OOD and shift | Unknown rating, outlying curves and held-out stress regime. Verify review behavior, measure conditional errors and coverage with counts. |
| Performance | Timed cold sample, replicated warm singleton and increasing batches, documented hardware and memory. Rebuild and rerun from clean image. |

Price identities, cutoff isolation and response contracts are pass/fail. MAE, interval width, subgroup coverage, latency and throughput are measured outcomes. The 180-second sample limit is an acceptance gate.

## Phase 2 delivery

Pricing, simulation, schema validation, chronological splits and baseline CLI are implemented. Automated evidence is in tests/test_pricing.py and tests/test_simulation.py. Reports are generated locally under reports/benchmark and reports/stress. Original PDF and Docker availability remain unresolved.

Phase 3 begins only after approval. Freeze features, train-only preprocessing, issuer exclusions and selection metrics before fitting the five candidates. Compare currency and normalized errors on validation. Preserve calibration for interval scoring and avoid tuning on the Phase 2 test diagnostics.

Phase 3 and Phase 3.1 were executed by the owner (`models/phase3/`, `reports/phase3/`, `reports/phase3_1/`). All four learned challengers failed sampled directional counterfactual diagnostics, leaving `dcf` as the sole eligible frozen model; see [phase3_1_audit.md](phase3_1_audit.md).

Phase 4 calibration and OOD fitting were executed and verified (`models/phase4/`, `reports/phase4/`, `26.41s`); see [uncertainty_methodology.md](uncertainty_methodology.md). Phases 5–7 (FastAPI service in `src/api/` and `src/inference/`, Phase 6 benchmarks plus owner-authorized fresh holdout evaluation in `reports/phase6_holdout/`, and Streamlit dashboard in `src/dashboard/`) are complete and verified. Docker execution remains unverified locally due to absent Docker CLI, and the original assignment PDF remains absent.
