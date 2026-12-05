# Evidence provenance

These files are sanitized exports of existing local reports, plus supplementary validation sensitivity diagnostics and a dependency scan. provenance.json records source and export SHA-256 checksums. No raw locked holdout observations, per-trade holdout predictions, model binaries or credentials are included. Aggregate holdout results are reproduced from the previously completed evaluation, without rerunning it.

Original calibration/model metrics remain historical measurements. New serving fixes change actionability when OOD is disabled or quality checks fail. They do not modify stored calibration quantiles. Financial sensitivity extensions are supplementary and do not promote a model.
