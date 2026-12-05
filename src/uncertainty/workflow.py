"""Owner-executed calibration and OOD workflow. Importing performs no work."""

import json
import logging
import platform
import time
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
from src.data.features import FEATURES, feature_frame, targets
from src.ml.models import load_model
from src.ml.evaluation import write_json
from src.uncertainty.data import inventory, load_partitions, fingerprint
from src.uncertainty.conformal import coverage_fraction, scores, quantile, intervals, scale_values
from src.uncertainty.ood import OODDetector
from src.uncertainty.artifacts import (
    SCHEMA_VERSION,
    PREPROCESSING,
    point_fingerprint,
    runtime_fingerprint,
    save_artifacts,
    load_artifacts,
)
from src.uncertainty.evaluation import interval_metrics, subgroup_metrics

LOG = logging.getLogger(__name__)


def build(
    dataset: Path,
    point_directory: Path,
    output: Path,
    reports: Path,
    *,
    coverages=(0.8, 0.9, 0.95, 0.99),
    method="standard",
    ood=True,
    acceptance=0.95,
    seed=42,
):
    """Generate a new separate artifact; final-test rows are never decoded."""
    started = time.perf_counter()
    if output.exists() or reports.exists():
        raise ValueError("Choose new artifact and report directories; existing runs are preserved")
    levels = sorted({float(coverage_fraction(level)) for level in coverages})
    if not levels or len(levels) != len(coverages) or method not in ("standard", "adaptive_fixed"):
        raise ValueError("Invalid method or duplicate/empty coverage levels")
    if not 0 < acceptance < 1:
        raise ValueError("OOD acceptance must be in (0,1)")
    point_hash = point_fingerprint(point_directory)
    point = load_model(point_directory, trusted=True)
    if point.name != "dcf":
        raise ValueError("Approved point predictor must be DCF")
    point_metadata = json.loads((point_directory / "metadata.json").read_text())
    manifest = inventory(dataset)
    parts = load_partitions(dataset, manifest)
    train, validation = parts["train"], parts["validation"]
    train_trades = [row for row in train if row["observed_transaction_price"] is not None]
    if fingerprint(train_trades) != point_metadata["dataset_fingerprint"]:
        raise ValueError("Training dataset differs from frozen point artifact")
    LOG.info(
        "Environment Python=%s platform=%s; frozen DCF=%s", platform.python_version(), platform.platform(), point_hash
    )
    LOG.info("Partition inventory=%s; uncertainty method fixed to %s before calibration access", manifest, method)
    train_frame, validation_frame = feature_frame(train), feature_frame(validation)
    detector = None
    timings = {}
    begin = time.perf_counter()
    if ood:
        LOG.info("Fitting OOD preprocessing and 100-tree Isolation Forest on %d training snapshots", len(train))
        detector = OODDetector.fit(train_frame, validation_frame, seed, acceptance)
        LOG.info("Frozen validation-feature anomaly threshold=%.8f", detector.threshold)
    timings["ood_fit_and_threshold_seconds"] = time.perf_counter() - begin
    # Freeze architecture, configuration and threshold before reading calibration labels.
    frozen = dict(method=method, acceptance=acceptance, seed=seed, threshold=detector.threshold if detector else None)
    LOG.info("Configuration frozen: %s. Loading calibration trades now.", frozen)
    parts = load_partitions(dataset, manifest, include_calibration=True)
    calibration = [row for row in parts["calibration"] if row["observed_transaction_price"] is not None]
    if not calibration:
        raise ValueError("No observed calibration trades")
    frame = feature_frame(calibration)
    predictions = point.predict_frame(frame)
    actual = targets(calibration)
    begin = time.perf_counter()
    methods = ["standard"] + (["adaptive_fixed"] if method == "adaptive_fixed" else [])
    quantiles, residuals = {}, {}
    for name in methods:
        residuals[name] = scores(actual, predictions, scale_values(frame, name))
        quantiles[name] = [quantile(residuals[name], level) for level in levels]
    timings["calibration_quantiles_seconds"] = time.perf_counter() - begin
    metadata = dict(
        schema_version=SCHEMA_VERSION,
        features=FEATURES,
        preprocessing=PREPROCESSING,
        runtime_fingerprint=runtime_fingerprint(),
        point_model="dcf",
        point_model_version=point_metadata["model_version"],
        point_fingerprint=point_hash,
        dataset_fingerprints={name: fingerprint(rows) for name, rows in parts.items()},
        partitions=manifest,
        calibration_n=len(calibration),
        coverage_levels=levels,
        quantiles=quantiles,
        active_method=method,
        score_definition="abs(observed_clean_100 - frozen_DCF_100) / fixed_scale",
        quantile_method="one-based ceil((n+1)*coverage), decimal-rational rank, no interpolation",
        scale_configuration="standard=1; adaptive_fixed=1+stale_days_or_90/90+bid_ask_bps/100+volatility/0.01",
        ood_enabled=ood,
        ood_threshold=detector.threshold if detector else None,
        ood_configuration=dict(
            n_estimators=100,
            max_samples=256,
            acceptance=acceptance,
            threshold_source="validation_features",
            score="negative score_samples",
            seed=seed,
        ),
        versions={name: version(name) for name in ("numpy", "pandas", "scikit-learn", "joblib")},
        seed=seed,
        known_bonds=sorted({row["bond_id"] for row in train}),
        known_issuers=sorted({row["issuer_id"] for row in train}),
        limitations=[
            "Synthetic transaction-price intervals",
            "Exchangeability is not established for this panel",
            "Phase 2 exposed historical final-test benchmark results",
        ],
        environment=dict(
            python=platform.python_version(), platform=platform.platform(), processor=platform.processor()
        ),
    )
    if point_fingerprint(point_directory) != point_hash:
        raise ValueError("Point artifact changed during calibration")
    save_artifacts(output, metadata, detector)
    begin = time.perf_counter()
    restored = load_artifacts(output, point_directory, trusted=True)
    timings["artifact_load_seconds"] = time.perf_counter() - begin
    begin = time.perf_counter()
    combined = restored.predict(calibration)
    timings["combined_batch_seconds"] = time.perf_counter() - begin
    timings["combined_batch_size"] = len(calibration)
    durations = []
    for row in calibration[:20]:
        begin = time.perf_counter()
        singleton = restored.predict([row])[0]
        durations.append(time.perf_counter() - begin)
        position = len(durations) - 1
        if singleton != combined[position]:
            # sklearn scores can have machine precision differences across batch sizes.
            np.testing.assert_allclose(
                singleton["normalized_price"], combined[position]["normalized_price"], rtol=1e-12
            )
            if singleton["status"] != combined[position]["status"]:
                raise ValueError("Batch/single status mismatch")
    timings["combined_single_median_seconds"] = float(np.median(durations))
    begin = time.perf_counter()
    ood_diagnostics = detector.score(frame) if detector else [dict(ood=False, anomaly_score=None)] * len(frame)
    timings["ood_batch_scoring_seconds"] = time.perf_counter() - begin
    flags = np.array([item["ood"] for item in ood_diagnostics], dtype=bool)
    comparison = {}
    diagnostics = []
    for name in methods:
        comparison[name] = {}
        scale = scale_values(frame, name)
        for record in quantiles[name]:
            begin = time.perf_counter()
            lower, upper = intervals(predictions, record, scale)
            timings[f"interval_batch_{name}_{record['coverage']}_seconds"] = time.perf_counter() - begin
            begin = time.perf_counter()
            intervals(predictions[:1], record, scale[:1])
            timings[f"interval_single_{name}_{record['coverage']}_seconds"] = time.perf_counter() - begin
            review = flags | (predictions <= 0) | np.isinf(upper - lower)
            comparison[name][str(record["coverage"])] = dict(
                all=interval_metrics(actual, lower, upper, record["coverage"], review, flags),
                groups=subgroup_metrics(
                    calibration,
                    actual,
                    lower,
                    upper,
                    record["coverage"],
                    review,
                    flags,
                    set(metadata["known_bonds"]),
                    set(metadata["known_issuers"]),
                ),
            )
            for index, row in enumerate(calibration):
                diagnostics.append(
                    dict(
                        method=name,
                        coverage=record["coverage"],
                        bond_id=row["bond_id"],
                        valuation_date=row["valuation_date"],
                        actual=float(actual[index]),
                        predicted=float(predictions[index]),
                        lower=float(lower[index]),
                        upper=float(upper[index]),
                        width=float(upper[index] - lower[index]),
                        score=float(residuals[name][index]),
                        covered=bool(lower[index] <= actual[index] <= upper[index]),
                        ood=bool(flags[index]),
                        anomaly_score=ood_diagnostics[index]["anomaly_score"],
                        liquidity_category=row["liquidity_category"],
                        market_regime=row["market_regime"],
                    )
                )
    reports.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(diagnostics).to_csv(reports / "calibration_diagnostics.csv", index=False)
    write_json(
        reports / "construction_diagnostics.json",
        dict(
            label="CALIBRATION CONSTRUCTION DIAGNOSTIC; not independent generalization evidence",
            comparison=comparison,
            configuration=frozen,
        ),
    )
    write_json(reports / "example_valuations.json", combined[:10])
    report_plots(reports)
    timings["total_build_seconds"] = time.perf_counter() - started
    write_json(reports / "timing.json", dict(environment=metadata["environment"], timings=timings))
    LOG.info("Artifacts=%s reports=%s; elapsed=%.3fs", output, reports, timings["total_build_seconds"])


def _plot_hist(ax, values, **kwargs) -> None:
    """Plot histogram safely when finite values are empty or constant within roundoff."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if not len(arr):
        return
    span = float(arr.max() - arr.min())
    scale = max(1.0, float(np.max(np.abs(arr))))
    bins = 1 if span <= 1e-11 * scale else min(40, max(1, len(arr)))
    ax.hist(arr, bins=bins, **kwargs)


def report_plots(directory: Path):
    """Render only saved measured calibration construction diagnostics."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = pd.read_csv(directory / "calibration_diagnostics.csv")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for method, rows in data.groupby("method"):
        first = rows[rows.coverage == rows.coverage.min()]
        _plot_hist(axes[0, 0], first.score, alpha=0.5, label=method)
        coverage = rows.groupby("coverage").covered.mean()
        axes[0, 1].plot(coverage.index, coverage.values, marker="o", label=method)
        _plot_hist(axes[0, 2], rows.width, alpha=0.5, label=method)
    axes[0, 0].set_title("Calibration nonconformity scores")
    axes[0, 1].plot([0, 1], [0, 1], linestyle="--", color="black")
    axes[0, 1].set(xlabel="Nominal coverage", ylabel="Calibration coverage")
    axes[0, 2].set_title("Finite interval widths per 100")
    for ax, field in zip(axes[1, :2], ("liquidity_category", "market_regime")):
        data.groupby([field, "method", "coverage"]).covered.mean().unstack(["method", "coverage"]).plot.bar(ax=ax)
        ax.set_ylabel("Calibration coverage")
    unique = data.drop_duplicates(["bond_id", "valuation_date"])
    anomaly = unique.anomaly_score.dropna()
    if len(anomaly):
        _plot_hist(axes[1, 2], anomaly)
    axes[1, 2].set_title("OOD anomaly scores (uncalibrated)")
    axes[0, 0].legend()
    axes[0, 1].legend()
    fig.suptitle("Calibration construction diagnostics; synthetic data")
    fig.tight_layout()
    fig.savefig(directory / "calibration_diagnostics.png", dpi=150)
    plt.close(fig)
