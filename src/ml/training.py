"""Owner-invoked fitting workflow. No work runs at import time."""

import hashlib
import json
import logging
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost
from src.data.features import feature_frame, targets, FEATURES
from src.ml.models import candidate, save_model, load_model
from src.ml.evaluation import evaluate, sensitivity, write_json, plots

LOG = logging.getLogger(__name__)


def fit_candidate(model, train_frame, train_y, validation_frame, validation_y):
    """Fit learned preprocessing on train only; validation enables XGBoost early stopping."""
    if model.name == "dcf":
        return model
    LOG.info("Fitting training-only preprocessing for %s", model.name)
    train_x = model.transform.fit_transform(train_frame)
    validation_x = model.transform.transform(validation_frame)
    if model.name == "hybrid":
        train_y = train_y - train_frame.baseline_100.to_numpy()
        validation_y = validation_y - validation_frame.baseline_100.to_numpy()
    if model.name in ("xgboost", "hybrid"):
        model.estimator.fit(train_x, train_y, eval_set=[(validation_x, validation_y)], verbose=50)
        if model.estimator.get_params()["device"] == "cuda":
            actual_device = json.loads(model.estimator.get_booster().save_config())["learner"]["generic_param"][
                "device"
            ]
            if not actual_device.startswith("cuda"):
                raise ValueError("XGBoost fell back to CPU; rerun explicitly with --device cpu")
    else:
        model.estimator.fit(train_x, train_y)
    return model


def check_device(device: str) -> None:
    if device == "cuda":
        if not xgboost.build_info().get("USE_CUDA"):
            raise ValueError("Installed XGBoost lacks CUDA support; rerun with --device cpu")
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                check=True,
            )
            if not result.stdout.strip():
                raise ValueError("No CUDA GPU reported")
            LOG.info("GPU detected: %s", result.stdout.strip())
        except (OSError, subprocess.CalledProcessError) as error:
            raise ValueError("GPU unavailable; rerun with --device cpu") from error


def select_model(reports: dict) -> tuple[str, str]:
    """Penalize worst supported subgroup; exclude invalid or rate-inconsistent models."""
    eligible = {}
    for name, report in reports.items():
        values = [report["normalized"]["mae"]]
        for field in ("liquidity_category", "market_regime"):
            values.extend(item["mae"] for item in report["groups"][field].values() if item["count"] >= 20)
        if "extra_validation" in report:
            values.append(report["extra_validation"]["normalized"]["mae"])
        if any(value is None or not np.isfinite(value) or value < 0 for value in values):
            raise ValueError(f"Invalid selection metrics for {name}")
        counts = [report["nonpositive_predictions"]] + [
            report["sensitivity"][field]["violations"] for field in ("rates", "credit", "liquidity", "coupon")
        ]
        if any(type(count) is not int or count < 0 for count in counts):
            raise ValueError(f"Missing or invalid financial diagnostics for {name}")
        if report["nonpositive_predictions"] or any(
            report["sensitivity"][field]["violations"] for field in ("rates", "credit", "liquidity", "coupon")
        ):
            continue
        subgroups = [
            item["mae"]
            for field in ("liquidity_category", "market_regime")
            for item in report["groups"][field].values()
            if item["count"] >= 20
        ]
        score = report["normalized"]["mae"] + 0.25 * max(subgroups, default=report["normalized"]["mae"])
        if "extra_validation" in report:
            score += 0.25 * report["extra_validation"]["normalized"]["mae"]
        eligible[name] = score
    if not eligible:
        raise ValueError("All candidates failed selection safety gates; review diagnostics")
    best = min(eligible.values())
    near = [name for name in eligible if eligible[name] <= best * 1.02 + 1e-12]
    order = {name: i for i, name in enumerate(("dcf", "ridge", "forest", "xgboost", "hybrid"))}
    winner = min(
        near, key=lambda name: (order[name], reports[name]["single_median_seconds"], reports[name]["artifact_bytes"])
    )
    return (
        winner,
        "Positive validation predictions and no sampled rate, spread or coupon direction violations; minimize MAE + 0.25 worst supported liquidity/regime MAE + optional 0.25 extra-validation MAE; within 2%, prefer simpler model. Sampled diagnostics do not guarantee global consistency.",
    )


def train_all(
    train_rows, validation_rows, output: Path, artifact_root: Path, seed=42, device="cpu", variants=2, extra_rows=None
) -> dict:
    started = time.perf_counter()
    check_device(device)
    if variants not in (1, 2):
        raise ValueError("variants must be 1 or 2")
    if artifact_root.exists():
        raise ValueError("Choose a new --models directory to preserve frozen artifacts")
    training = [row for row in train_rows if row["observed_transaction_price"] is not None]
    validation = [row for row in validation_rows if row["observed_transaction_price"] is not None]
    if len(training) < 2 or len(validation) < 2:
        raise ValueError("Need at least two observed trades in train and validation")
    if max(row["valuation_date"] for row in training) >= min(row["valuation_date"] for row in validation):
        raise ValueError("Training and validation dates overlap")
    x_train, x_val = feature_frame(training), feature_frame(validation)
    y_train, y_val = targets(training), targets(validation)
    LOG.info(
        "Python %s; device=%s; train=%d validation=%d features=%d",
        platform.python_version(),
        device,
        len(training),
        len(validation),
        len(FEATURES),
    )
    LOG.info("Training missing percentages: %s", (x_train.isna().mean() * 100).to_dict())
    fingerprint = hashlib.sha256(json.dumps(training, sort_keys=True, allow_nan=False).encode()).hexdigest()
    metadata = dict(
        model_version="bondlens-phase3-v1",
        target="clean price per 100 face",
        currency="USD",
        day_count="ACT/365F",
        seed=seed,
        device=device,
        dataset_fingerprint=fingerprint,
        feature_order=FEATURES,
        training_start=min(row["valuation_date"] for row in training),
        training_end=max(row["valuation_date"] for row in training),
        versions={name: version(name) for name in ("numpy", "pandas", "scikit-learn", "xgboost", "joblib")},
        environment=dict(
            python=platform.python_version(), platform=platform.platform(), processor=platform.processor()
        ),
        inference_batch_size=len(validation),
    )
    output.mkdir(parents=True, exist_ok=True)
    reports, predictions, trials = {}, {}, []
    for name in ("dcf", "ridge", "forest", "xgboost", "hybrid"):
        best_model, best_score = None, float("inf")
        total_fit = 0.0
        for variant in range(1 if name == "dcf" else variants):
            model = candidate(name, seed, device, variant)
            LOG.info(
                "Training %s variant %d parameters=%s",
                name,
                variant,
                model.estimator.get_params() if model.estimator is not None else {},
            )
            fit_start = time.perf_counter()
            fit_candidate(model, x_train, y_train, x_val, y_val)
            duration = time.perf_counter() - fit_start
            total_fit += duration
            predicted = model.predict_frame(x_val)
            report = evaluate(validation, predicted, training)
            LOG.info(
                "%s MAE=%.6f RMSE=%.6f duration=%.3fs",
                name,
                report["normalized"]["mae"],
                report["normalized"]["rmse"],
                duration,
            )
            trials.append(
                dict(
                    name=name,
                    variant=variant,
                    duration_seconds=duration,
                    metrics=report["normalized"],
                    parameters=model.estimator.get_params() if model.estimator is not None else {},
                )
            )
            if report["normalized"]["mae"] < best_score:
                best_model, best_score = model, report["normalized"]["mae"]
        model = best_model
        predicted = model.predict_frame(x_val)
        predictions[name] = predicted
        report = evaluate(validation, predicted, training)
        report["training_seconds"] = total_fit
        report["nonpositive_predictions"] = int(np.sum(predicted <= 0))
        report["sensitivity"] = sensitivity(model, validation)
        timings = []
        for _ in range(20):
            begin = time.perf_counter()
            model.predict(validation[:1])
            timings.append(time.perf_counter() - begin)
        begin = time.perf_counter()
        model.predict(validation)
        report["batch_seconds"] = time.perf_counter() - begin
        report["rows_per_second"] = len(validation) / report["batch_seconds"]
        report["single_median_seconds"] = float(np.median(timings))
        report["single_p95_seconds"] = float(np.percentile(timings, 95))
        if extra_rows:
            observed = [row for row in extra_rows if row["observed_transaction_price"] is not None]
            if observed:
                report["extra_validation"] = evaluate(observed, model.predict_frame(feature_frame(observed)), training)
        params = model.estimator.get_params() if model.estimator is not None else {}
        save_model(model, artifact_root / name, {**metadata, "parameters": params, "validation": report})
        restored = load_model(artifact_root / name, trusted=True)
        np.testing.assert_allclose(restored.predict_frame(x_val), predicted, rtol=1e-7, atol=1e-8)
        report["artifact_bytes"] = sum(path.stat().st_size for path in (artifact_root / name).iterdir())
        if model.estimator is not None:
            importance = getattr(model.estimator, "feature_importances_", getattr(model.estimator, "coef_", None))
            report["feature_weights_noncausal"] = dict(
                zip(model.transform.get_feature_names_out(), np.asarray(importance).tolist())
            )
        reports[name] = report
    base_mae = reports["dcf"]["normalized"]["mae"]
    for report in reports.values():
        report["relative_mae_improvement"] = 1 - report["normalized"]["mae"] / base_mae if base_mae else None
    winner, rationale = select_model(reports)
    result = dict(
        candidates=reports,
        selected=winner,
        rationale=rationale,
        trials=trials,
        metadata=metadata,
        training_pipeline_seconds=time.perf_counter() - started,
    )
    write_json(output / "comparison.json", result)
    write_json(artifact_root / "selected.json", dict(model_directory=winner, rationale=rationale, metadata=metadata))
    data = pd.DataFrame({"actual": y_val, **predictions})
    for field in ("credit_rating", "liquidity_category", "market_regime"):
        data[field] = [row[field] for row in validation]
    data.to_csv(output / "predictions.csv", index=False)
    plots(output)
    result["total_seconds_including_reports"] = time.perf_counter() - started
    write_json(output / "comparison.json", result)
    LOG.info(
        "Comparison:\n%s", pd.DataFrame({name: report["normalized"] for name, report in reports.items()}).T.to_string()
    )
    LOG.info(
        "Selected %s: %s; artifacts=%s; total=%.3fs",
        winner,
        rationale,
        artifact_root,
        result["total_seconds_including_reports"],
    )
    return result
