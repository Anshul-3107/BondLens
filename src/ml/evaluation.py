"""Validation diagnostics and plots, independent of estimator fitting."""

from copy import deepcopy
from datetime import date
import json
from pathlib import Path
import numpy as np
from src.data.features import feature_frame, targets
from src.pricing.engine import shift_months


def metrics(actual, predicted) -> dict:
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    error = predicted - actual
    if len(error) == 0 or not np.isfinite(error).all():
        raise ValueError("Metrics require finite nonempty observations")
    denominator = float(np.sum((actual - actual.mean()) ** 2))
    return dict(
        count=len(error),
        mae=float(np.mean(abs(error))),
        rmse=float(np.sqrt(np.mean(error**2))),
        median_absolute_error=float(np.median(abs(error))),
        mean_signed_error=float(np.mean(error)),
        r_squared=1 - float(np.sum(error**2)) / denominator if denominator else None,
    )


def evaluate(rows, predicted, training_rows) -> dict:
    y = targets(rows)
    faces = np.array([row["face_value"] for row in rows]) / 100
    groups = {}
    known_bonds = {row["bond_id"] for row in training_rows}
    known_issuers = {row["issuer_id"] for row in training_rows}
    labels = {
        field: [row[field] for row in rows]
        for field in ("credit_rating", "sector", "liquidity_category", "market_regime")
    }
    labels["maturity"] = [
        "under5"
        if row["remaining_maturity_years"] < 5
        else "5to10"
        if row["remaining_maturity_years"] <= 10
        else "over10"
        for row in rows
    ]
    labels["bond_generalization"] = ["seen" if row["bond_id"] in known_bonds else "unseen" for row in rows]
    labels["issuer_generalization"] = ["seen" if row["issuer_id"] in known_issuers else "unseen" for row in rows]
    for field, values in labels.items():
        groups[field] = {}
        for value in sorted(set(values)):
            mask = np.array(values) == value
            groups[field][value] = metrics(y[mask], predicted[mask])
    return dict(normalized=metrics(y, predicted), currency=metrics(y * faces, predicted * faces), groups=groups)


def sensitivity(model, rows: list[dict]) -> dict:
    """Controlled finite perturbations with dependent curve, age and DCF recomputation."""
    from src.ml.diagnostics import stratified_sample

    rows = stratified_sample(rows)
    reference = model.predict_frame(feature_frame(rows))
    results = {}
    for scenario in ("rates", "credit", "liquidity", "coupon", "maturity"):
        changed = deepcopy(rows)
        for row in changed:
            if scenario == "rates":
                row["curve_zero_rates"] = [rate + 0.001 for rate in row["curve_zero_rates"]]
                row["risk_free_rate"] = row["curve_zero_rates"][1]
            elif scenario == "credit":
                row["benchmark_credit_spread_bps"] += 10
            elif scenario == "liquidity":
                row["bid_ask_spread_proxy_bps"] += 10
            elif scenario == "coupon":
                row["coupon_rate"] += 0.001
            else:
                row["maturity_date"] = shift_months(date.fromisoformat(row["maturity_date"]), 12).isoformat()
                row["remaining_maturity_years"] = (
                    date.fromisoformat(row["maturity_date"]) - date.fromisoformat(row["valuation_date"])
                ).days / 365
        delta = model.predict_frame(feature_frame(changed)) - reference
        expected_sign = -1 if scenario in ("rates", "credit", "liquidity") else 1 if scenario == "coupon" else None
        violations = int(np.sum(delta * expected_sign < -1e-8)) if expected_sign else None
        results[scenario] = dict(
            count=len(delta),
            mean_change=float(delta.mean()),
            min_change=float(delta.min()),
            max_change=float(delta.max()),
            violations=violations,
        )
    return results


def write_json(path: Path, value) -> None:
    """Represent undefined descriptive statistics as JSON null."""

    def clean(item):
        if isinstance(item, dict):
            return {str(key): clean(value) for key, value in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(value) for value in item]
        if isinstance(item, (np.integer,)):
            return int(item)
        if isinstance(item, (float, np.floating)):
            return float(item) if np.isfinite(item) else None
        return item

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), indent=2, allow_nan=False), encoding="utf-8")


def plots(directory: Path) -> None:
    """Render measured validation outputs saved by a completed manual run."""
    import pandas as pd
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = pd.read_csv(directory / "predictions.csv")
    report = json.loads((directory / "comparison.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for name in report["candidates"]:
        axes[0].scatter(data.actual, data[name], s=3, alpha=0.2, label=name)
        axes[1].hist(data[name] - data.actual, bins=50, alpha=0.4, label=name)
    axes[0].set(xlabel="Observed clean price / 100", ylabel="Predicted clean price / 100")
    axes[1].set(xlabel="Signed error / 100", ylabel="Count")
    names = list(report["candidates"])
    axes[2].bar(names, [report["candidates"][name]["normalized"]["mae"] for name in names])
    axes[2].set_ylabel("Validation MAE / 100")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(directory / "validation.png", dpi=150)
    plt.close(fig)
    for field in ("liquidity_category", "credit_rating", "market_regime"):
        errors = data[names].subtract(data.actual, axis=0).abs()
        errors[field] = data[field]
        ax = errors.groupby(field).mean().plot.bar(figsize=(8, 4))
        ax.set_ylabel("Mean absolute error / 100")
        ax.figure.tight_layout()
        ax.figure.savefig(directory / f"error_{field}.png", dpi=150)
        plt.close(ax.figure)
