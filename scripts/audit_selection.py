"""Reproduce Phase 3 selection and counterfactuals from trusted local models, without fitting."""

from copy import deepcopy
import hashlib
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from src.data.features import feature_frame, NUMERIC
from src.ml.models import load_model
from src.ml.training import select_model
from src.ml.evaluation import write_json


def main():
    root = Path("models/phase3")
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in root.rglob("*") if path.is_file()}
    report = json.loads(Path("reports/phase3/comparison.json").read_text())
    audit = json.loads(Path("reports/phase3/dataset_audit.json").read_text())
    split = audit["manifest"]["splits"]
    training, validation = [], []
    with Path("reports/benchmark/observations.jsonl").open() as stream:
        for line in stream:
            timestamp = re.search(r'"valuation_date"\s*:\s*"([0-9-]+)"', line).group(1)
            if timestamp > split["validation"]["end"]:
                continue  # Never decode held-out labels.
            row = json.loads(line)
            if row["observed_transaction_price"] is None:
                continue
            (training if timestamp <= split["train"]["end"] else validation).append(row)
    fingerprint = hashlib.sha256(json.dumps(training, sort_keys=True, allow_nan=False).encode()).hexdigest()
    assert fingerprint == report["metadata"]["dataset_fingerprint"]
    train_frame = feature_frame(training)
    sample = validation[:100]
    original = feature_frame(sample)
    val_frame = feature_frame(validation)
    saved = pd.read_csv("reports/phase3/predictions.csv")
    table, examples, checks = [], [], {}
    for name, item in report["candidates"].items():
        model = load_model(root / name, trusted=True)
        metadata = json.loads((root / name / "metadata.json").read_text())
        assert metadata["dataset_fingerprint"] == fingerprint
        np.testing.assert_allclose(model.predict_frame(val_frame), saved[name], rtol=1e-7, atol=1e-8)
        base = model.predict_frame(original)
        counts = {}
        maximum = 0.0
        for scenario in ("rates", "credit", "liquidity", "coupon"):
            changed = deepcopy(sample)
            for row in changed:
                if scenario == "rates":
                    row["curve_zero_rates"] = [rate + 0.001 for rate in row["curve_zero_rates"]]
                    row["risk_free_rate"] = row["curve_zero_rates"][1]
                elif scenario == "credit":
                    row["benchmark_credit_spread_bps"] += 10
                elif scenario == "liquidity":
                    row["bid_ask_spread_proxy_bps"] += 10
                else:
                    row["coupon_rate"] += 0.001
            frame = feature_frame(changed)
            perturbed = model.predict_frame(frame)
            adverse = base - perturbed if scenario == "coupon" else perturbed - base
            indices = np.flatnonzero(adverse > 1e-8)
            counts[scenario] = len(indices)
            assert len(indices) == item["sensitivity"][scenario]["violations"]
            maximum = max(maximum, float(adverse.max()))
            outside = (
                (frame[NUMERIC] < train_frame[NUMERIC].min()) | (frame[NUMERIC] > train_frame[NUMERIC].max())
            ).any(axis=1)
            checks[f"{name}/{scenario}"] = dict(
                outside_marginal_training_range=int(outside.sum()),
                violations=len(indices),
                violations_inside_marginal_ranges=int((~outside.iloc[indices]).sum()),
            )
            if len(indices):
                index = int(indices[np.argmax(adverse[indices])])
                examples.append(
                    dict(
                        model=name,
                        scenario=scenario,
                        bond_id=sample[index]["bond_id"],
                        date=sample[index]["valuation_date"],
                        before=float(base[index]),
                        after=float(perturbed[index]),
                        violation=float(adverse[index]),
                        outside_marginal_training_range=bool(outside.iloc[index]),
                        changed_features={
                            column: dict(
                                before=float(original.iloc[index][column]), after=float(frame.iloc[index][column])
                            )
                            for column in NUMERIC
                            if original.iloc[index][column] != frame.iloc[index][column]
                            and not pd.isna(original.iloc[index][column])
                        },
                    )
                )
        worst = {
            field: max((g["mae"] for g in item["groups"][field].values() if g["count"] >= 20), default=None)
            for field in ("liquidity_category", "market_regime")
        }
        extra = item.get("extra_validation", {}).get("normalized", {}).get("mae")
        score = (
            item["normalized"]["mae"]
            + 0.25 * max((value for value in worst.values() if value is not None), default=item["normalized"]["mae"])
            + (0.25 * extra if extra is not None else 0)
        )
        reasons = [f"{key} direction violations={value}" for key, value in counts.items() if value]
        if item["nonpositive_predictions"]:
            reasons.append("nonpositive predictions")
        table.append(
            dict(
                model=name,
                mae=item["normalized"]["mae"],
                rmse=item["normalized"]["rmse"],
                worst_liquidity_mae=worst["liquidity_category"],
                worst_regime_mae=worst["market_regime"],
                extra_validation_mae=extra,
                composite_score=score,
                nonpositive=item["nonpositive_predictions"],
                **counts,
                maximum_violation=maximum,
                eligible=not reasons,
                rejection="; ".join(reasons) or "none",
            )
        )
    directory = Path("reports/phase3_1")
    directory.mkdir(exist_ok=True)
    pd.DataFrame(table).to_csv(directory / "eligibility.csv", index=False)
    write_json(
        directory / "audit.json",
        dict(
            eligibility=table,
            examples=examples,
            support_diagnostics=checks,
            selected=select_model(report["candidates"])[0],
            fingerprint_verified=True,
            predictions_reproduced=True,
        ),
    )
    assert hashes == {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in root.rglob("*") if path.is_file()
    }
    write_json(directory / "artifact_hashes.json", hashes)
    print(pd.DataFrame(table).to_string(index=False))
    print("Existing artifacts unchanged; predictions and violation counts reproduced.")


if __name__ == "__main__":
    main()
