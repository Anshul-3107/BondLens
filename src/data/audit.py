"""Read split metadata without exposing held-out labels to Phase 3 consumers."""

import json
from pathlib import Path
import pandas as pd
from src.data.simulation import chronological_split, validate_panel


def load_development(path: Path) -> tuple[list[dict], list[dict], dict]:
    dates = set()
    count = 0
    public_rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            public_rows.append(
                {
                    key: value
                    for key, value in row.items()
                    if key not in ("observed_transaction_price", "transaction_volume", "baseline_price")
                }
            )
            dates.add(row["valuation_date"])
            count += 1
    stub = [{"valuation_date": day} for day in sorted(dates)]
    split_dates = chronological_split(stub)
    allowed = {name: {row["valuation_date"] for row in rows} for name, rows in split_dates.items()}
    training, validation = [], []
    counts = dict.fromkeys(allowed, 0)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            for name, days in allowed.items():
                if row["valuation_date"] in days:
                    counts[name] += 1
                    if name == "train":
                        training.append(row)
                    elif name == "validation":
                        validation.append(row)
                    break
    validate_panel(training + validation)
    manifest = {name: dict(rows=counts[name], start=min(days), end=max(days)) for name, days in allowed.items()}
    from src.data.simulation import validate_features

    for row in public_rows:
        validate_features(row)
    return (
        training,
        validation,
        dict(
            total_rows=count,
            splits=manifest,
            public_feature_audit=audit_rows(public_rows),
            held_out_labels="excluded from audit statistics and model inputs",
        ),
    )


def audit_rows(rows: list[dict]) -> dict:
    frame = pd.DataFrame(rows)
    # Only development rows reach this function.
    return dict(
        rows=len(rows),
        bonds=frame.bond_id.nunique(),
        issuers=frame.issuer_id.nunique(),
        start=frame.valuation_date.min(),
        end=frame.valuation_date.max(),
        missing_percent=(frame.isna().mean() * 100).to_dict(),
        numeric=frame.select_dtypes(include="number").describe().to_dict(),
        categorical={
            name: frame[name].value_counts(dropna=False).to_dict()
            for name in ("credit_rating", "sector", "liquidity_category", "market_regime")
        },
    )
