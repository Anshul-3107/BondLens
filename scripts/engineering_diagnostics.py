"""Supplementary validation sensitivities using frozen estimators, without selection."""

import json
import re
from pathlib import Path
from src.ml.models import load_model
from src.ml.diagnostics import expanded_sensitivity
from src.ml.evaluation import write_json


def main() -> None:
    audit = json.loads(Path("reports/phase3/dataset_audit.json").read_text())
    bounds = audit["manifest"]["splits"]["validation"]
    rows = []
    with Path("reports/benchmark/observations.jsonl").open() as stream:
        for line in stream:
            day = re.search(r'"valuation_date"\s*:\s*"([0-9-]+)"', line).group(1)
            if bounds["start"] <= day <= bounds["end"]:
                row = json.loads(line)
                if row["observed_transaction_price"] is not None:
                    rows.append(row)
    results = {
        name: expanded_sensitivity(load_model(Path("models/phase3") / name, trusted=True), rows)
        for name in ("dcf", "ridge", "forest", "xgboost", "hybrid")
    }
    write_json(
        Path("reports/engineering_audit/stratified_sensitivity.json"),
        dict(purpose="Supplementary validation diagnostic; frozen selection unchanged", results=results),
    )


if __name__ == "__main__":
    main()
