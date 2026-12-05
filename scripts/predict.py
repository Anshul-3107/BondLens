"""Point predictions using one trusted locally trained artifact; never fits."""

import argparse
import json
from pathlib import Path
from src.ml.models import load_model
from src.ml.evaluation import write_json


def main() -> None:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--models", type=Path, default=Path("models/phase3"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/point_predictions.json"))
    parser.add_argument("--trust-local-artifact", action="store_true", required=True)
    args = parser.parse_args()
    selected = json.loads((args.models / "selected.json").read_text())
    directory = (args.models / selected["model_directory"]).resolve()
    if directory.parent != args.models.resolve():
        raise ValueError("Selected artifact path escapes model root")
    model = load_model(directory, trusted=args.trust_local_artifact)
    rows = [json.loads(line) for line in args.input.read_text().splitlines()]
    predictions = model.predict(rows)
    for row, prediction in zip(rows, predictions):
        prediction.update(bond_id=row["bond_id"], valuation_date=row["valuation_date"])
    write_json(args.output, predictions)


if __name__ == "__main__":
    main()
