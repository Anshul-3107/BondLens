"""Audit safely, or explicitly train in the project owner's terminal."""

import argparse
import json
import logging
import time
from pathlib import Path
from src.data.audit import load_development, audit_rows
from src.ml.evaluation import write_json, plots


def main() -> None:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("action", choices=("audit", "train", "plots"))
    parser.add_argument("--input", type=Path, default=Path("reports/benchmark/observations.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("reports/phase3"))
    parser.add_argument("--models", type=Path, default=Path("models/phase3"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--variants", type=int, choices=(1, 2), default=2)
    parser.add_argument(
        "--extra-validation",
        type=Path,
        help="Independent scenario declared validation before selection; never pass calibration or test files",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    started = time.perf_counter()
    if args.action == "plots":
        plots(args.output)
        return
    training, validation, manifest = load_development(args.input)
    report = dict(
        manifest=manifest,
        train=audit_rows(training),
        validation=audit_rows(validation),
        audit_seconds=time.perf_counter() - started,
        data_source="synthetic",
        findings=[
            "Weekly synthetic observations; public regime and discrete liquidity proxies simplify prediction.",
            "Repeated bond/issuer identities across temporal splits; IDs excluded from predictors.",
            "Validation stress coverage must be checked before selection.",
            "Calibration/test label distributions intentionally excluded from Phase 3 audit.",
        ],
    )
    write_json(args.output / "dataset_audit.json", report)
    logging.info("Audit saved to %s; splits=%s", args.output, manifest["splits"])
    if args.action == "audit":
        from src.ml.models import PointModel
        from src.data.features import feature_frame
        from src.ml.evaluation import evaluate, sensitivity

        observed = [row for row in validation if row["observed_transaction_price"] is not None]
        model = PointModel("dcf")
        begin = time.perf_counter()
        predictions = model.predict_frame(feature_frame(observed))
        baseline_report = evaluate(observed, predictions, training)
        baseline_report["pricing_seconds"] = time.perf_counter() - begin
        baseline_report["sensitivity"] = sensitivity(model, observed[:100])
        baseline_report["ml_status"] = "PENDING MANUAL EXECUTION"
        write_json(args.output / "baseline_validation.json", baseline_report)
    if args.action == "train":
        from src.ml.training import train_all

        extra = None
        if args.extra_validation:
            from src.data.simulation import validate_panel

            extra = [json.loads(line) for line in args.extra_validation.read_text().splitlines()]
            validate_panel(extra)
            existing = {row["issuer_id"] for row in training + validation}
            if existing & {row["issuer_id"] for row in extra}:
                raise ValueError("Extra scenario must have disjoint issuer IDs; use a distinct simulator namespace")
        train_all(training, validation, args.output, args.models, args.seed, args.device, args.variants, extra)
        logging.info("End-to-end time including loading/audit: %.3fs", time.perf_counter() - started)
        write_json(args.output / "execution.json", dict(end_to_end_seconds=time.perf_counter() - started))


if __name__ == "__main__":
    main()
