"""Phase 4 owner-operated build, verification and diagnostic plotting."""

import argparse
import logging
from pathlib import Path
from src.uncertainty.data import inventory


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("action", choices=("inventory", "build", "verify", "reports"))
    parser.add_argument("--input", type=Path, default=Path("reports/benchmark/observations.jsonl"))
    parser.add_argument("--point", type=Path, default=Path("models/phase3/dcf"))
    parser.add_argument("--artifacts", type=Path, default=Path("models/phase4"))
    parser.add_argument("--reports", type=Path, default=Path("reports/phase4"))
    parser.add_argument("--coverage", type=float, nargs="+", default=[0.8, 0.9, 0.95, 0.99])
    parser.add_argument("--method", choices=("standard", "adaptive_fixed"), default="standard")
    parser.add_argument("--no-ood", action="store_true")
    parser.add_argument("--ood-acceptance", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trust-local-artifacts", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.action == "inventory":
        print(inventory(args.input))
    elif args.action == "reports":
        from src.uncertainty.workflow import report_plots

        report_plots(args.reports)
    else:
        if not args.trust_local_artifacts:
            parser.error("build and verify require --trust-local-artifacts for your local joblib files")
        if args.action == "build":
            from src.uncertainty.workflow import build

            build(
                args.input,
                args.point,
                args.artifacts,
                args.reports,
                coverages=args.coverage,
                method=args.method,
                ood=not args.no_ood,
                acceptance=args.ood_acceptance,
                seed=args.seed,
            )
        else:
            from src.uncertainty.artifacts import load_artifacts

            engine = load_artifacts(args.artifacts, args.point, trusted=True)
            print("Compatible frozen DCF and Phase 4 artifacts", engine.metadata["point_fingerprint"])


if __name__ == "__main__":
    main()
