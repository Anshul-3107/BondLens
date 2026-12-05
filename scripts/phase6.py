"""Phase 6 CPU performance benchmarking and owner-authorized final holdout evaluation."""

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("action", choices=("benchmark", "evaluate-holdout"))
    parser.add_argument("--sample", type=Path, default=Path("data/sample/smoke/observations.jsonl"))
    parser.add_argument("--input", type=Path, default=Path("reports/benchmark/observations.jsonl"))
    parser.add_argument("--artifacts", type=Path, default=Path("models/phase4"))
    parser.add_argument("--point", type=Path, default=Path("models/phase3/dcf"))
    parser.add_argument("--output", type=Path, default=Path("reports/phase6"))
    parser.add_argument("--mode", choices=("fresh_holdout", "benchmark_test"), default="fresh_holdout")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--trust-local-artifacts", action="store_true")
    parser.add_argument("--authorize-final-evaluation", action="store_true")
    args = parser.parse_args()

    if args.threads <= 0:
        parser.error("--threads must be positive")
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = str(args.threads)

    if not args.trust_local_artifacts:
        parser.error("Phase 6 requires --trust-local-artifacts for loading local joblib artifacts")

    from src.inference.benchmark import benchmark_bundle, evaluate_holdout

    if args.action == "benchmark":
        report = benchmark_bundle(
            args.sample,
            args.output,
            args.artifacts,
            args.point,
            trusted=True,
            single_iterations=args.iterations,
            seed=args.seed,
        )
        summary = {
            "cold_bundle_load_seconds": report["cold_bundle_load_seconds"],
            "cold_first_prediction_seconds": report["cold_first_prediction_seconds"],
            "warm_singleton_median_ms": report["warm_singleton_median_ms"],
            "warm_singleton_p95_ms": report["warm_singleton_p95_ms"],
            "warm_api_single_median_ms": report["warm_api_single_median_ms"],
            "warm_api_single_p95_ms": report["warm_api_single_p95_ms"],
            "end_to_end_sample_seconds": report["end_to_end_sample_seconds"],
            "end_to_end_peak_traced_mib": report["end_to_end_peak_traced_mib"],
            "under_180s_gate": report["under_180s_gate"],
        }
        print(json.dumps(summary, indent=2))
        return

    if not args.authorize_final_evaluation:
        parser.error("Final test evaluation requires explicit --authorize-final-evaluation per AGENTS.md")

    report = evaluate_holdout(
        args.output,
        mode=args.mode,
        input_path=args.input,
        uncertainty_dir=args.artifacts,
        point_dir=args.point,
        trusted=True,
        authorize_final_evaluation=True,
        seed=args.seed,
    )
    summary = {
        "evaluation_mode": report["evaluation_mode"],
        "trades_evaluated": report["trades_evaluated"],
        "normalized_mae": report["point_metrics"]["normalized"]["mae"],
        "normalized_rmse": report["point_metrics"]["normalized"]["rmse"],
        "inference_seconds": report["inference_seconds"],
        "coverage_90": report["interval_metrics"].get("0.9", {}).get("all", {}),
        "coverage_95": report["interval_metrics"].get("0.95", {}).get("all", {}),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
