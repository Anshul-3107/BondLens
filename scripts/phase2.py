"""Generate, validate and benchmark explicitly synthetic observations."""

import argparse
import json
import platform
import os
from pathlib import Path
from time import perf_counter
from statistics import mean, median
from dataclasses import asdict

from src.data.simulation import SimulationConfig, simulate, validate_panel, chronological_split, baseline


def metrics(rows: list[dict]) -> dict:
    errors = [row["baseline_price"] - row["observed_transaction_price"] for row in rows]
    return dict(
        count=len(errors),
        mae=mean(map(abs, errors)),
        rmse=mean([x * x for x in errors]) ** 0.5,
        median_absolute_error=median(map(abs, errors)),
        mean_signed_error=mean(errors),
    )


def main() -> None:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--size", choices=("smoke", "benchmark", "stress"), default="smoke")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--input", type=Path, help="Reprice an existing observations JSONL instead of generating")
    parser.add_argument("--output", type=Path, default=Path("reports/phase2"))
    args = parser.parse_args()
    started = perf_counter()
    config = SimulationConfig(seed=args.seed)
    if args.size == "smoke":
        config = SimulationConfig(seed=args.seed, bonds=24, issuers=8, weeks=20, stress_start=12, stress_end=17)
    if args.size == "stress":
        config = SimulationConfig(
            seed=args.seed, bonds=100, issuers=20, weeks=26, stress_start=0, stress_end=26, namespace="stress"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    if args.input:
        rows = [json.loads(line) for line in args.input.read_text().splitlines()]
        truths = []
    else:
        rows, truths = simulate(config)
    validate_panel(rows)
    pricing_start = perf_counter()
    for row in rows:
        row["baseline_price"] = baseline(row)
    pricing_seconds = perf_counter() - pricing_start
    timings = []
    for _ in range(100):
        single_start = perf_counter()
        baseline(rows[0])
        timings.append(perf_counter() - single_start)
    splits = chronological_split(rows)
    observed = [row for row in rows if row["observed_transaction_price"] is not None]
    report = dict(
        data_source="synthetic",
        config=asdict(config) if not args.input else None,
        rows=len(rows),
        trades=len(observed),
        bonds=len({row["bond_id"] for row in rows}),
        environment=dict(
            python=platform.python_version(),
            platform=platform.platform(),
            processor=platform.processor(),
            logical_cpus=os.cpu_count(),
        ),
        metrics=metrics(observed),
        batch_seconds=pricing_seconds,
        rows_per_second=len(rows) / pricing_seconds,
        single_median_seconds=median(timings),
        single_p95_seconds=sorted(timings)[94],
        splits={
            name: dict(
                rows=len(part),
                trades=sum(row["observed_transaction_price"] is not None for row in part),
                start=part[0]["valuation_date"],
                end=part[-1]["valuation_date"],
            )
            for name, part in splits.items()
        },
    )
    report["groups"] = {
        field: {
            value: metrics([row for row in observed if row[field] == value])
            for value in sorted({row[field] for row in observed})
        }
        for field in ("credit_rating", "liquidity_category", "market_regime")
    }
    for filename, records in (("observations.jsonl", rows), ("simulator_truth.jsonl", truths)):
        with (args.output / filename).open("w", encoding="utf-8") as stream:
            for row in records:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
    report["elapsed_seconds"] = perf_counter() - started
    (args.output / "benchmark.json").write_text(
        json.dumps(report, indent=2, default=str, allow_nan=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "rows",
                    "trades",
                    "metrics",
                    "rows_per_second",
                    "single_median_seconds",
                    "elapsed_seconds",
                    "splits",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
