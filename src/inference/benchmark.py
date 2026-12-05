"""CPU performance benchmarking, sample gate checks, and authorized holdout evaluation."""
import json
import os
from pathlib import Path
import platform
import time
import tracemalloc
import numpy as np
import pandas as pd
from src.data.features import targets
from src.data.simulation import SimulationConfig, simulate, validate_panel
from src.inference.schemas import BondValuationRequest
from src.inference.service import ValuationBundle, load_valuation_bundle
from src.ml.evaluation import evaluate as point_evaluate, write_json
from src.uncertainty.data import fingerprint, inventory
from src.uncertainty.evaluation import interval_metrics, subgroup_metrics


def environment_info() -> dict:
    """Capture host CPU, platform, Python version, and thread-count settings."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "thread_env": {
            key: os.environ.get(key)
            for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        },
    }


def _strip_labels(rows: list[dict]) -> list[dict]:
    excluded = {"observed_transaction_price", "transaction_volume", "baseline_price"}
    return [{k: v for k, v in row.items() if k not in excluded} for row in rows]


def _requests_from_rows(rows: list[dict]) -> list[BondValuationRequest]:
    return [BondValuationRequest.model_validate(row) for row in _strip_labels(rows)]


def benchmark_bundle(
    sample_path: Path,
    output_dir: Path,
    uncertainty_dir: Path = Path("models/phase4"),
    point_dir: Path = Path("models/phase3/dcf"),
    *,
    trusted: bool = False,
    bundle: ValuationBundle | None = None,
    batch_sizes: tuple[int, ...] = (1, 10, 50, 100, 480, 1000),
    single_iterations: int = 50,
    seed: int = 42,
) -> dict:
    """Measure cold load, warmed singleton/batch latency, memory, and 180s sample gate without label access."""
    if not trusted and bundle is None:
        raise ValueError("Benchmarking local artifacts requires trusted=True")
    if single_iterations < 5:
        raise ValueError("single_iterations must be at least 5")

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_rows = [json.loads(line) for line in sample_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not raw_rows:
        raise ValueError("Sample file contains no observations")
    requests = _requests_from_rows(raw_rows)

    # 1. Measure un-instrumented CPU cold load and inference timings (no tracemalloc distortion).
    cold_start = time.perf_counter()
    active_bundle = load_valuation_bundle(uncertainty_dir, point_dir, trusted=True) if bundle is None else bundle
    cold_load_seconds = time.perf_counter() - cold_start

    first_start = time.perf_counter()
    first_result = active_bundle.predict_single(requests[0])
    cold_first_prediction_seconds = time.perf_counter() - first_start

    single_latencies = []
    for index in range(single_iterations):
        req = requests[index % len(requests)]
        t0 = time.perf_counter()
        active_bundle.predict_single(req)
        single_latencies.append(time.perf_counter() - t0)

    # FastAPI TestClient warmed latency (HTTP JSON parse + Pydantic + inference + JSON serialize).
    from fastapi.testclient import TestClient
    from src.api.app import create_app

    api_latencies = []
    sample_dicts = _strip_labels(raw_rows)
    with TestClient(create_app(bundle=active_bundle)) as client:
        for index in range(min(single_iterations, 25)):
            payload = sample_dicts[index % len(sample_dicts)]
            t0 = time.perf_counter()
            resp = client.post("/v1/predict/single", json=payload)
            api_latencies.append(time.perf_counter() - t0)
            if resp.status_code != 200:
                raise ValueError(f"API benchmark request failed with {resp.status_code}")

    scaling = []
    for size in batch_sizes:
        if size <= 0:
            raise ValueError("Batch sizes must be positive")
        batch = [requests[i % len(requests)] for i in range(size)]
        t0 = time.perf_counter()
        results = active_bundle.predict_batch(batch)
        elapsed = time.perf_counter() - t0
        assert len(results) == size
        scaling.append(
            {
                "batch_size": size,
                "elapsed_seconds": elapsed,
                "rows_per_second": size / elapsed if elapsed else None,
                "ms_per_row": (elapsed / size) * 1000,
            }
        )

    # Full end-to-end un-instrumented sample gate: read JSONL -> validate -> value -> serialize JSON output.
    sample_output = output_dir / "sample_predictions.json"
    e2e_start = time.perf_counter()
    loaded_rows = [json.loads(line) for line in sample_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    e2e_requests = _requests_from_rows(loaded_rows)
    e2e_results = active_bundle.predict_batch(e2e_requests)
    payload = [item.model_dump(mode="json") for item in e2e_results]
    sample_output.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    end_to_end_sample_seconds = time.perf_counter() - e2e_start

    # Consistency check: batch item 0 matches cold singleton result.
    assert e2e_results[0].model_dump(mode="json") == first_result.model_dump(mode="json")

    # 2. Separate memory profiling pass with tracemalloc so allocation tracing never slows timed latency.
    tracemalloc.start()
    tracemalloc.reset_peak()
    mem_bundle = load_valuation_bundle(uncertainty_dir, point_dir, trusted=True) if bundle is None else active_bundle
    mem_bundle.predict_single(requests[0])
    _, cold_peak_bytes = tracemalloc.get_traced_memory()
    for entry in scaling:
        size = entry["batch_size"]
        tracemalloc.reset_peak()
        mem_bundle.predict_batch([requests[i % len(requests)] for i in range(size)])
        _, batch_peak = tracemalloc.get_traced_memory()
        entry["peak_traced_mib"] = batch_peak / (1024 * 1024)
    tracemalloc.reset_peak()
    mem_rows = [json.loads(line) for line in sample_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    mem_results = mem_bundle.predict_batch(_requests_from_rows(mem_rows))
    _ = json.dumps([item.model_dump(mode="json") for item in mem_results], indent=2, allow_nan=False)
    _, e2e_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    report = {
        "benchmark_type": "serving_performance_no_label_evaluation",
        "seed": seed,
        "sample_input": str(sample_path),
        "sample_rows": len(requests),
        "environment": environment_info(),
        "bundle_health": active_bundle.health().model_dump(mode="json"),
        "cold_bundle_load_seconds": cold_load_seconds,
        "cold_first_prediction_seconds": cold_first_prediction_seconds,
        "cold_startup_plus_first_seconds": cold_load_seconds + cold_first_prediction_seconds,
        "cold_peak_traced_mib": cold_peak_bytes / (1024 * 1024),
        "warm_singleton_iterations": single_iterations,
        "warm_singleton_median_ms": float(np.median(single_latencies) * 1000),
        "warm_singleton_p95_ms": float(np.percentile(single_latencies, 95) * 1000),
        "warm_api_single_median_ms": float(np.median(api_latencies) * 1000),
        "warm_api_single_p95_ms": float(np.percentile(api_latencies, 95) * 1000),
        "batch_scaling": scaling,
        "end_to_end_sample_seconds": end_to_end_sample_seconds,
        "end_to_end_peak_traced_mib": e2e_peak_bytes / (1024 * 1024),
        "sample_gate_limit_seconds": 180.0,
        "under_180s_gate": end_to_end_sample_seconds < 180.0,
        "sample_predictions_file": str(sample_output),
    }
    write_json(output_dir / "performance_benchmark.json", report)
    return report


def _extract_interval_arrays(responses, coverage: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lower, upper, review, ood = [], [], [], []
    for item in responses:
        match = next((bound for bound in item.intervals if bound.coverage == coverage), None)
        if match is None:
            raise ValueError(f"Missing coverage {coverage} in prediction intervals")
        if match.status == "unbounded":
            lower.append(-np.inf)
            upper.append(np.inf)
        else:
            lower.append(float(match.lower_100))
            upper.append(float(match.upper_100))
        review.append(item.status == "review_required")
        ood.append(bool(item.ood))
    return (
        np.asarray(lower, dtype=float),
        np.asarray(upper, dtype=float),
        np.asarray(review, dtype=bool),
        np.asarray(ood, dtype=bool),
    )


def evaluate_holdout(
    output_dir: Path,
    *,
    mode: str = "fresh_holdout",
    input_path: Path = Path("reports/benchmark/observations.jsonl"),
    uncertainty_dir: Path = Path("models/phase4"),
    point_dir: Path = Path("models/phase3/dcf"),
    trusted: bool = False,
    authorize_final_evaluation: bool = False,
    bundle: ValuationBundle | None = None,
    seed: int = 2026,
    bonds: int = 300,
    issuers: int = 30,
    weeks: int = 26,
    stress_start: int = 12,
    stress_end: int = 20,
    namespace: str = "holdout2026",
) -> dict:
    """Owner-authorized one-time final evaluation on a fresh locked holdout or existing test split."""
    if not authorize_final_evaluation:
        raise ValueError("Final test evaluation requires explicit authorize_final_evaluation=True")
    if not trusted and bundle is None:
        raise ValueError("Evaluating local artifacts requires trusted=True")
    if output_dir.exists():
        raise ValueError("Choose a new output directory; final evaluation reports are write-once")

    active_bundle = load_valuation_bundle(uncertainty_dir, point_dir, trusted=True) if bundle is None else bundle
    known_bonds = set(active_bundle.metadata.get("known_bonds", []))
    known_issuers = set(active_bundle.metadata.get("known_issuers", []))
    partitions = active_bundle.metadata.get("partitions", {})
    prior_end = max((part["end"] for part in partitions.values()), default="2023-12-25")

    if mode == "fresh_holdout":
        # Strictly later dates and disjoint unseen issuers from development/calibration splits.
        start_date = pd.Timestamp(prior_end).date() + pd.Timedelta(days=7)
        config = SimulationConfig(
            seed=seed,
            bonds=bonds,
            issuers=issuers,
            weeks=weeks,
            start=start_date,
            stress_start=stress_start,
            stress_end=stress_end,
            namespace=namespace,
        )
        all_rows, truths = simulate(config)
        validate_panel(all_rows)
        holdout_issuers = {row["issuer_id"] for row in all_rows}
        if known_issuers & holdout_issuers:
            raise ValueError("Fresh holdout issuers overlap training issuers; pick a distinct namespace")
        observed = [row for row in all_rows if row["observed_transaction_price"] is not None]
        source_note = "FRESH LOCKED SYNTHETIC HOLDOUT; generated post-freeze with disjoint dates and unseen issuers"
        exposure_caveat = "Independent of Phase 2-4 data; synthetic dynamics only."
    elif mode == "benchmark_test":
        manifest = inventory(input_path)
        test_bounds = manifest["test"]
        all_rows = [
            json.loads(line)
            for line in input_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        test_rows = [row for row in all_rows if test_bounds["start"] <= row["valuation_date"] <= test_bounds["end"]]
        validate_panel(all_rows)
        truths = []
        observed = [row for row in test_rows if row["observed_transaction_price"] is not None]
        config = None
        source_note = "EXISTING BENCHMARK TEST PARTITION"
        exposure_caveat = (
            "Phase 2 previously published baseline diagnostics across all benchmark timestamps including this period; "
            "treat fresh_holdout as the unexposed independent evaluation."
        )
    else:
        raise ValueError("mode must be 'fresh_holdout' or 'benchmark_test'")

    if not observed:
        raise ValueError("No observed trades available in evaluation dataset")

    started = time.perf_counter()
    requests = _requests_from_rows(observed)
    responses = active_bundle.predict_batch(requests)
    inference_seconds = time.perf_counter() - started

    if any(not item.supported or item.normalized_price is None for item in responses):
        raise ValueError("Holdout evaluation encountered unsupported or failed predictions")

    predicted_100 = np.asarray([item.normalized_price for item in responses], dtype=float)
    actual_100 = targets(observed)
    # Preserve exact known_bonds and known_issuers membership for generalization slices.
    train_refs = [{"bond_id": bid, "issuer_id": ""} for bid in known_bonds] + [
        {"bond_id": "", "issuer_id": iid} for iid in known_issuers
    ]
    point_metrics = point_evaluate(observed, predicted_100, train_refs)

    interval_summary = {}
    csv_columns = {
        "bond_id": [row["bond_id"] for row in observed],
        "issuer_id": [row["issuer_id"] for row in observed],
        "valuation_date": [row["valuation_date"] for row in observed],
        "credit_rating": [row["credit_rating"] for row in observed],
        "liquidity_category": [row["liquidity_category"] for row in observed],
        "market_regime": [row["market_regime"] for row in observed],
        "actual_100": actual_100,
        "predicted_100": predicted_100,
    }
    for level in active_bundle.metadata["coverage_levels"]:
        lower, upper, review, ood = _extract_interval_arrays(responses, float(level))
        tag = str(int(round(float(level) * 100)))
        csv_columns[f"lower_{tag}"] = lower
        csv_columns[f"upper_{tag}"] = upper
        interval_summary[str(float(level))] = {
            "all": interval_metrics(actual_100, lower, upper, float(level), review, ood),
            "groups": subgroup_metrics(
                observed,
                actual_100,
                lower,
                upper,
                float(level),
                review,
                ood,
                known_bonds,
                known_issuers,
            ),
        }

    output_dir.mkdir(parents=True, exist_ok=False)
    if mode == "fresh_holdout":
        with (output_dir / "holdout_observations.jsonl").open("w", encoding="utf-8") as stream:
            for row in all_rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        with (output_dir / "holdout_truth.jsonl").open("w", encoding="utf-8") as stream:
            for truth in truths:
                stream.write(json.dumps(truth, allow_nan=False) + "\n")

    # Export flat predictions CSV for auditability.
    csv_columns.update(
        {
            "status": [item.status for item in responses],
            "ood": [bool(item.ood) for item in responses],
            "review": [item.status == "review_required" for item in responses],
            "anomaly_score": [item.anomaly_score for item in responses],
            "reason_codes": [";".join(item.reason_codes) for item in responses],
        }
    )
    pd.DataFrame(csv_columns).to_csv(output_dir / "final_predictions.csv", index=False)

    report = {
        "evaluation_mode": mode,
        "label": source_note,
        "exposure_caveat": exposure_caveat,
        "environment": environment_info(),
        "bundle_health": active_bundle.health().model_dump(mode="json"),
        "dataset_fingerprint": fingerprint(observed),
        "rows_total": len(all_rows) if mode == "fresh_holdout" else len(test_rows),
        "trades_evaluated": len(observed),
        "start_date": min(row["valuation_date"] for row in observed),
        "end_date": max(row["valuation_date"] for row in observed),
        "inference_seconds": inference_seconds,
        "rows_per_second": len(observed) / inference_seconds if inference_seconds else None,
        "point_metrics": point_metrics,
        "interval_metrics": interval_summary,
    }
    write_json(output_dir / "final_evaluation.json", report)
    return report
