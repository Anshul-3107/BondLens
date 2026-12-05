"""Non-training Phase 6 benchmark and holdout tooling verification tests."""

import json
import numpy as np
import pytest
from src.data.simulation import SimulationConfig, simulate
from src.inference.benchmark import benchmark_bundle, evaluate_holdout
from src.inference.service import ValuationBundle
from src.ml.models import PointModel
from src.uncertainty.artifacts import SCHEMA_VERSION, UncertaintyEngine
from src.uncertainty.conformal import quantile


def _fixture_bundle() -> ValuationBundle:
    rows, _ = simulate(SimulationConfig(bonds=4, issuers=2, weeks=10, stress_start=6, stress_end=9))
    scores = np.linspace(0.5, 4.0, 40)
    levels = [0.8, 0.9, 0.95]
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "point_model": "dcf",
        "point_model_version": "bondlens-fixture-v1",
        "active_method": "standard",
        "calibration_n": 40,
        "coverage_levels": levels,
        "quantiles": {"standard": [quantile(scores, level) for level in levels]},
        "ood_enabled": False,
        "ood_threshold": None,
        "point_fingerprint": "fixture-point",
        "runtime_fingerprint": "fixture-runtime",
        "known_bonds": sorted({row["bond_id"] for row in rows}),
        "known_issuers": sorted({row["issuer_id"] for row in rows}),
        "partitions": {"test": {"start": "2022-03-01", "end": "2022-03-14", "snapshots": 8}},
    }
    return ValuationBundle(UncertaintyEngine(PointModel("dcf"), metadata, detector=None))


def test_benchmark_bundle_without_label_evaluation(tmp_path):
    rows, _ = simulate(SimulationConfig(bonds=4, issuers=2, weeks=10, stress_start=6, stress_end=9))
    for row in rows:
        row["observed_transaction_price"] = "MUST_NOT_BE_READ"
    sample_file = tmp_path / "smoke.jsonl"
    sample_file.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")

    with pytest.raises(ValueError, match="trusted=True"):
        benchmark_bundle(sample_file, tmp_path / "out_untrusted", trusted=False)

    out_dir = tmp_path / "bench_out"
    report = benchmark_bundle(
        sample_file,
        out_dir,
        bundle=_fixture_bundle(),
        batch_sizes=(1, 5, 20),
        single_iterations=5,
    )
    assert report["sample_rows"] == len(rows)
    assert report["under_180s_gate"] is True
    assert [item["batch_size"] for item in report["batch_scaling"]] == [1, 5, 20]
    assert (out_dir / "performance_benchmark.json").exists()
    assert (out_dir / "sample_predictions.json").exists()


def test_evaluate_holdout_guards_and_fresh_disjoint_execution(tmp_path):
    bundle = _fixture_bundle()
    with pytest.raises(ValueError, match="authorize_final_evaluation"):
        evaluate_holdout(tmp_path / "denied", bundle=bundle, trusted=True)

    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(ValueError, match="write-once"):
        evaluate_holdout(existing, bundle=bundle, trusted=True, authorize_final_evaluation=True)

    # Overlapping issuer namespace must fail.
    with pytest.raises(ValueError, match="overlap"):
        evaluate_holdout(
            tmp_path / "overlap",
            bundle=bundle,
            trusted=True,
            authorize_final_evaluation=True,
            namespace="main",
            bonds=4,
            issuers=2,
            weeks=12,
            stress_start=4,
            stress_end=8,
        )

    out_dir = tmp_path / "fresh_eval"
    report = evaluate_holdout(
        out_dir,
        bundle=bundle,
        trusted=True,
        authorize_final_evaluation=True,
        seed=77,
        bonds=6,
        issuers=3,
        weeks=12,
        stress_start=4,
        stress_end=8,
        namespace="holdout_test",
    )
    assert report["evaluation_mode"] == "fresh_holdout"
    assert report["start_date"] > "2022-03-14"
    assert report["trades_evaluated"] > 0
    assert "0.9" in report["interval_metrics"]
    assert "unseen" in report["interval_metrics"]["0.9"]["groups"]["issuer"]
    assert "seen" not in report["interval_metrics"]["0.9"]["groups"]["issuer"]
    assert (out_dir / "final_evaluation.json").exists()
    assert (out_dir / "final_predictions.csv").exists()
    assert (out_dir / "holdout_observations.jsonl").exists()
    assert (out_dir / "holdout_truth.jsonl").exists()
