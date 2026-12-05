"""Mathematical tests never create calibration artifacts or fit estimators."""

from copy import deepcopy
from fractions import Fraction
from math import ceil
import json
import numpy as np
import pytest
from hypothesis import given, strategies as st
from src.uncertainty.conformal import scores, quantile, intervals, scale_values
from src.uncertainty.evaluation import interval_metrics
from src.uncertainty.data import inventory, load_partitions, fingerprint
from src.uncertainty.artifacts import (
    UncertaintyEngine,
    validate_metadata,
    point_fingerprint,
    runtime_fingerprint,
    SCHEMA_VERSION,
    PREPROCESSING,
)
from src.data.features import FEATURES, feature_frame
from src.ml.models import PointModel
from src.data.simulation import simulate, SimulationConfig


@pytest.mark.parametrize(
    "n,coverage,rank", [(9, 0.9, 9), (19, 0.95, 19), (99, 0.99, 99), (4, 0.8, 4), (8, 0.9, 9), (18, 0.95, 19)]
)
def test_exact_rank(n, coverage, rank):
    record = quantile(list(range(n)), coverage)
    assert record["rank"] == rank
    assert record["radius"] == (rank - 1 if rank <= n else None)
    lower, upper = intervals([100.0], record)
    if rank > n:
        assert lower[0] == -np.inf and upper[0] == np.inf


@pytest.mark.parametrize("value", [0, 1, -0.1, 1.1, True, None, float("nan"), float("inf")])
def test_invalid_level(value):
    with pytest.raises(ValueError):
        quantile([1, 2], value)


@pytest.mark.parametrize("values", [[], [np.nan], [np.inf], [-1], [[1, 2]], [True], ["1"]])
def test_invalid_scores(values):
    with pytest.raises(ValueError):
        quantile(values, 0.9)


def test_scores_shape_scale_and_zero():
    assert quantile([0] * 19, 0.95)["radius"] == 0
    assert quantile([2] * 19, 0.95)["radius"] == 2
    np.testing.assert_array_equal(scores([5, 7], [3, 3], [2, 2]), [1, 2])
    for scale in ([0, 1], [-1, 1], [np.nan, 1], [np.inf, 1], [1]):
        with pytest.raises(ValueError):
            scores([1, 2], [1, 2], scale)
    with pytest.raises(ValueError):
        scores([1], [1, 2])
    with pytest.raises(ValueError):
        intervals([np.inf], quantile([0] * 19, 0.9))


@given(st.lists(st.floats(min_value=0, max_value=1000, allow_nan=False), min_size=1, max_size=200))
def test_order_statistics_and_nesting(values):
    previous = -1
    for level in (0.8, 0.9, 0.95, 0.99):
        record = quantile(values, level)
        rank = ceil((len(values) + 1) * Fraction(str(level)))
        radius = record["radius"] if record["radius"] is not None else np.inf
        assert radius == (sorted(values)[rank - 1] if rank <= len(values) else np.inf)
        assert radius >= previous
        previous = radius
        batch = intervals([100, 120], record, [1, 2])
        single = intervals([120], record, [2])
        assert batch[0][1] == single[0][0] and batch[1][1] == single[1][0]


def test_metric_reference():
    result = interval_metrics([0, 2, 4], [1, 1, 1], [3, 3, 3], 0.8, [True, False, False], [True, False, False])
    assert result["empirical_coverage"] == pytest.approx(1 / 3)
    assert result["accepted_coverage"] == 0.5
    assert result["winkler_score"] == pytest.approx((12 + 2 + 12) / 3)
    assert result["mean_width"] == 2
    unbounded = interval_metrics([1], [-np.inf], [np.inf], 0.99, [True], [False])
    assert unbounded["empirical_coverage"] == 1 and unbounded["unbounded_count"] == 1
    assert unbounded["accepted_coverage"] is None


def test_partition_isolation(tmp_path):
    rows, _ = simulate(SimulationConfig(bonds=4, issuers=2, weeks=20, stress_start=12, stress_end=16))
    path = tmp_path / "panel.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows))
    manifest = inventory(path)
    expected = load_partitions(path, manifest)
    for row in rows:
        if row["valuation_date"] >= manifest["calibration"]["start"]:
            row["observed_transaction_price"] = "FORBIDDEN"
    path.write_text("\n".join(json.dumps(row) for row in rows))
    assert load_partitions(path, manifest) == expected
    assert (
        manifest["train"]["end"]
        < manifest["validation"]["start"]
        < manifest["calibration"]["start"]
        < manifest["test"]["start"]
    )
    duplicate = deepcopy(rows[0])
    rows.insert(0, duplicate)
    path.write_text("\n".join(json.dumps(row) for row in rows))
    with pytest.raises(ValueError):
        load_partitions(path, inventory(path))


def test_combined_without_artifact_or_fit():
    rows, _ = simulate(SimulationConfig(bonds=4, issuers=2, weeks=10))
    metadata = dict(active_method="standard", quantiles={"standard": [quantile([1] * 19, 0.95)]})
    engine = UncertaintyEngine(PointModel("dcf"), metadata)
    batch = engine.predict(rows[:2])
    assert batch == [engine.predict([row])[0] for row in rows[:2]]
    assert batch[0]["intervals"][0]["upper_100"] - batch[0]["intervals"][0]["lower_100"] == pytest.approx(2)
    assert engine.predict([{}])[0]["status"] == "invalid_input"
    assert np.all(scale_values(feature_frame(rows[:2]), "adaptive_fixed") > 0)


def test_metadata_mismatch_without_artifact_generation():
    from pathlib import Path

    point = Path("models/phase3/dcf")
    if not point.exists():
        pytest.skip("Local frozen DCF unavailable")
    metadata = dict(
        schema_version=SCHEMA_VERSION,
        features=FEATURES,
        preprocessing=PREPROCESSING,
        runtime_fingerprint=runtime_fingerprint(),
        point_model="dcf",
        point_fingerprint=point_fingerprint(point),
        versions={},
        active_method="standard",
        coverage_levels=[0.9, 0.95],
        calibration_n=19,
        quantiles={"standard": [quantile([1] * 19, 0.9), quantile([1] * 19, 0.95)]},
    )
    validate_metadata(metadata, point)
    for key, value in (("point_fingerprint", "bad"), ("features", []), ("preprocessing", "bad")):
        bad = deepcopy(metadata)
        bad[key] = value
        with pytest.raises(ValueError):
            validate_metadata(bad, point)


def test_report_plots_degenerate_histograms(tmp_path):
    from src.uncertainty.workflow import report_plots

    rows = [
        "method,coverage,bond_id,valuation_date,actual,predicted,lower,upper,width,score,covered,ood,anomaly_score,liquidity_category,market_regime",
        "standard,0.8,b1,2023-05-22,95.0,90.0,74.90095884034653,105.09904115965346,30.198082319306927,5.0,True,False,0.5,high,normal",
        "standard,0.8,b2,2023-05-22,96.0,91.0,75.90095884034654,106.09904115965347,30.19808231930693,5.0,True,False,0.5,moderate,stress",
        "standard,0.9,b1,2023-05-22,95.0,90.0,-inf,inf,inf,5.0,True,False,0.5,high,normal",
        "standard,0.9,b2,2023-05-22,96.0,91.0,-inf,inf,inf,5.0,True,False,0.5,moderate,stress",
    ]
    (tmp_path / "calibration_diagnostics.csv").write_text("\n".join(rows), encoding="utf-8")
    report_plots(tmp_path)
    assert (tmp_path / "calibration_diagnostics.png").exists()
    (tmp_path / "calibration_diagnostics.csv").write_text("\n".join([rows[0], rows[3], rows[4]]), encoding="utf-8")
    report_plots(tmp_path)
    assert (tmp_path / "calibration_diagnostics.png").exists()


def test_ood_score_with_missing_history_without_fit():
    from src.data.features import NUMERIC, CATEGORICAL
    from src.uncertainty.ood import OODDetector

    class Identity:
        def transform(self, frame):
            return frame

    class DummyForest:
        def score_samples(self, x):
            return np.full(len(x), -0.4)

    rows, _ = simulate(SimulationConfig(bonds=4, issuers=2, weeks=10))
    frame = feature_frame(rows[:2])
    assert all(frame[col].dtype.kind == "f" for col in NUMERIC)
    detector = OODDetector(
        Identity(),
        DummyForest(),
        0.5,
        {col: -1e6 for col in NUMERIC},
        {col: 1e6 for col in NUMERIC},
        {col: set(frame[col].dropna()) for col in CATEGORICAL},
    )
    scored = detector.score(frame)
    assert len(scored) == 2 and not any(item["ood"] for item in scored)
    assert all("missing:days_since_last_trade" in item["data_quality_warnings"] for item in scored)
    object_frame = frame.copy()
    object_frame["days_since_last_trade"] = np.array([None, None], dtype=object)
    assert detector.score(object_frame) == scored


@pytest.mark.training
def test_manual_workflow_and_reload(tmp_path):
    from src.ml.models import save_model
    from src.uncertainty.workflow import build
    from src.uncertainty.artifacts import load_artifacts

    rows, _ = simulate(SimulationConfig(bonds=12, issuers=4, weeks=20, stress_start=12, stress_end=16))
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text("\n".join(json.dumps(row) for row in rows))
    manifest = inventory(dataset)
    parts = load_partitions(dataset, manifest)
    observed = [row for row in parts["train"] if row["observed_transaction_price"] is not None]
    point = tmp_path / "point"
    save_model(PointModel("dcf"), point, dict(model_version="fixture", dataset_fingerprint=fingerprint(observed)))
    build(dataset, point, tmp_path / "artifacts", tmp_path / "reports", method="adaptive_fixed")
    engine = load_artifacts(tmp_path / "artifacts", point, trusted=True)
    result = engine.predict(rows[:2])
    assert result == [engine.predict([row])[0] for row in rows[:2]]
    frame = feature_frame(rows[:2])
    assert engine.detector.score(frame) == engine.detector.score(frame[list(reversed(FEATURES))])
    assert engine.metadata["calibration_n"] > 0
    bad = json.loads((tmp_path / "artifacts/metadata.json").read_text())
    bad["point_fingerprint"] = "bad"
    (tmp_path / "artifacts/metadata.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        load_artifacts(tmp_path / "artifacts", point, trusted=True)
