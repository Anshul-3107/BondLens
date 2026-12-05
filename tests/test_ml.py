"""Non-fitting contracts plus explicitly opted-in fitting tests."""

from copy import deepcopy
import json
import numpy as np
import pytest
from src.data.simulation import SimulationConfig, simulate, chronological_split
from src.data.features import feature_frame, FEATURES, targets
from src.data.audit import load_development
from src.ml.models import PointModel, candidate, save_model, load_model
from src.ml.evaluation import sensitivity


@pytest.fixture
def rows():
    return simulate(SimulationConfig(bonds=12, issuers=4, weeks=20, stress_start=12, stress_end=17))[0]


def test_feature_allowlist_and_normalization(rows):
    a = feature_frame(rows[:2])
    changed = deepcopy(rows[:2])
    for row in changed:
        row.update(observed_transaction_price=-1, baseline_price=123456, hazard=1000, issuer_risk=1000)
    assert a.equals(feature_frame(changed))
    assert list(a) == FEATURES
    assert not {"bond_id", "issuer_id", "observed_transaction_price"} & set(a)
    row = deepcopy(rows[0])
    for field in ("face_value", "historical_trading_volume", "last_observed_price"):
        if row[field] is not None:
            row[field] *= 10
    np.testing.assert_allclose(
        a.select_dtypes("number").iloc[0], feature_frame([row]).select_dtypes("number").iloc[0], equal_nan=True
    )


def test_missing_and_invalid(rows):
    row = deepcopy(rows[0])
    row["sector"] = None
    assert feature_frame([row]).sector.isna().all()
    row["sector"] = "Unseen sector"
    assert feature_frame([row]).sector.iloc[0] == "Unseen sector"
    for invalid in (float("nan"), float("inf"), "1", True):
        row["market_volatility"] = invalid
        with pytest.raises(ValueError):
            feature_frame([row])


def test_baseline_prediction_and_sensitivity(rows):
    model = PointModel("dcf")
    result = model.predict(rows[:3])
    assert result == [model.predict([row])[0] for row in rows[:3]]
    for row, prediction in zip(rows, result):
        assert prediction["price"] == pytest.approx(prediction["normalized_price"] * row["face_value"] / 100)
    report = sensitivity(model, rows[:5])
    assert all(report[key]["violations"] == 0 for key in ("rates", "credit", "liquidity", "coupon"))


def test_held_out_isolation(rows, tmp_path):
    splits = chronological_split(rows)
    held = {row["valuation_date"] for name in ("calibration", "test") for row in splits[name]}
    for row in rows:
        if row["valuation_date"] in held:
            row["observed_transaction_price"] = "FORBIDDEN"
    path = tmp_path / "rows.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows))
    train, val, manifest = load_development(path)
    assert train == splits["train"] and val == splits["validation"]
    assert manifest["total_rows"] == len(rows)


def test_residual_reconstruction_without_fit(rows):
    class Identity:
        def transform(self, frame):
            return frame

    class Constant:
        def predict(self, frame):
            return np.full(len(frame), 2.0)

    frame = feature_frame(rows[:2])
    model = PointModel("hybrid", Identity(), Constant())
    np.testing.assert_allclose(model.predict_frame(frame), frame.baseline_100 + 2)


def test_transaction_type_validation(rows):
    from src.data.simulation import validate_panel

    for field in ("observed_transaction_price", "transaction_volume"):
        changed = deepcopy(rows)
        traded = next(row for row in changed if row["observed_transaction_price"] is not None)
        traded[field] = "invalid"
        with pytest.raises(ValueError):
            validate_panel(changed)


def test_metadata_json_and_import_safety(tmp_path):
    from src.ml.evaluation import write_json
    from src.ml.training import select_model
    from scripts.phase3 import main

    assert callable(main) and callable(select_model)
    write_json(tmp_path / "metadata.json", {"missing": float("nan")})
    assert json.loads((tmp_path / "metadata.json").read_text()) == {"missing": None}


@pytest.mark.training
@pytest.mark.parametrize("name", ["ridge", "forest", "xgboost", "hybrid"])
def test_manual_fit_persistence_determinism(name, rows, tmp_path):
    from src.ml.training import fit_candidate

    splits = chronological_split(rows)
    train = [row for row in splits["train"] if row["observed_transaction_price"] is not None]
    val = [row for row in splits["validation"] if row["observed_transaction_price"] is not None]
    x, y = feature_frame(train), targets(train)
    v, vy = feature_frame(val), targets(val)
    model = candidate(name, 42, "cpu")
    if name != "ridge":
        model.estimator.set_params(n_estimators=8)
    fit_candidate(model, x, y, v, vy)
    predicted = model.predict_frame(v)
    assert np.isfinite(predicted).all()
    assert model.transform.named_transformers_["numeric"].named_steps["impute"].statistics_[0] == np.median(
        x.coupon_rate
    )
    before = model.transform.named_transformers_["numeric"].named_steps["impute"].statistics_.copy()
    unseen = v.copy()
    unseen["sector"] = "UNSEEN"
    unseen["last_price_100"] = np.nan
    assert np.isfinite(model.predict_frame(unseen)).all()
    np.testing.assert_array_equal(
        before, model.transform.named_transformers_["numeric"].named_steps["impute"].statistics_
    )
    np.testing.assert_allclose(predicted, model.predict_frame(v[list(reversed(v.columns))]))
    save_model(model, tmp_path / name, {"target": "clean/100"})
    with pytest.raises(ValueError):
        load_model(tmp_path / name)
    restored = load_model(tmp_path / name, trusted=True)
    np.testing.assert_allclose(predicted, restored.predict_frame(v), rtol=1e-7, atol=1e-8)
    other = candidate(name, 42, "cpu")
    if name != "ridge":
        other.estimator.set_params(n_estimators=8)
    fit_candidate(other, x, y, v, vy)
    np.testing.assert_allclose(predicted, other.predict_frame(v), rtol=1e-7, atol=1e-8)
