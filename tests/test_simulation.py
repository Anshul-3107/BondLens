from dataclasses import replace
from copy import deepcopy
import pytest
from src.data.simulation import SimulationConfig, simulate, validate_panel, chronological_split, ML_FEATURES


CONFIG = SimulationConfig(bonds=12, issuers=4, weeks=20, stress_start=10, stress_end=15)


def test_reproducibility_and_integrity():
    rows, truth = simulate(CONFIG)
    assert (rows, truth) == simulate(CONFIG)
    assert rows != simulate(replace(CONFIG, seed=43))[0]
    validate_panel(rows)
    assert len({row["bond_id"] for row in rows}) == 12
    assert any(row["observed_transaction_price"] is None for row in rows)
    assert any(row["observed_transaction_price"] is not None for row in rows)
    assert not set(ML_FEATURES) & {
        "latent_fair_value",
        "hazard",
        "issuer_risk",
        "observed_transaction_price",
        "transaction_volume",
    }
    assert {row["market_volatility"] for row in rows if row["market_regime"] == "stress"} == {0.03}
    assert {row["market_volatility"] for row in rows if row["market_regime"] == "normal"} == {0.01}


def test_history_validation_and_causality():
    rows, _ = simulate(CONFIG)
    short, _ = simulate(replace(CONFIG, weeks=10))
    assert rows[: len(short)] == short
    for field, value in (
        ("last_observed_price", 123),
        ("days_since_last_trade", 1),
        ("historical_trading_volume", 1),
        ("coupon_rate", float("nan")),
    ):
        bad = deepcopy(rows)
        bad[0][field] = value
        with pytest.raises(ValueError):
            validate_panel(bad)


def test_splits_and_independent_issuers():
    rows, _ = simulate(CONFIG)
    splits = chronological_split(rows)
    assert [len(part) for part in splits.values()] == [144, 24, 36, 36]
    dates = [{row["valuation_date"] for row in part} for part in splits.values()]
    assert all(max(a) < min(b) for a, b in zip(dates, dates[1:]))
    independent, _ = simulate(replace(CONFIG, seed=91, namespace="unseen", stress_start=0, stress_end=20))
    assert not {row["issuer_id"] for row in rows} & {row["issuer_id"] for row in independent}


def test_malformed_features_and_allowlist():
    from src.data.simulation import baseline, model_features

    rows, _ = simulate(CONFIG)
    for value in ("0.01", True, float("inf"), None):
        bad = deepcopy(rows[0])
        bad["market_volatility"] = value
        with pytest.raises(ValueError):
            baseline(bad)
    row = rows[0]
    row["hazard"] = 123
    assert "hazard" not in model_features(row)
    expected = baseline(row)
    row["observed_transaction_price"] = 999999
    assert baseline(row) == expected
