"""Selection report regression tests; no fitting."""

from copy import deepcopy
import pytest
from src.ml.training import select_model


def report(mae=1):
    return dict(
        normalized=dict(mae=mae),
        groups={field: {} for field in ("liquidity_category", "market_regime")},
        nonpositive_predictions=0,
        sensitivity={field: dict(violations=0) for field in ("rates", "credit", "liquidity", "coupon")},
        single_median_seconds=1,
        artifact_bytes=1,
    )


def test_gate_and_two_percent():
    assert select_model({"dcf": report(1.02), "ridge": report(1)})[0] == "dcf"
    assert select_model({"dcf": report(1.021), "ridge": report(1)})[0] == "ridge"
    rejected = report(0.1)
    rejected["sensitivity"]["credit"]["violations"] = 1
    assert select_model({"dcf": report(), "ridge": rejected})[0] == "dcf"


@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), -1])
def test_invalid_score(value):
    with pytest.raises(ValueError):
        select_model({"dcf": report(value)})


def test_missing_diagnostic():
    candidate = report()
    candidate["sensitivity"]["rates"]["violations"] = None
    with pytest.raises(ValueError):
        select_model({"dcf": candidate})


def test_subgroup_count_threshold():
    candidate = report()
    candidate["groups"]["market_regime"] = {"stress": dict(count=19, mae=100)}
    assert select_model({"dcf": candidate, "ridge": report(1.1)})[0] == "dcf"
    candidate["groups"]["market_regime"]["stress"]["count"] = 20
    assert select_model({"dcf": candidate, "ridge": report(1.1)})[0] == "ridge"
