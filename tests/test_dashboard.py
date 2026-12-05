"""Non-training tests for BondLens Streamlit dashboard helpers and UI rendering."""

from datetime import date
import json
from pathlib import Path
import numpy as np
import pytest
from src.dashboard.helpers import (
    build_presets,
    build_valuation_request_dict,
    load_report_artifacts,
    predict_items,
    strip_label_fields,
    summarize_batch,
)
from src.data.simulation import SimulationConfig, simulate
from src.inference.service import ValuationBundle
from src.ml.models import PointModel
from src.uncertainty.artifacts import SCHEMA_VERSION, UncertaintyEngine
from src.uncertainty.conformal import quantile


def _fixture_bundle() -> ValuationBundle:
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
    }
    return ValuationBundle(UncertaintyEngine(PointModel("dcf"), metadata, detector=None))


def test_presets_and_label_stripping(tmp_path):
    presets = build_presets(tmp_path / "missing.jsonl")
    assert set(presets) == {
        "Normal Traded Bond",
        "Untraded (No Prior History)",
        "Unseen Sector",
        "Stress Regime",
        "Unsupported Currency (EUR)",
    }
    assert presets["Untraded (No Prior History)"]["days_since_last_trade"] is None
    assert presets["Unsupported Currency (EUR)"]["currency"] == "EUR"

    rows, _ = simulate(SimulationConfig(bonds=4, issuers=2, weeks=10))
    cleaned = strip_label_fields({**rows[0], "latent_fair_value": 99.9, "hazard": 0.1})
    assert "observed_transaction_price" not in cleaned
    assert "baseline_price" not in cleaned
    assert "latent_fair_value" not in cleaned


def test_build_request_and_batch_summary():
    payload = build_valuation_request_dict(
        bond_id="ui-1",
        issuer_id="ui-I1",
        instrument_type="fixed_bullet",
        currency="USD",
        sector="   ",
        credit_rating="BBB",
        face_value=1000.0,
        coupon_rate=0.05,
        coupon_frequency=2,
        issue_date=date(2020, 1, 31),
        maturity_date=date(2030, 1, 31),
        valuation_date=date(2023, 4, 3),
        curve_zero_rates=[0.025, 0.027, 0.031, 0.034],
        benchmark_credit_spread_bps=10.0,
        historical_trading_volume=0.0,
        historical_trade_frequency=0.0,
        has_prior_trade=False,
        days_since_last_trade=14,
        last_observed_price=995.0,
        bid_ask_spread_proxy_bps=20.0,
        market_volatility=0.01,
        market_regime="normal",
    )
    assert payload["sector"] is None
    assert payload["days_since_last_trade"] is None
    assert payload["last_observed_price"] is None

    presets = build_presets(Path("missing.jsonl"))
    _, results = predict_items(
        [payload, presets["Unsupported Currency (EUR)"]],
        bundle=_fixture_bundle(),
    )
    summary, frame = summarize_batch(results)
    assert summary["total"] == 2
    assert summary["supported"] == 1
    assert summary["review_required"] == 1
    assert len(frame) == 2
    assert "UNSUPPORTED_CURRENCY" in frame.iloc[1]["reason_codes"]


def test_load_report_artifacts_handles_missing_and_present(tmp_path):
    empty = load_report_artifacts(tmp_path)
    assert all(value is None for value in empty.values())

    (tmp_path / "phase3_1").mkdir()
    (tmp_path / "phase3_1" / "eligibility.csv").write_text("model,eligible\ndcf,True\n", encoding="utf-8")
    (tmp_path / "phase6").mkdir()
    (tmp_path / "phase6" / "performance_benchmark.json").write_text(
        json.dumps({"under_180s_gate": True}), encoding="utf-8"
    )
    loaded = load_report_artifacts(tmp_path)
    assert loaded["eligibility"].iloc[0]["model"] == "dcf"
    assert loaded["phase6_benchmark"]["under_180s_gate"] is True


def test_streamlit_app_smoke_render():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "src" / "dashboard" / "app.py"
    at = AppTest.from_file(app_path, default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.title) == 1
    assert "BondLens" in at.title[0].value
