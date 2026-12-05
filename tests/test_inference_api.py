"""Non-training inference and FastAPI contract, validation, parity, and provenance tests."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import numpy as np
import pytest
from fastapi.testclient import TestClient
from src.api.app import create_app
from src.data.features import CATEGORICAL, NUMERIC, feature_frame
from src.data.simulation import SimulationConfig, simulate
from src.inference import (
    BatchValuationRequest,
    BondValuationRequest,
    ValuationBundle,
    load_valuation_bundle,
)
from src.ml.models import PointModel
from src.uncertainty.artifacts import SCHEMA_VERSION, UncertaintyEngine
from src.uncertainty.conformal import quantile


def _sample_rows() -> list[dict]:
    rows, _ = simulate(SimulationConfig(bonds=6, issuers=3, weeks=12, stress_start=8, stress_end=11))
    return rows


def _fixture_bundle(*, ood_enabled: bool = True, unbounded: bool = False) -> ValuationBundle:
    rows = _sample_rows()
    frame = feature_frame(rows)
    coverages = [0.8, 0.9, 0.95, 0.99]
    if unbounded:
        quantiles = {"standard": [quantile([1.5, 2.5, 3.5], level) for level in coverages]}
        calibration_n = 3
    else:
        scores = np.linspace(0.5, 5.0, 100)
        quantiles = {"standard": [quantile(scores, level) for level in coverages]}
        calibration_n = 100

    class StubDetector:
        threshold = 0.52

        def score(self, input_frame):
            ordered = input_frame[frame.columns]
            results = []
            for _, row in ordered.iterrows():
                outside = [
                    name
                    for name in NUMERIC
                    if row[name] is not None
                    and not np.isnan(row[name])
                    and (row[name] < frame[name].min() or row[name] > frame[name].max())
                ]
                unknown = [name for name in CATEGORICAL if row[name] not in set(frame[name].dropna())]
                missing = [name for name in ordered.columns if row.isna()[name]]
                anomaly = 0.70 if float(row["bid_ask_spread_proxy_bps"]) > 500 else 0.42
                results.append(
                    {
                        "anomaly_score": anomaly,
                        "ood": bool(anomaly > self.threshold or outside or unknown),
                        "out_of_range": outside,
                        "unfamiliar_categories": unknown,
                        "data_quality_warnings": [f"missing:{name}" for name in missing],
                        "reliability_limitations": [
                            "Anomaly scores are not correctness probabilities",
                            "Reference support does not establish prediction reliability",
                        ],
                    }
                )
            return results

    metadata = {
        "schema_version": SCHEMA_VERSION,
        "point_model": "dcf",
        "point_model_version": "bondlens-fixture-v1",
        "active_method": "standard",
        "calibration_n": calibration_n,
        "coverage_levels": coverages,
        "quantiles": quantiles,
        "ood_enabled": ood_enabled,
        "ood_threshold": 0.52 if ood_enabled else None,
        "point_fingerprint": "fixture-point",
        "runtime_fingerprint": "fixture-runtime",
    }
    engine = UncertaintyEngine(PointModel("dcf"), metadata, StubDetector() if ood_enabled else None)
    return ValuationBundle(engine)


def _client_with_bundle(bundle: ValuationBundle) -> TestClient:
    return TestClient(create_app(bundle=bundle))


def test_singleton_batch_permutation_and_interval_invariants():
    rows = _sample_rows()
    # Pick rows after week 0 so some have trade history and some are still untraded.
    items = [deepcopy(rows[0]), deepcopy(rows[18]), deepcopy(rows[37])]
    bundle = _fixture_bundle()
    with _client_with_bundle(bundle) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["point_model"] == "dcf"
        assert health.json()["model_version"] == "bondlens-fixture-v1"

        batch_resp = client.post("/v1/predict", json={"items": items})
        assert batch_resp.status_code == 200
        batch_data = batch_resp.json()
        assert batch_data["count"] == 3
        assert [r["bond_id"] for r in batch_data["results"]] == [item["bond_id"] for item in items]

        # Singleton route and one-item batch route match multi-item batch output identically.
        for item, expected in zip(items, batch_data["results"]):
            single_resp = client.post("/v1/predict/single", json=item)
            one_batch_resp = client.post("/v1/predict", json={"items": [item]})
            assert single_resp.status_code == 200
            assert one_batch_resp.status_code == 200
            assert single_resp.json() == expected
            assert one_batch_resp.json()["results"][0] == expected

            # Verify nested intervals and baseline/adjustment math.
            assert expected["baseline_price"] == pytest.approx(expected["price"])
            assert expected["ml_adjustment"] == pytest.approx(0.0)
            prev_width = -1.0
            for bound in expected["intervals"]:
                assert bound["status"] == "finite"
                assert bound["lower"] <= expected["price"] <= bound["upper"]
                assert bound["lower_100"] <= expected["normalized_price"] <= bound["upper_100"]
                width = bound["upper_100"] - bound["lower_100"]
                assert width >= prev_width
                prev_width = width

        # Permuting batch inputs preserves per-item valuations.
        permuted = [items[2], items[0], items[1]]
        perm_resp = client.post("/v1/predict", json={"items": permuted})
        assert perm_resp.status_code == 200
        by_key = {(r["bond_id"], r["valuation_date"]): r for r in perm_resp.json()["results"]}
        for expected in batch_data["results"]:
            assert by_key[(expected["bond_id"], expected["valuation_date"])] == expected


def test_derived_fields_optional_and_consistency_checked():
    row = deepcopy(_sample_rows()[0])
    stripped = {
        k: v
        for k, v in row.items()
        if k
        not in (
            "remaining_maturity_years",
            "bond_age_years",
            "risk_free_rate",
            "observed_transaction_price",
            "transaction_volume",
            "baseline_price",
        )
    }
    bundle = _fixture_bundle()
    with _client_with_bundle(bundle) as client:
        full_resp = client.post("/v1/predict/single", json=row)
        stripped_resp = client.post("/v1/predict/single", json=stripped)
        assert full_resp.status_code == 200 and stripped_resp.status_code == 200
        assert full_resp.json() == stripped_resp.json()
        assert "MISSING_PRIOR_TRADE" in stripped_resp.json()["reason_codes"]


@pytest.mark.parametrize(
    "mutator",
    [
        lambda r: r.update(face_value=-100),
        lambda r: r.update(face_value="1000"),
        lambda r: r.update(face_value=True),
        lambda r: r.update(coupon_frequency=2.0),
        lambda r: r.update(issue_date="2030-01-31"),
        lambda r: r.update(valuation_date="2010-01-01"),
        lambda r: r.update(valuation_date="bad-date"),
        lambda r: r.update(curve_zero_rates=[0.02, 0.03]),
        lambda r: r.update(days_since_last_trade=5, last_observed_price=None),
        lambda r: r.update(remaining_maturity_years=99.0),
        lambda r: r.update(risk_free_rate=0.99),
        lambda r: r.update(market_regime="unknown_regime"),
    ],
)
def test_malformed_inputs_return_422(mutator):
    row = deepcopy(_sample_rows()[0])
    mutator(row)
    with _client_with_bundle(_fixture_bundle()) as client:
        resp = client.post("/v1/predict/single", json=row)
        assert resp.status_code == 422


def test_nonfinite_raw_json_rejected_422():
    row = deepcopy(_sample_rows()[0])
    with _client_with_bundle(_fixture_bundle()) as client:
        for token in ("NaN", "Infinity", "-Infinity"):
            payload = json.dumps({"items": [row]}).replace('"market_volatility": 0.01', f'"market_volatility": {token}')
            resp = client.post("/v1/predict", content=payload, headers={"Content-Type": "application/json"})
            assert resp.status_code == 422


def test_unsupported_ood_unseen_and_nonpositive_reason_codes():
    base = deepcopy(_sample_rows()[18])
    eur_bond = {**base, "bond_id": "eur-1", "currency": "EUR"}
    callable_bond = {**base, "bond_id": "call-1", "instrument_type": "callable"}
    bad_rating = {**base, "bond_id": "rat-1", "credit_rating": "D"}
    bad_freq = {**base, "bond_id": "freq-1", "coupon_frequency": 12}
    irregular_stub = {
        **base,
        "bond_id": "stub-1",
        "issue_date": "2020-01-15",
        "coupon_rate": 0.05,
        "remaining_maturity_years": None,
        "bond_age_years": None,
    }
    no_curve = {**base, "bond_id": "noc-1", "curve_zero_rates": None, "risk_free_rate": None}
    matured = {
        **base,
        "bond_id": "mat-1",
        "valuation_date": base["maturity_date"],
        "remaining_maturity_years": None,
        "bond_age_years": None,
    }
    too_long = {**base, "bond_id": "long-1", "maturity_date": "2065-01-31", "remaining_maturity_years": None}
    unseen_sector = {**base, "bond_id": "sec-1", "sector": "Quantum Mining"}
    missing_sector = {**base, "bond_id": "msec-1", "sector": None}
    ood_high = {**base, "bond_id": "ood-1", "bid_ask_spread_proxy_bps": 600.0}
    nonpositive = {
        **base,
        "bond_id": "neg-1",
        "coupon_rate": 0.08,
        "coupon_frequency": 1,
        "issue_date": "2022-01-31",
        "maturity_date": "2027-01-31",
        "valuation_date": "2022-12-31",
        "remaining_maturity_years": None,
        "bond_age_years": None,
        "benchmark_credit_spread_bps": 50000.0,
    }

    items = [
        base,
        eur_bond,
        callable_bond,
        bad_rating,
        bad_freq,
        irregular_stub,
        no_curve,
        matured,
        too_long,
        unseen_sector,
        missing_sector,
        ood_high,
        nonpositive,
    ]
    with _client_with_bundle(_fixture_bundle()) as client:
        resp = client.post("/v1/predict", json={"items": items})
        assert resp.status_code == 200
        results = {item["bond_id"]: item for item in resp.json()["results"]}

        # Unsupported cases are flagged and suppressed.
        for bid, code in (
            ("eur-1", "UNSUPPORTED_CURRENCY"),
            ("call-1", "UNSUPPORTED_INSTRUMENT_TYPE"),
            ("rat-1", "UNSUPPORTED_CREDIT_RATING"),
            ("freq-1", "UNSUPPORTED_COUPON_FREQUENCY"),
            ("stub-1", "IRREGULAR_COUPON_SCHEDULE"),
            ("noc-1", "UNAVAILABLE_CURVE"),
            ("mat-1", "MATURED_INSTRUMENT"),
            ("long-1", "CURVE_EXTRAPOLATION_REQUIRED"),
        ):
            r = results[bid]
            assert r["status"] == "review_required"
            assert not r["supported"] and not r["actionable"]
            assert r["price"] is None and r["baseline_price"] is None and r["intervals"] == []
            assert code in r["reason_codes"]

        # Unfamiliar sector & OOD keep intervals unchanged while flagging review.
        assert results["sec-1"]["status"] == "review_required"
        assert results["sec-1"]["supported"] and not results["sec-1"]["actionable"]
        assert "UNSEEN_CATEGORY" in results["sec-1"]["reason_codes"]
        assert results["sec-1"]["intervals"] == results[base["bond_id"]]["intervals"]

        assert "MISSING_SECTOR" in results["msec-1"]["reason_codes"]
        assert "UNSEEN_CATEGORY" in results["msec-1"]["reason_codes"]

        assert "OOD_ANOMALY_SCORE" in results["ood-1"]["reason_codes"]
        assert "FEATURE_OUT_OF_RANGE" in results["ood-1"]["reason_codes"]
        assert results["ood-1"]["price"] is not None

        # Nonpositive clean price is surfaced unclipped and marked review_required.
        neg = results["neg-1"]
        assert neg["status"] == "review_required"
        assert neg["supported"] and not neg["actionable"]
        assert "NONPOSITIVE_ESTIMATE" in neg["reason_codes"]
        assert neg["price"] is not None and neg["price"] <= 0


def test_unbounded_and_ood_disabled_modes():
    row = deepcopy(_sample_rows()[18])
    bundle = _fixture_bundle(ood_enabled=False, unbounded=True)
    with _client_with_bundle(bundle) as client:
        resp = client.post("/v1/predict/single", json=row)
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "review_required"
        assert "UNBOUNDED_INTERVAL" in body["reason_codes"]
        assert any(
            bound["status"] == "unbounded" and bound["lower"] is None and bound["upper"] is None
            for bound in body["intervals"]
        )


def test_startup_rejects_untrusted_or_missing_artifacts(tmp_path):
    untrusted = create_app(uncertainty_dir=tmp_path, point_dir=tmp_path, trusted=False)
    with pytest.raises(ValueError, match="explicit trust"):
        with TestClient(untrusted):
            pass

    missing = create_app(uncertainty_dir=tmp_path / "missing", point_dir=tmp_path / "dcf", trusted=True)
    with pytest.raises(FileNotFoundError):
        with TestClient(missing):
            pass


def test_local_frozen_bundle_serving_and_tamper_startup_failure(tmp_path):
    uncertainty_dir = Path("models/phase4")
    point_dir = Path("models/phase3/dcf")
    if not (uncertainty_dir / "metadata.json").exists() or not (point_dir / "metadata.json").exists():
        pytest.skip("Local frozen Phase 3/4 artifacts unavailable")

    # Reload via service & verify FastAPI startup + single/batch parity on real smoke sample.
    smoke_line = Path("data/sample/smoke/observations.jsonl").read_text(encoding="utf-8").splitlines()[0]
    smoke_row = json.loads(smoke_line)
    app = create_app(uncertainty_dir=uncertainty_dir, point_dir=point_dir, trusted=True)
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["status"] == "ok" and health["point_model"] == "dcf"
        single = client.post("/v1/predict/single", json=smoke_row)
        batch = client.post("/v1/predict", json={"items": [smoke_row]})
        assert single.status_code == 200 and batch.status_code == 200
        assert single.json() == batch.json()["results"][0]
        assert single.json()["baseline_price"] == pytest.approx(single.json()["price"])

    # Reload bundle directly and verify agreement.
    reloaded = load_valuation_bundle(uncertainty_dir, point_dir, trusted=True)
    req = BondValuationRequest.model_validate(smoke_row)
    assert reloaded.predict_single(req).model_dump(mode="json") == single.json()

    # Tampered metadata must fail startup immediately.
    bad_dir = tmp_path / "bad_phase4"
    shutil.copytree(uncertainty_dir, bad_dir)
    meta = json.loads((bad_dir / "metadata.json").read_text(encoding="utf-8"))
    meta["point_fingerprint"] = "tampered"
    (bad_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    tampered_app = create_app(uncertainty_dir=bad_dir, point_dir=point_dir, trusted=True)
    with pytest.raises(ValueError, match="fingerprint"):
        with TestClient(tampered_app):
            pass
