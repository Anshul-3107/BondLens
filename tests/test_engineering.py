"""Engineering regression checks with no fitting or locked holdout access."""

from copy import deepcopy
import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from src.api.app import create_app
from src.inference.schemas import BondValuationRequest
from src.ml.diagnostics import stratified_sample, expanded_sensitivity, shock_rows
from src.ml.models import PointModel
from src.dashboard.helpers import load_report_artifacts, subgroup_coverage_table
from test_inference_api import _fixture_bundle, _sample_rows


def test_unchecked_never_actionable_and_batch_parity():
    bundle = _fixture_bundle(ood_enabled=False)
    request = BondValuationRequest.model_validate(_sample_rows()[0])
    output = bundle.predict_single(request)
    assert output.status == "valid_unchecked" and not output.actionable
    assert "OOD_DETECTOR_DISABLED" in output.reason_codes
    assert bundle.predict_batch([request])[0] == output


def test_http_resource_and_validation_limits():
    with TestClient(create_app(bundle=_fixture_bundle(), max_batch=1, max_body_bytes=4096)) as client:
        assert client.post("/v1/predict", json={"items": _sample_rows()[:2]}).status_code == 413
        assert client.post("/v1/predict", content=b"x" * 4097).status_code == 413
        row = _sample_rows()[0]
        row["face_value"] = 10**400
        response = client.post("/v1/predict/single", json=row)
        assert response.status_code == 422
        assert "input" not in response.json()["detail"][0]
        row["face_value"] = 1000
        row["issue_date"] = "20200131"
        assert client.post("/v1/predict/single", json=row).status_code == 422


def test_currency_overflow_suppressed():
    bundle = _fixture_bundle(ood_enabled=False)
    original = bundle.engine.predict

    def overflow(rows):
        results = original(rows)
        results[0]["intervals"][0]["upper"] = float("inf")
        return results

    bundle.engine.predict = overflow
    result = bundle.predict_single(BondValuationRequest.model_validate(_sample_rows()[0]))
    assert result.price is None and not result.actionable
    assert "INVALID_NUMERIC_OUTPUT" in result.reason_codes


def test_stratified_sampling_order_independence_and_coverage():
    rows = _sample_rows()
    sample = stratified_sample(rows, 30)
    assert sample == stratified_sample(list(reversed(rows)), 30)
    for field in ("valuation_date", "credit_rating", "liquidity_category", "market_regime"):
        assert {row[field] for row in sample} == {row[field] for row in rows}
    assert len({(row["bond_id"], row["valuation_date"]) for row in sample}) == 30
    with pytest.raises(ValueError):
        stratified_sample(rows, 0)


def test_multi_shock_dcf_and_stale_history():
    rows = _sample_rows()
    report = expanded_sensitivity(PointModel("dcf"), rows, 20)
    for field in ("rates", "credit", "liquidity"):
        assert set(report["shocks"][field]) == {"1", "10", "100"}
        assert all(item["violations"] == 0 for item in report["shocks"][field].values())
    assert all(item["violations"] is None for item in report["shocks"]["maturity"].values())
    assert shock_rows(rows[:1], "rates", 10)[0]["last_observed_price"] == rows[0]["last_observed_price"]


def test_malformed_report_and_subgroup_visibility(tmp_path):
    (tmp_path / "phase6_holdout").mkdir()
    (tmp_path / "phase6_holdout/final_evaluation.json").write_text("{bad")
    assert load_report_artifacts(tmp_path)["phase6_holdout"] is None
    table = subgroup_coverage_table(
        {
            "interval_metrics": {
                "0.9": {
                    "groups": {"credit_rating": {"CCC": {"count": 3, "empirical_coverage": 0.3, "coverage_gap": -0.6}}}
                }
            }
        }
    )
    assert table.iloc[0]["count"] == 3
    assert not table.iloc[0]["sufficient_support"]


def test_chunked_body_limit_before_application():
    import asyncio
    from src.api.limits import BodyLimit

    async def exercise():
        called = []
        sent = []
        chunks = iter(
            [
                {"type": "http.request", "body": b"123", "more_body": True},
                {"type": "http.request", "body": b"456", "more_body": False},
            ]
        )

        async def app(scope, receive, send):
            called.append(True)

        async def receive():
            return next(chunks)

        async def send(message):
            sent.append(message)

        await BodyLimit(app, max_bytes=5)({"type": "http", "method": "POST"}, receive, send)
        assert not called
        assert sent[0]["status"] == 413

    asyncio.run(exercise())


def test_unready_and_unexpected_failures_are_safe():
    app = create_app(bundle=_fixture_bundle())
    assert TestClient(app).get("/health").status_code == 503
    bundle = _fixture_bundle()

    def fail(request):
        raise RuntimeError("private diagnostic")

    bundle.predict_single = fail
    with TestClient(create_app(bundle=bundle), raise_server_exceptions=False) as client:
        response = client.post("/v1/predict/single", json=_sample_rows()[0])
        assert response.status_code == 500
        assert response.json()["code"] == "INTERNAL_ERROR"
        assert "private diagnostic" not in response.text
