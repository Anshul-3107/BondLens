"""Pure dashboard helpers for presets, API/bundle invocation, and report summaries."""

from datetime import date
import json
import logging
from pathlib import Path
from typing import Any
from urllib import error as urlerror
from urllib import request as urlrequest
import pandas as pd
from src.inference.schemas import BondValuationRequest
from src.inference.service import ValuationBundle

DEFAULT_TEMPLATE: dict[str, Any] = {
    "bond_id": "demo-B0",
    "issuer_id": "demo-I0",
    "instrument_type": "fixed_bullet",
    "currency": "USD",
    "sector": "Banking",
    "credit_rating": "BBB",
    "face_value": 1000.0,
    "coupon_rate": 0.05,
    "coupon_frequency": 2,
    "issue_date": "2020-01-31",
    "maturity_date": "2030-01-31",
    "valuation_date": "2023-04-03",
    "curve_zero_rates": [0.025, 0.027, 0.031, 0.034],
    "benchmark_credit_spread_bps": 10.0,
    "historical_trading_volume": 150000.0,
    "historical_trade_frequency": 0.044444444444444446,
    "days_since_last_trade": 14,
    "last_observed_price": 995.0,
    "bid_ask_spread_proxy_bps": 20.0,
    "market_volatility": 0.01,
    "market_regime": "normal",
}


def strip_label_fields(row: dict[str, Any]) -> dict[str, Any]:
    """Drop label, baseline, and simulator-truth fields before inference."""
    excluded = {
        "observed_transaction_price",
        "transaction_volume",
        "baseline_price",
        "latent_fair_value",
        "hazard",
        "issuer_risk",
        "liquidity_category",
        "data_source",
    }
    return {key: value for key, value in row.items() if key not in excluded}


def build_presets(sample_path: Path = Path("data/sample/smoke/observations.jsonl")) -> dict[str, dict[str, Any]]:
    """Build curated valuation presets from local smoke observations when available."""
    base = dict(DEFAULT_TEMPLATE)
    traded = dict(DEFAULT_TEMPLATE)
    if sample_path.exists():
        rows = [json.loads(line) for line in sample_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if rows:
            base = strip_label_fields(rows[0])
            with_history = [strip_label_fields(r) for r in rows if r.get("days_since_last_trade") is not None]
            traded = with_history[0] if with_history else dict(base)
    return {
        "Normal Traded Bond": traded,
        "Untraded (No Prior History)": {
            **base,
            "bond_id": "demo-untraded",
            "days_since_last_trade": None,
            "last_observed_price": None,
            "historical_trading_volume": 0.0,
            "historical_trade_frequency": 0.0,
        },
        "Unseen Sector": {**traded, "bond_id": "demo-unseen-sector", "sector": "Quantum Infrastructure"},
        "Stress Regime": {
            **traded,
            "bond_id": "demo-stress",
            "market_regime": "stress",
            "market_volatility": 0.03,
            "benchmark_credit_spread_bps": 80.0,
            "bid_ask_spread_proxy_bps": 120.0,
        },
        "Unsupported Currency (EUR)": {**traded, "bond_id": "demo-eur", "currency": "EUR"},
    }


def build_valuation_request_dict(
    *,
    bond_id: str,
    issuer_id: str,
    instrument_type: str,
    currency: str,
    sector: str | None,
    credit_rating: str,
    face_value: float,
    coupon_rate: float,
    coupon_frequency: int,
    issue_date: date,
    maturity_date: date,
    valuation_date: date,
    curve_zero_rates: list[float] | None,
    benchmark_credit_spread_bps: float,
    historical_trading_volume: float,
    historical_trade_frequency: float,
    has_prior_trade: bool,
    days_since_last_trade: int | None,
    last_observed_price: float | None,
    bid_ask_spread_proxy_bps: float,
    market_volatility: float,
    market_regime: str,
) -> dict[str, Any]:
    """Assemble and validate an inference request dictionary from UI widget values."""
    cleaned_sector = sector.strip() if isinstance(sector, str) and sector.strip() else None
    payload = {
        "bond_id": bond_id,
        "issuer_id": issuer_id,
        "instrument_type": instrument_type,
        "currency": currency,
        "sector": cleaned_sector,
        "credit_rating": credit_rating,
        "face_value": float(face_value),
        "coupon_rate": float(coupon_rate),
        "coupon_frequency": int(coupon_frequency),
        "issue_date": issue_date.isoformat(),
        "maturity_date": maturity_date.isoformat(),
        "valuation_date": valuation_date.isoformat(),
        "curve_zero_rates": [float(x) for x in curve_zero_rates] if curve_zero_rates is not None else None,
        "benchmark_credit_spread_bps": float(benchmark_credit_spread_bps),
        "historical_trading_volume": float(historical_trading_volume),
        "historical_trade_frequency": float(historical_trade_frequency),
        "days_since_last_trade": int(days_since_last_trade)
        if has_prior_trade and days_since_last_trade is not None
        else None,
        "last_observed_price": float(last_observed_price)
        if has_prior_trade and last_observed_price is not None
        else None,
        "bid_ask_spread_proxy_bps": float(bid_ask_spread_proxy_bps),
        "market_volatility": float(market_volatility),
        "market_regime": market_regime,
    }
    BondValuationRequest.model_validate(payload)
    return payload


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 30.0) -> dict[str, Any]:
    data = json.dumps(payload, allow_nan=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urlrequest.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    try:
        with urlrequest.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urlerror.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise ValueError(f"API HTTP {exc.code}: {detail}") from exc
    except urlerror.URLError as exc:
        raise ValueError(f"Failed to reach FastAPI endpoint {url}: {exc.reason}") from exc


def predict_items(
    items: list[dict[str, Any]],
    *,
    bundle: ValuationBundle | None = None,
    api_url: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run batch inference through either an in-process ValuationBundle or FastAPI HTTP."""
    if not items:
        raise ValueError("Provide at least one observation to score")
    if len(items) > 1000:
        raise ValueError("Batch limit is 1000 observations")
    validated = [BondValuationRequest.model_validate(strip_label_fields(item)) for item in items]
    if api_url:
        base = api_url.rstrip("/")
        health = _http_json(f"{base}/health")
        response = _http_json(f"{base}/v1/predict", {"items": [req.model_dump(mode="json") for req in validated]})
        return health, response["results"]
    if bundle is None:
        raise ValueError("Either an active ValuationBundle or api_url is required")
    health = bundle.health().model_dump(mode="json")
    results = [item.model_dump(mode="json") for item in bundle.predict_batch(validated)]
    return health, results


def summarize_batch(results: list[dict[str, Any]]) -> tuple[dict[str, Any], pd.DataFrame]:
    """Aggregate batch status counts and build a flat DataFrame with interval bounds."""
    rows = []
    for item in results:
        bound_map = {str(round(float(b["coverage"]), 4)): b for b in item.get("intervals", [])}
        b90 = bound_map.get("0.9", {})
        b95 = bound_map.get("0.95", {})
        rows.append(
            {
                "bond_id": item["bond_id"],
                "valuation_date": str(item["valuation_date"]),
                "status": item["status"],
                "supported": item["supported"],
                "actionable": item["actionable"],
                "price": item.get("price"),
                "normalized_price": item.get("normalized_price"),
                "baseline_price": item.get("baseline_price"),
                "ml_adjustment": item.get("ml_adjustment"),
                "lower_90": b90.get("lower"),
                "upper_90": b90.get("upper"),
                "lower_95": b95.get("lower"),
                "upper_95": b95.get("upper"),
                "ood": item.get("ood"),
                "anomaly_score": item.get("anomaly_score"),
                "reason_codes": ", ".join(item.get("reason_codes", [])),
            }
        )
    frame = pd.DataFrame(rows)
    prices = frame["price"].dropna() if len(frame) else pd.Series(dtype=float)
    summary = {
        "total": len(results),
        "within_reference": int((frame["status"] == "within_reference").sum()) if len(frame) else 0,
        "review_required": int((frame["status"] == "review_required").sum()) if len(frame) else 0,
        "valid_unchecked": int((frame["status"] == "valid_unchecked").sum()) if len(frame) else 0,
        "supported": int(frame["supported"].sum()) if len(frame) else 0,
        "actionable": int(frame["actionable"].sum()) if len(frame) else 0,
        "ood_flagged": int(sum(bool(item.get("ood")) for item in results)),
        "mean_price": float(prices.mean()) if len(prices) else None,
        "median_price": float(prices.median()) if len(prices) else None,
    }
    return summary, frame


def subgroup_coverage_table(report: dict) -> pd.DataFrame:
    """Expose measured subgroup gaps and counts without rerunning the holdout."""
    rows = []
    for level, details in report.get("interval_metrics", {}).items():
        for field in ("credit_rating", "market_regime", "liquidity_category"):
            for group, values in details.get("groups", {}).get(field, {}).items():
                rows.append(
                    dict(
                        coverage=float(level),
                        group_type=field,
                        group=group,
                        count=values["count"],
                        empirical_coverage=values["empirical_coverage"],
                        coverage_gap=values["coverage_gap"],
                        sufficient_support=values.get("minimum_subgroup_support_met", False),
                    )
                )
    return pd.DataFrame(rows)


def load_report_artifacts(reports_root: Path = Path("reports")) -> dict[str, Any]:
    """Read optional measured diagnostic files for offline inspection."""
    artifacts: dict[str, Any] = {}
    eligibility_path = reports_root / "phase3_1" / "eligibility.csv"
    if not eligibility_path.exists() and reports_root == Path("reports"):
        eligibility_path = Path("evidence/phase3_1/eligibility.csv")
    try:
        artifacts["eligibility"] = pd.read_csv(eligibility_path) if eligibility_path.exists() else None
    except (OSError, ValueError, pd.errors.ParserError):
        logging.getLogger(__name__).warning("Eligibility report unavailable")
        artifacts["eligibility"] = None
    for key, rel in (
        ("comparison", "phase3/comparison.json"),
        ("phase4_diagnostics", "phase4/construction_diagnostics.json"),
        ("phase6_benchmark", "phase6/performance_benchmark.json"),
        ("phase6_holdout", "phase6_holdout/final_evaluation.json"),
    ):
        path = reports_root / rel
        if not path.exists() and reports_root == Path("reports"):
            path = Path("evidence") / rel
        try:
            artifacts[key] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
            if artifacts[key] is not None and not isinstance(artifacts[key], dict):
                artifacts[key] = None
        except (OSError, ValueError):
            logging.getLogger(__name__).warning("Diagnostic report unavailable: %s", rel)
            artifacts[key] = None
    return artifacts
