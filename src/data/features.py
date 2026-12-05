"""Deterministic inference-time features; no learned state or label access."""
from datetime import date
import numpy as np
import pandas as pd
from src.data.simulation import validate_features, baseline_spreads, row_bond
from src.pricing.engine import YieldCurve, price

NUMERIC = ["coupon_rate", "coupon_frequency", "remaining_maturity_years", "bond_age_years",
           "zero_0", "zero_1", "zero_5", "zero_30", "curve_slope", "credit_bps", "liquidity_bps",
           "market_volatility", "days_since_last_trade", "historical_trade_frequency",
           "volume_face_multiple", "bid_ask_spread_proxy_bps", "last_price_100", "baseline_100", "accrued_100"]
CATEGORICAL = ["sector", "credit_rating", "market_regime"]
FEATURES = NUMERIC + CATEGORICAL


def feature_frame(rows: list[dict]) -> pd.DataFrame:
    """Recompute DCF from known fields, never trusting stored baseline or targets."""
    output = []
    for row in rows:
        # Sector is optional for ML, but the pricing instrument needs a descriptive string.
        checked = dict(row)
        if checked.get("sector") is None:
            checked["sector"] = "Unknown"
        validate_features(checked)
        credit, liquidity = baseline_spreads(checked)
        curve = YieldCurve((0, 1, 5, 30), tuple(checked["curve_zero_rates"]))
        value = price(row_bond(checked), date.fromisoformat(row["valuation_date"]), curve, credit, liquidity)
        scale = 100 / row["face_value"]
        record = {name: row[name] for name in ("coupon_rate", "coupon_frequency", "remaining_maturity_years", "bond_age_years", "market_volatility", "days_since_last_trade", "historical_trade_frequency", "bid_ask_spread_proxy_bps")}
        record.update(zip(("zero_0", "zero_1", "zero_5", "zero_30"), row["curve_zero_rates"]))
        record.update(curve_slope=curve.rates[2]-curve.rates[1], credit_bps=credit, liquidity_bps=liquidity,
                      volume_face_multiple=row["historical_trading_volume"]/row["face_value"],
                      last_price_100=None if row["last_observed_price"] is None else row["last_observed_price"]*scale,
                      baseline_100=value.clean*scale, accrued_100=value.accrued*scale)
        record.update({name: row.get(name) if row.get(name) is not None else np.nan for name in CATEGORICAL})
        output.append(record)
    frame = pd.DataFrame(output, columns=FEATURES)
    frame[NUMERIC] = frame[NUMERIC].astype(float)
    return frame


def targets(rows: list[dict]) -> np.ndarray:
    """Normalize observed clean executions to price per 100 face."""
    values = np.asarray([row["observed_transaction_price"] / row["face_value"] * 100 for row in rows], dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Training labels must be finite positive clean prices")
    return values
