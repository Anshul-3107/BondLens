"""Deterministic marginal-stratum coverage and counterfactual diagnostics."""

from copy import deepcopy
from datetime import date
import hashlib
import numpy as np
from src.data.features import feature_frame
from src.pricing.engine import shift_months


def stratified_sample(rows: list[dict], limit: int = 100) -> list[dict]:
    """Cover marginal strata greedily, then fill by a stable identity hash."""
    if limit <= 0:
        raise ValueError("Sample limit must be positive")

    def key(row):
        return hashlib.sha256(f"{row['valuation_date']}|{row['bond_id']}".encode()).hexdigest()

    ordered = sorted(rows, key=key)

    def strata(row):
        maturity = row["remaining_maturity_years"]
        return {
            (field, str(row.get(field, "unknown")))
            for field in ("valuation_date", "credit_rating", "liquidity_category", "market_regime")
        } | {("maturity", "under5" if maturity < 5 else "5to10" if maturity <= 10 else "over10")}

    pending = [(row, strata(row)) for row in ordered]
    seen, chosen = set(), []
    while pending and len(chosen) < limit:
        index = max(range(len(pending)), key=lambda i: len(pending[i][1] - seen))
        row, groups = pending.pop(index)
        chosen.append(row)
        seen.update(groups)
    return chosen


def shock_rows(rows: list[dict], scenario: str, magnitude: float) -> list[dict]:
    """Change the independent input; feature_frame recomputes dependent DCF terms."""
    if not np.isfinite(magnitude) or magnitude <= 0:
        raise ValueError("Shock must be positive and finite")
    changed = deepcopy(rows)
    for row in changed:
        if scenario == "rates":
            row["curve_zero_rates"] = [rate + magnitude / 10000 for rate in row["curve_zero_rates"]]
            row["risk_free_rate"] = row["curve_zero_rates"][1]
        elif scenario == "credit":
            row["benchmark_credit_spread_bps"] += magnitude
        elif scenario == "liquidity":
            row["bid_ask_spread_proxy_bps"] += magnitude
        elif scenario == "coupon":
            row["coupon_rate"] += magnitude / 10000
        elif scenario == "maturity":
            if int(magnitude) != magnitude:
                raise ValueError("Maturity shock must use whole years")
            row["maturity_date"] = shift_months(
                date.fromisoformat(row["maturity_date"]), 12 * int(magnitude)
            ).isoformat()
            row["remaining_maturity_years"] = (
                date.fromisoformat(row["maturity_date"]) - date.fromisoformat(row["valuation_date"])
            ).days / 365
        else:
            raise ValueError("Unknown shock")
    return changed


def expanded_sensitivity(model, rows: list[dict], limit: int = 100) -> dict:
    """Supplementary diagnostics; never selects or promotes an estimator."""
    sample = stratified_sample(rows, limit)
    if not sample:
        raise ValueError("No diagnostic observations")
    original = model.predict_frame(feature_frame(sample))
    result = dict(
        sample=[
            dict(
                bond_id=row["bond_id"],
                valuation_date=row["valuation_date"],
                credit_rating=row["credit_rating"],
                liquidity_category=row.get("liquidity_category"),
                market_regime=row["market_regime"],
                maturity=row["remaining_maturity_years"],
            )
            for row in sample
        ],
        shocks={},
    )
    for scenario in ("rates", "credit", "liquidity", "coupon", "maturity"):
        result["shocks"][scenario] = {}
        for magnitude in (1, 2) if scenario == "maturity" else (1, 10, 100):
            changed = shock_rows(sample, scenario, magnitude)
            supported = [i for i, row in enumerate(changed) if row["remaining_maturity_years"] <= 30]
            delta = (
                model.predict_frame(feature_frame([changed[i] for i in supported])) - original[supported]
                if supported
                else np.array([])
            )
            adverse = -delta if scenario == "coupon" else delta
            result["shocks"][scenario][str(magnitude)] = dict(
                count=len(delta),
                unsupported_count=len(sample) - len(supported),
                unit="years" if scenario == "maturity" else "bp of independent input",
                interpretation="unsigned diagnostic"
                if scenario == "maturity"
                else "conditional clean coupon diagnostic"
                if scenario == "coupon"
                else "fixed-cashflow direction",
                violations=int((adverse > 1e-8).sum()) if scenario != "maturity" else None,
                max_adverse=float(max(0, adverse.max())) if len(delta) and scenario != "maturity" else None,
                mean_change=float(delta.mean()) if len(delta) else None,
            )
    return result
