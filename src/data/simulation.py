"""Seeded synthetic markets. Hidden target dynamics stay outside feature rows."""
from dataclasses import dataclass, asdict
from datetime import date, timedelta
from math import exp, sin
from random import Random

from src.pricing.engine import Bond, YieldCurve, cash_flows, price, finite

RATINGS = ("AAA", "AA", "A", "BBB", "BB", "B", "CCC")
SECTORS = ("Banking", "Financial services", "Infrastructure", "Energy", "Manufacturing", "Technology", "Consumer goods", "Real estate")
RATING_SPREADS = (35, 55, 85, 140, 260, 450, 800)


@dataclass(frozen=True)
class SimulationConfig:
    seed: int = 42
    bonds: int = 1000
    issuers: int = 100
    weeks: int = 104
    start: date = date(2022, 1, 3)
    stress_start: int = 70
    stress_end: int = 88
    namespace: str = "main"

    def __post_init__(self) -> None:
        for name in ("seed", "bonds", "issuers", "weeks", "stress_start", "stress_end"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be integer")
        if not 0 < self.issuers <= self.bonds or self.weeks < 10 or not 0 <= self.stress_start <= self.stress_end:
            raise ValueError("Invalid simulation dimensions")
        if type(self.start) is not date or not self.namespace:
            raise ValueError("Invalid simulation identity")


def baseline_spreads(row: dict, rating_spreads: tuple[float, ...] = RATING_SPREADS) -> tuple[float, float]:
    """Assumed rating spreads and observable liquidity penalties, in basis points."""
    if len(rating_spreads) != len(RATINGS):
        raise ValueError("One spread per rating required")
    for value in rating_spreads:
        finite(value, "rating spread", 0)
    credit = rating_spreads[RATINGS.index(row["credit_rating"])] + row["benchmark_credit_spread_bps"]
    days = row["days_since_last_trade"]
    liquidity = 0.25 * (days if days is not None else 90) + 0.3 * row["bid_ask_spread_proxy_bps"] + 10 / (1 + row["historical_trade_frequency"])
    return credit, liquidity


def row_bond(row: dict) -> Bond:
    fields = {name: row[name] for name in Bond.__dataclass_fields__}
    fields["issue_date"] = date.fromisoformat(fields["issue_date"])
    fields["maturity_date"] = date.fromisoformat(fields["maturity_date"])
    return Bond(**fields)


def baseline(row: dict) -> float:
    """Estimate clean currency price using only observable row fields."""
    validate_features(row)
    curve = YieldCurve((0, 1, 5, 30), tuple(row["curve_zero_rates"]))
    return price(row_bond(row), date.fromisoformat(row["valuation_date"]), curve, *baseline_spreads(row)).clean


def simulate(config: SimulationConfig) -> tuple[list[dict], list[dict]]:
    """Return observation panel and separate simulator-only truth, with pre-trade features."""
    random = Random(config.seed)
    issuer_risk = [random.gauss(0, 0.3) for _ in range(config.issuers)]
    issuer_ratings = [random.randrange(7) for _ in range(config.issuers)]
    bonds = []
    for index in range(config.bonds):
        issuer = index % config.issuers
        maturity = date(config.start.year + random.randint(3, 15), 1, 31)
        issue = date(config.start.year - random.randint(1, 5), 1, 31)
        bonds.append(Bond(f"{config.namespace}-B{index}", f"{config.namespace}-I{issuer}", SECTORS[issuer % 8], random.choice((1000, 5000, 10000)), random.choice((0, 0.03, 0.05, 0.08)), random.choice((1, 2, 4)), issue, maturity, RATINGS[issuer_ratings[issuer]]))
    history: list[list[tuple[date, float, float]]] = [[] for _ in bonds]
    liquidity = [random.choice((0.85, 0.4, 0.08)) for _ in bonds]
    sector_shocks = [0.0] * 8
    rows, truths = [], []
    rate_state = 0.025
    for week in range(config.weeks):
        timestamp = config.start + timedelta(weeks=week)
        stress = config.stress_start <= week < config.stress_end
        rate_state = 0.97 * rate_state + 0.03 * 0.025 + random.gauss(0, 0.0006)
        sector_shocks = [0.85 * value + random.gauss(0, 0.12 if stress else 0.04) for value in sector_shocks]
        issuer_risk = [0.97 * value + random.gauss(0, 0.04 if stress else 0.015) for value in issuer_risk]
        for issuer in range(config.issuers):
            if stress and random.random() < 0.012:
                issuer_ratings[issuer] = min(6, issuer_ratings[issuer] + 1)
        curve_rates = [rate_state + 0.002 * sin(week / 15), rate_state + 0.002, rate_state + 0.006, rate_state + 0.009]
        for index, original in enumerate(bonds):
            if timestamp >= original.maturity_date:
                continue
            issuer = index % config.issuers
            bond = Bond(**{**asdict(original), "credit_rating": RATINGS[issuer_ratings[issuer]]})
            past = history[index]
            recent = [trade for trade in past if (timestamp - trade[0]).days <= 90]
            row = asdict(bond)
            row.update(issue_date=bond.issue_date.isoformat(), maturity_date=bond.maturity_date.isoformat(), valuation_date=timestamp.isoformat(), remaining_maturity_years=(bond.maturity_date - timestamp).days / 365, bond_age_years=(timestamp - bond.issue_date).days / 365, risk_free_rate=curve_rates[1], curve_zero_rates=list(curve_rates), benchmark_credit_spread_bps=80 if stress else 10, historical_trading_volume=sum(trade[2] for trade in recent), historical_trade_frequency=len(recent) / 90, days_since_last_trade=(timestamp - past[-1][0]).days if past else None, bid_ask_spread_proxy_bps=(8 / liquidity[index]) * (2 if stress else 1), market_volatility=0.03 if stress else 0.01, last_observed_price=past[-1][1] if past else None, market_regime="stress" if stress else "normal", liquidity_category="high" if liquidity[index] > 0.7 else "moderate" if liquidity[index] > 0.2 else "severe", data_source="synthetic")
            # Hazard/recovery target differs from additive-spread baseline.
            hazard = RATING_SPREADS[issuer_ratings[issuer]] / 6000 * exp(issuer_risk[issuer] + sector_shocks[issuer % 8] + (0.5 if stress else 0))
            latent_dirty = 0.0
            previous_time = 0.0
            for payment, amount in cash_flows(bond, timestamp):
                time = (payment - timestamp).days / 365
                rate = curve_rates[1] + 0.006 * (1 - exp(-time / 4))
                survival = exp(-hazard * time)
                recovery = 0.4 * bond.face_value * (exp(-hazard * previous_time) - survival)
                latent_dirty += (amount * survival + recovery) * exp(-rate * time)
                previous_time = time
            accrued = price(bond, timestamp, YieldCurve((0, 30), (0, 0))).accrued
            latent = (latent_dirty - accrued) * exp(-0.001 * (1 / liquidity[index]) * (1.8 if stress else 1))
            target = None
            volume = None
            probability = liquidity[index] * (0.55 if stress else 1) / (1 + hazard)
            if random.random() < probability:
                noise = random.gauss(0, (0.001 + 0.0003 / liquidity[index]) * (2 if stress else 1))
                side = random.choice((-1, 1)) * row["bid_ask_spread_proxy_bps"] / 20000
                target = latent * exp(noise + side)
                volume = bond.face_value * random.randint(1, 100)
                past.append((timestamp, target, volume))
            row.update(observed_transaction_price=target, transaction_volume=volume)
            rows.append(row)
            truths.append(dict(bond_id=bond.bond_id, valuation_date=timestamp.isoformat(), latent_fair_value=latent, hazard=hazard, issuer_risk=issuer_risk[issuer]))
    return rows, truths


ML_FEATURES = ("sector", "credit_rating", "face_value", "coupon_rate", "coupon_frequency", "remaining_maturity_years", "bond_age_years", "risk_free_rate", "curve_zero_rates", "benchmark_credit_spread_bps", "historical_trading_volume", "historical_trade_frequency", "days_since_last_trade", "bid_ask_spread_proxy_bps", "market_volatility", "last_observed_price", "market_regime")


def validate_features(row: dict) -> None:
    """Validate inference fields without inspecting the target or hidden truth."""
    bond = row_bond(row)
    timestamp = date.fromisoformat(row["valuation_date"])
    if not bond.issue_date <= timestamp < bond.maturity_date:
        raise ValueError("Observation outside instrument lifetime")
    for name in ML_FEATURES:
        value = row[name]
        if name in ("sector", "credit_rating", "market_regime", "curve_zero_rates"):
            continue
        if value is None and name in ("days_since_last_trade", "last_observed_price"):
            continue
        finite(value, name, None if name == "risk_free_rate" else 0)
    if row["market_regime"] not in ("normal", "stress"):
        raise ValueError("Unsupported market regime")
    YieldCurve((0, 1, 5, 30), tuple(row["curve_zero_rates"]))
    if row["remaining_maturity_years"] != (bond.maturity_date - timestamp).days / 365 or row["bond_age_years"] != (timestamp - bond.issue_date).days / 365:
        raise ValueError("Date-derived features inconsistent")
    if row["risk_free_rate"] != row["curve_zero_rates"][1]:
        raise ValueError("One-year rate inconsistent with curve")
    days = row["days_since_last_trade"]
    if days is not None and (type(days) is not int or days <= 0):
        raise ValueError("Prior-trade age must be positive integer days")
    if (days is None) != (row["last_observed_price"] is None):
        raise ValueError("Prior trade fields must be missing together")


def model_features(row: dict) -> dict:
    """Allowlist production inputs, excluding identities, target and hidden state."""
    validate_features(row)
    return {name: row[name] for name in ML_FEATURES}


def validate_panel(rows: list[dict]) -> None:
    """Validate identities, lifetimes, numbers and strictly prior trade summaries."""
    seen = set()
    histories: dict[str, list] = {}
    terms = {}
    for row in sorted(rows, key=lambda item: (item["valuation_date"], item["bond_id"])):
        validate_features(row)
        bond = row_bond(row)
        timestamp = date.fromisoformat(row["valuation_date"])
        key = (bond.bond_id, timestamp)
        if key in seen or not bond.issue_date <= timestamp < bond.maturity_date:
            raise ValueError("Duplicate observation or invalid lifetime")
        seen.add(key)
        identity = (bond.issuer_id, bond.face_value, bond.coupon_rate, bond.coupon_frequency, bond.issue_date, bond.maturity_date, bond.sector, bond.currency)
        if terms.setdefault(bond.bond_id, identity) != identity:
            raise ValueError("Instrument terms changed")
        for name in ML_FEATURES + ("observed_transaction_price", "transaction_volume"):
            value = row[name]
            if value is None:
                if name not in ("days_since_last_trade", "last_observed_price", "observed_transaction_price", "transaction_volume"):
                    raise ValueError(f"Missing {name}")
            elif isinstance(value, (int, float)):
                finite(value, name)
        YieldCurve((0, 1, 5, 30), tuple(row["curve_zero_rates"]))
        past = histories.setdefault(bond.bond_id, [])
        recent = [trade for trade in past if (timestamp - trade[0]).days <= 90]
        expected = ((timestamp - past[-1][0]).days if past else None, past[-1][1] if past else None, len(recent) / 90, sum(trade[2] for trade in recent))
        actual = tuple(row[name] for name in ("days_since_last_trade", "last_observed_price", "historical_trade_frequency", "historical_trading_volume"))
        if actual != expected:
            raise ValueError("Liquidity features violate historical cutoff")
        target, volume = row["observed_transaction_price"], row["transaction_volume"]
        if (target is None) != (volume is None):
            raise ValueError("Missing trade and volume must agree")
        if target is not None:
            finite(target, "observed_transaction_price", 0)
            finite(volume, "transaction_volume", 0)
            if target <= 0 or volume <= 0:
                raise ValueError("Trade values must be positive")
            past.append((timestamp, target, volume))


def chronological_split(rows: list[dict]) -> dict[str, list[dict]]:
    """Allocate whole timestamps 60/10/15/15, including rows without a trade."""
    dates = sorted({row["valuation_date"] for row in rows})
    if len(dates) < 10:
        raise ValueError("At least ten distinct timestamps required")
    boundaries = (0, int(len(dates) * 0.6), int(len(dates) * 0.7), int(len(dates) * 0.85), len(dates))
    groups = {}
    for name, start, end in zip(("train", "validation", "calibration", "test"), boundaries, boundaries[1:]):
        allowed = set(dates[start:end])
        groups[name] = [row for row in rows if row["valuation_date"] in allowed]
    return groups
