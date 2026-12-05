"""ACT/365F cash flows and continuously compounded zero-curve valuation."""
from dataclasses import dataclass
from datetime import date
from calendar import monthrange
from math import exp, isfinite
from bisect import bisect_left


def finite(value: float, name: str, minimum: float | None = None) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")


def shift_months(anchor: date, months: int) -> date:
    """Shift from a fixed anchor, preserving its end-of-month convention."""
    year, month = divmod(anchor.year * 12 + anchor.month - 1 + months, 12)
    last = monthrange(year, month + 1)[1]
    day = last if anchor.day == monthrange(anchor.year, anchor.month)[1] else min(anchor.day, last)
    return date(year, month + 1, day)


@dataclass(frozen=True)
class Bond:
    bond_id: str
    issuer_id: str
    sector: str
    face_value: float
    coupon_rate: float
    coupon_frequency: int
    issue_date: date
    maturity_date: date
    credit_rating: str = "BBB"
    currency: str = "USD"

    def __post_init__(self) -> None:
        finite(self.face_value, "face_value", 0)
        finite(self.coupon_rate, "coupon_rate", 0)
        if self.face_value == 0 or type(self.coupon_frequency) is not int or self.coupon_frequency not in (1, 2, 4):
            raise ValueError("Positive face and annual, semiannual or quarterly frequency required")
        if type(self.issue_date) is not date or type(self.maturity_date) is not date or self.issue_date >= self.maturity_date:
            raise ValueError("Invalid instrument dates")
        if any(not isinstance(x, str) or not x.strip() for x in (self.bond_id, self.issuer_id, self.sector)):
            raise ValueError("Identifiers and sector required")
        if self.currency != "USD" or self.credit_rating not in ("AAA", "AA", "A", "BBB", "BB", "B", "CCC"):
            raise ValueError("Unsupported currency or rating")
        months = (self.maturity_date.year - self.issue_date.year) * 12 + self.maturity_date.month - self.issue_date.month
        if self.coupon_rate and (months % (12 // self.coupon_frequency) or shift_months(self.maturity_date, -months) != self.issue_date):
            raise ValueError("Irregular coupon stubs unsupported")


@dataclass(frozen=True)
class YieldCurve:
    tenors: tuple[float, ...]
    rates: tuple[float, ...]
    extrapolation: str = "reject"

    def __post_init__(self) -> None:
        object.__setattr__(self, "tenors", tuple(self.tenors))
        object.__setattr__(self, "rates", tuple(self.rates))
        if len(self.tenors) != len(self.rates) or len(self.tenors) < 2:
            raise ValueError("At least two matching curve knots required")
        for t, r in zip(self.tenors, self.rates):
            finite(t, "tenor", 0)
            finite(r, "zero rate")
        if any(a >= b for a, b in zip(self.tenors, self.tenors[1:])) or self.extrapolation not in ("reject", "flat"):
            raise ValueError("Invalid curve ordering or extrapolation")

    def rate(self, time: float) -> float:
        """Linearly interpolate continuous zero rates in ACT/365F years."""
        finite(time, "time", 0)
        if time < self.tenors[0] or time > self.tenors[-1]:
            if self.extrapolation == "reject":
                raise ValueError("Curve extrapolation required")
            return self.rates[0] if time < self.tenors[0] else self.rates[-1]
        i = bisect_left(self.tenors, time)
        if self.tenors[i] == time:
            return self.rates[i]
        weight = (time - self.tenors[i - 1]) / (self.tenors[i] - self.tenors[i - 1])
        return self.rates[i - 1] * (1 - weight) + self.rates[i] * weight


def cash_flows(bond: Bond, valuation_date: date) -> list[tuple[date, float]]:
    """Future payments, excluding settlement-day payments; matured bonds return empty."""
    if type(valuation_date) is not date or valuation_date < bond.issue_date:
        raise ValueError("Invalid valuation date")
    if valuation_date >= bond.maturity_date:
        return []
    if bond.coupon_rate == 0:
        return [(bond.maturity_date, bond.face_value)]
    dates = [bond.maturity_date]
    step = 12 // bond.coupon_frequency
    i = 1
    while shift_months(bond.maturity_date, -i * step) > valuation_date:
        dates.append(shift_months(bond.maturity_date, -i * step))
        i += 1
    dates.reverse()
    previous = shift_months(bond.maturity_date, -i * step)
    flows = []
    for payment in dates:
        amount = bond.face_value * bond.coupon_rate * (payment - previous).days / 365
        if payment == bond.maturity_date:
            amount += bond.face_value
        flows.append((payment, amount))
        previous = payment
    return flows


@dataclass(frozen=True)
class Price:
    clean: float
    dirty: float
    accrued: float


def price(bond: Bond, valuation_date: date, curve: YieldCurve, credit_spread_bps: float = 0, liquidity_premium_bps: float = 0) -> Price:
    """Price in face currency with continuous additive spreads and ACT/365F coupons."""
    finite(credit_spread_bps, "credit spread", 0)
    finite(liquidity_premium_bps, "liquidity premium", 0)
    flows = cash_flows(bond, valuation_date)
    dirty = 0.0
    for payment, amount in flows:
        time = (payment - valuation_date).days / 365
        try:
            discount = exp(-(curve.rate(time) + (credit_spread_bps + liquidity_premium_bps) / 10000) * time)
        except OverflowError as error:
            raise ValueError("Discount overflow") from error
        if not isfinite(discount) or discount <= 0:
            raise ValueError("Invalid discount factor")
        dirty += amount * discount
    accrued = 0.0
    if flows and bond.coupon_rate:
        months = (bond.maturity_date.year - flows[0][0].year) * 12 + bond.maturity_date.month - flows[0][0].month
        previous = shift_months(bond.maturity_date, -months - 12 // bond.coupon_frequency)
        accrued = bond.face_value * bond.coupon_rate * (valuation_date - previous).days / 365
    finite(dirty, "dirty price")
    finite(accrued, "accrual")
    return Price(dirty - accrued, dirty, accrued)


def price_batch(requests: list[tuple[Bond, date, YieldCurve, float, float]]) -> list[Price]:
    """Apply identical single-instrument conventions to an ordered batch."""
    return [price(*request) for request in requests]
