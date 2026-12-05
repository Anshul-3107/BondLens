"""Strict Pydantic v2 schemas for BondLens online and batch inference."""

from datetime import date, datetime
from math import isfinite
from typing import Annotated, Literal
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator


def _strict_float(value: object) -> float:
    try:
        finite = isinstance(value, (int, float)) and isfinite(value)
    except OverflowError:
        finite = False
    if isinstance(value, bool) or not finite:
        raise ValueError("Value must be a finite number")
    return float(value)


def _strict_positive_float(value: object) -> float:
    number = _strict_float(value)
    if number <= 0:
        raise ValueError("Value must be positive")
    return number


def _strict_nonnegative_float(value: object) -> float:
    number = _strict_float(value)
    if number < 0:
        raise ValueError("Value must be nonnegative")
    return number


def _strict_int(value: object) -> int:
    if type(value) is not int:
        raise ValueError("Value must be an integer")
    return value


def _strict_positive_int(value: object) -> int:
    integer = _strict_int(value)
    if integer <= 0:
        raise ValueError("Value must be a positive integer")
    return integer


def _strict_nonempty_str(value: object) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 256:
        raise ValueError("Value must be a non-empty string of at most 256 characters")
    return value.strip()


def _strict_str(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("Value must be a string")
    return value


def _strict_iso_date(value: object) -> date:
    if type(value) is date:
        return value
    if isinstance(value, str) and len(value) == 10 and value[4] == "-" and value[7] == "-":
        return date.fromisoformat(value)
    raise ValueError("Value must be an ISO YYYY-MM-DD date")


FiniteFloat = Annotated[float, BeforeValidator(_strict_float)]
PositiveFloat = Annotated[float, BeforeValidator(_strict_positive_float)]
NonNegativeFloat = Annotated[float, BeforeValidator(_strict_nonnegative_float)]
StrictInt = Annotated[int, BeforeValidator(_strict_int)]
PositiveInt = Annotated[int, BeforeValidator(_strict_positive_int)]
NonEmptyStr = Annotated[str, BeforeValidator(_strict_nonempty_str)]
StrictStr = Annotated[str, BeforeValidator(_strict_str)]
IsoDate = Annotated[date, BeforeValidator(_strict_iso_date)]


class BondValuationRequest(BaseModel):
    """Point-in-time valuation input; targets and hidden truth are never consumed."""

    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    bond_id: NonEmptyStr
    issuer_id: NonEmptyStr
    instrument_type: NonEmptyStr = "fixed_bullet"
    currency: NonEmptyStr = "USD"
    sector: NonEmptyStr | None = None
    credit_rating: NonEmptyStr
    face_value: PositiveFloat
    coupon_rate: NonNegativeFloat
    coupon_frequency: StrictInt
    issue_date: IsoDate
    maturity_date: IsoDate
    valuation_date: IsoDate
    curve_zero_rates: list[FiniteFloat] | None = None
    benchmark_credit_spread_bps: NonNegativeFloat
    historical_trading_volume: NonNegativeFloat = 0.0
    historical_trade_frequency: NonNegativeFloat = 0.0
    days_since_last_trade: PositiveInt | None = None
    last_observed_price: PositiveFloat | None = None
    bid_ask_spread_proxy_bps: NonNegativeFloat
    market_volatility: NonNegativeFloat
    market_regime: Literal["normal", "stress"]
    remaining_maturity_years: NonNegativeFloat | None = None
    bond_age_years: NonNegativeFloat | None = None
    risk_free_rate: FiniteFloat | None = None

    @model_validator(mode="after")
    def _validate_temporal_and_derived_consistency(self) -> "BondValuationRequest":
        if self.issue_date >= self.maturity_date:
            raise ValueError("issue_date must precede maturity_date")
        if self.valuation_date < self.issue_date:
            raise ValueError("valuation_date cannot precede issue_date")
        if (self.days_since_last_trade is None) != (self.last_observed_price is None):
            raise ValueError("days_since_last_trade and last_observed_price must appear together")
        if self.curve_zero_rates is not None:
            if len(self.curve_zero_rates) != 4:
                raise ValueError("curve_zero_rates must have four knots for tenors (0, 1, 5, 30)")
            if self.risk_free_rate is not None and abs(self.risk_free_rate - self.curve_zero_rates[1]) > 1e-12:
                raise ValueError("risk_free_rate inconsistent with 1-year zero curve knot")
        expected_remaining = max(0.0, (self.maturity_date - self.valuation_date).days / 365)
        if self.remaining_maturity_years is not None and abs(self.remaining_maturity_years - expected_remaining) > 1e-9:
            raise ValueError("remaining_maturity_years inconsistent with valuation_date and maturity_date")
        expected_age = (self.valuation_date - self.issue_date).days / 365
        if self.bond_age_years is not None and abs(self.bond_age_years - expected_age) > 1e-9:
            raise ValueError("bond_age_years inconsistent with issue_date and valuation_date")
        return self

    def to_feature_row(self) -> dict:
        """Convert validated request into the exact as-of dictionary expected by feature_frame."""
        if self.curve_zero_rates is None:
            raise ValueError("Cannot build pricing feature row without curve_zero_rates")
        return {
            "bond_id": self.bond_id,
            "issuer_id": self.issuer_id,
            "sector": self.sector,
            "credit_rating": self.credit_rating,
            "currency": self.currency,
            "face_value": self.face_value,
            "coupon_rate": self.coupon_rate,
            "coupon_frequency": self.coupon_frequency,
            "issue_date": self.issue_date.isoformat(),
            "maturity_date": self.maturity_date.isoformat(),
            "valuation_date": self.valuation_date.isoformat(),
            "remaining_maturity_years": (self.maturity_date - self.valuation_date).days / 365,
            "bond_age_years": (self.valuation_date - self.issue_date).days / 365,
            "risk_free_rate": self.curve_zero_rates[1],
            "curve_zero_rates": list(self.curve_zero_rates),
            "benchmark_credit_spread_bps": self.benchmark_credit_spread_bps,
            "historical_trading_volume": self.historical_trading_volume,
            "historical_trade_frequency": self.historical_trade_frequency,
            "days_since_last_trade": self.days_since_last_trade,
            "last_observed_price": self.last_observed_price,
            "bid_ask_spread_proxy_bps": self.bid_ask_spread_proxy_bps,
            "market_volatility": self.market_volatility,
            "market_regime": self.market_regime,
        }


class BatchValuationRequest(BaseModel):
    """Ordered batch valuation payload; singleton callers submit a one-item list."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    items: list[BondValuationRequest] = Field(..., min_length=1, max_length=10000)


class IntervalBound(BaseModel):
    """Calibrated clean-price prediction interval per 100 face and in face currency."""

    model_config = ConfigDict(allow_inf_nan=False)

    coverage: float
    status: Literal["finite", "unbounded"]
    lower_100: float | None = None
    upper_100: float | None = None
    lower: float | None = None
    upper: float | None = None


class ValuationResponse(BaseModel):
    """Unified single-item valuation contract preserving request identity and diagnostics."""

    model_config = ConfigDict(allow_inf_nan=False)

    bond_id: str
    valuation_date: date
    status: Literal["within_reference", "review_required", "valid_unchecked", "invalid_input"]
    supported: bool
    actionable: bool
    price: float | None = None
    normalized_price: float | None = None
    baseline_price: float | None = None
    ml_adjustment: float | None = None
    intervals: list[IntervalBound] = Field(default_factory=list)
    method: str | None = None
    model_version: str
    point_model: str
    uncertainty_schema_version: int
    reason_codes: list[str] = Field(default_factory=list)
    anomaly_score: float | None = None
    ood: bool | None = None
    out_of_range: list[str] = Field(default_factory=list)
    unfamiliar_categories: list[str] = Field(default_factory=list)
    data_quality_warnings: list[str] = Field(default_factory=list)
    reliability_limitations: list[str] = Field(default_factory=list)
    error: str | None = None


class BatchValuationResponse(BaseModel):
    """Ordered batch valuation response matching request order."""

    model_config = ConfigDict(allow_inf_nan=False)

    count: int
    model_version: str
    point_model: str
    uncertainty_schema_version: int
    active_method: str
    results: list[ValuationResponse]


class BundleHealth(BaseModel):
    """Startup-verified bundle metadata and provenance summary."""

    model_config = ConfigDict(allow_inf_nan=False)

    status: Literal["ok"]
    model_version: str
    point_model: str
    uncertainty_schema_version: int
    active_method: str
    calibration_n: int
    coverage_levels: list[float]
    ood_enabled: bool
    ood_threshold: float | None = None
    point_fingerprint: str
    runtime_fingerprint: str
