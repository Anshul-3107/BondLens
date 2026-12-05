"""Trusted bundle loading and unified single/batch inference engine."""

from pathlib import Path
from math import isfinite
from src.data.features import feature_frame
from src.data.simulation import RATINGS
from src.inference.schemas import (
    BondValuationRequest,
    BundleHealth,
    IntervalBound,
    ValuationResponse,
)
from src.pricing.engine import shift_months
from src.uncertainty.artifacts import UncertaintyEngine, load_artifacts

SUPPORTED_FREQUENCIES = (1, 2, 4)


def _unsupported_reasons(request: BondValuationRequest) -> list[str]:
    """Identify valid inputs that violate BondLens instrument or curve support."""
    reasons: list[str] = []
    if request.instrument_type != "fixed_bullet":
        reasons.append("UNSUPPORTED_INSTRUMENT_TYPE")
    if request.currency != "USD":
        reasons.append("UNSUPPORTED_CURRENCY")
    if request.credit_rating not in RATINGS:
        reasons.append("UNSUPPORTED_CREDIT_RATING")
    if request.coupon_frequency not in SUPPORTED_FREQUENCIES:
        reasons.append("UNSUPPORTED_COUPON_FREQUENCY")
    elif request.coupon_rate > 0:
        months = (
            (request.maturity_date.year - request.issue_date.year) * 12
            + request.maturity_date.month
            - request.issue_date.month
        )
        if (
            months % (12 // request.coupon_frequency)
            or shift_months(request.maturity_date, -months) != request.issue_date
        ):
            reasons.append("IRREGULAR_COUPON_SCHEDULE")
    if request.valuation_date >= request.maturity_date:
        reasons.append("MATURED_INSTRUMENT")
    if request.curve_zero_rates is None:
        reasons.append("UNAVAILABLE_CURVE")
    elif request.valuation_date < request.maturity_date:
        if (request.maturity_date - request.valuation_date).days / 365 > 30:
            reasons.append("CURVE_EXTRAPOLATION_REQUIRED")
    return reasons


def _map_engine_error(message: str | None) -> str:
    text = (message or "").lower()
    if "extrapolation" in text:
        return "CURVE_EXTRAPOLATION_REQUIRED"
    if "overflow" in text or "discount factor" in text:
        return "DISCOUNT_OVERFLOW"
    return "INVALID_NUMERIC_OUTPUT"


class ValuationBundle:
    """Read-only cached valuation bundle sharing one batch execution path."""

    def __init__(self, engine: UncertaintyEngine) -> None:
        self.engine = engine
        self.metadata = engine.metadata
        self.model_version = str(self.metadata["point_model_version"])
        self.point_model = str(self.metadata["point_model"])
        self.uncertainty_schema_version = int(self.metadata["schema_version"])
        self.active_method = str(self.metadata["active_method"])
        self.ood_threshold = self.metadata.get("ood_threshold")

    def health(self) -> BundleHealth:
        """Return bundle provenance, configuration, and readiness summary."""
        return BundleHealth(
            status="ok",
            model_version=self.model_version,
            point_model=self.point_model,
            uncertainty_schema_version=self.uncertainty_schema_version,
            active_method=self.active_method,
            calibration_n=int(self.metadata["calibration_n"]),
            coverage_levels=[float(x) for x in self.metadata["coverage_levels"]],
            ood_enabled=bool(self.metadata["ood_enabled"]),
            ood_threshold=float(self.ood_threshold) if self.ood_threshold is not None else None,
            point_fingerprint=str(self.metadata["point_fingerprint"]),
            runtime_fingerprint=str(self.metadata["runtime_fingerprint"]),
        )

    def _suppressed_response(
        self,
        request: BondValuationRequest,
        reason_codes: list[str],
        *,
        error: str | None = None,
    ) -> ValuationResponse:
        return ValuationResponse(
            bond_id=request.bond_id,
            valuation_date=request.valuation_date,
            status="review_required",
            supported=False,
            actionable=False,
            price=None,
            normalized_price=None,
            baseline_price=None,
            ml_adjustment=None,
            intervals=[],
            method=self.active_method,
            model_version=self.model_version,
            point_model=self.point_model,
            uncertainty_schema_version=self.uncertainty_schema_version,
            reason_codes=reason_codes,
            reliability_limitations=["Unsupported instrument, curve, or failed numeric check; estimate suppressed"],
            error=error,
        )

    def predict_batch(self, requests: list[BondValuationRequest]) -> list[ValuationResponse]:
        """Score an ordered batch of requests; singletons invoke this exact path."""
        if not requests:
            return []
        outputs: list[ValuationResponse | None] = [None] * len(requests)
        supported: list[tuple[int, BondValuationRequest, dict]] = []
        for index, req in enumerate(requests):
            unsupported = _unsupported_reasons(req)
            if unsupported:
                outputs[index] = self._suppressed_response(req, unsupported)
            else:
                supported.append((index, req, req.to_feature_row()))
        if not supported:
            return [item for item in outputs if item is not None]

        feature_rows = [item[2] for item in supported]
        try:
            engine_results = self.engine.predict(feature_rows)
        except (ValueError, OverflowError, FloatingPointError):
            # Isolate a numeric failure so other valid rows remain serviceable.
            engine_results = []
            for row in feature_rows:
                try:
                    engine_results.extend(self.engine.predict([row]))
                except (ValueError, OverflowError, FloatingPointError) as error:
                    engine_results.append(dict(status="invalid_input", error=str(error)))
        ok_positions = [pos for pos, res in enumerate(engine_results) if res["status"] != "invalid_input"]
        baseline_map: dict[int, float] = {}
        if ok_positions:
            frame = feature_frame([feature_rows[pos] for pos in ok_positions])
            for frame_row, pos in enumerate(ok_positions):
                baseline_map[pos] = float(frame["baseline_100"].iloc[frame_row])

        for pos, (orig_index, req, _) in enumerate(supported):
            res = engine_results[pos]
            if res["status"] == "invalid_input":
                outputs[orig_index] = self._suppressed_response(
                    req,
                    [_map_engine_error(res.get("error"))],
                    error=res.get("error"),
                )
                continue

            numeric = [res["price"], res["normalized_price"]]
            numeric.extend(
                value
                for bound in res["intervals"]
                for key, value in bound.items()
                if key in ("lower", "upper", "lower_100", "upper_100") and value is not None
            )
            if not all(isfinite(value) for value in numeric):
                outputs[orig_index] = self._suppressed_response(req, ["INVALID_NUMERIC_OUTPUT"])
                continue

            reasons: list[str] = []
            anomaly = res.get("anomaly_score")
            if anomaly is not None and self.ood_threshold is not None and anomaly > self.ood_threshold:
                reasons.append("OOD_ANOMALY_SCORE")
            if res.get("out_of_range"):
                reasons.append("FEATURE_OUT_OF_RANGE")
            if res.get("unfamiliar_categories"):
                reasons.append("UNSEEN_CATEGORY")
            if any(bound["status"] == "unbounded" for bound in res["intervals"]):
                reasons.append("UNBOUNDED_INTERVAL")
            if res["normalized_price"] <= 0:
                reasons.append("NONPOSITIVE_ESTIMATE")
            if res["status"] == "valid_unchecked":
                reasons.append("OOD_DETECTOR_DISABLED")
            if req.days_since_last_trade is None:
                reasons.append("MISSING_PRIOR_TRADE")
            if req.sector is None:
                reasons.append("MISSING_SECTOR")

            factor = req.face_value / 100
            baseline_price = float(baseline_map[pos] * factor)
            ml_adjustment = float(res["price"] - baseline_price)
            actionable = (
                res["status"] == "within_reference"
                and self.metadata.get("ood_enabled") is True
                and res.get("ood") is False
                and res["normalized_price"] > 0
                and bool(res["intervals"])
                and all(bound["status"] == "finite" for bound in res["intervals"])
                and not res.get("data_quality_warnings")
            )

            outputs[orig_index] = ValuationResponse(
                bond_id=req.bond_id,
                valuation_date=req.valuation_date,
                status=res["status"],
                supported=True,
                actionable=actionable,
                price=float(res["price"]),
                normalized_price=float(res["normalized_price"]),
                baseline_price=baseline_price,
                ml_adjustment=ml_adjustment,
                intervals=[IntervalBound(**bound) for bound in res["intervals"]],
                method=res["method"],
                model_version=self.model_version,
                point_model=self.point_model,
                uncertainty_schema_version=self.uncertainty_schema_version,
                reason_codes=reasons,
                anomaly_score=res.get("anomaly_score"),
                ood=res.get("ood"),
                out_of_range=list(res.get("out_of_range", [])),
                unfamiliar_categories=list(res.get("unfamiliar_categories", [])),
                data_quality_warnings=list(res.get("data_quality_warnings", [])),
                reliability_limitations=list(res.get("reliability_limitations", [])),
            )
        return [item for item in outputs if item is not None]

    def predict_single(self, request: BondValuationRequest) -> ValuationResponse:
        """Value a single request via the shared batch implementation."""
        return self.predict_batch([request])[0]


def load_valuation_bundle(
    uncertainty_dir: Path = Path("models/phase4"),
    point_dir: Path = Path("models/phase3/dcf"),
    *,
    trusted: bool = False,
) -> ValuationBundle:
    """Load and verify frozen point and uncertainty artifacts once per worker."""
    engine = load_artifacts(uncertainty_dir, point_dir, trusted=trusted)
    return ValuationBundle(engine)
