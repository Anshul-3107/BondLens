"""Exact split-conformal order statistics in clean price per 100 face."""
from fractions import Fraction
from math import ceil, isfinite
import numpy as np


def vector(values, name: str, *, positive=False, nonnegative=False) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim != 1 or not len(raw) or raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a nonempty numeric vector")
    result = raw.astype(float)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    if positive and (result <= 0).any() or nonnegative and (result < 0).any():
        raise ValueError(f"Invalid sign in {name}")
    return result


def coverage_fraction(coverage) -> Fraction:
    """Interpret decimal coverage exactly, avoiding floating rank boundary errors."""
    if isinstance(coverage, bool):
        raise ValueError("Coverage must lie strictly between zero and one")
    try:
        level = Fraction(str(coverage))
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError("Invalid coverage") from error
    if not 0 < level < 1:
        raise ValueError("Coverage must lie strictly between zero and one")
    return level


def scores(actual, predicted, scales=None) -> np.ndarray:
    actual = vector(actual, "actual")
    predicted = vector(predicted, "predicted")
    scale = np.ones_like(actual) if scales is None else vector(scales, "scale", positive=True)
    if actual.shape != predicted.shape or actual.shape != scale.shape:
        raise ValueError("Actual, predicted and scale shapes must agree")
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.abs(actual-predicted)/scale
    return vector(result, "scores", nonnegative=True)


def quantile(calibration_scores, coverage) -> dict:
    """Return kth order statistic or explicit unbounded status when k > n."""
    values = vector(calibration_scores, "calibration scores", nonnegative=True)
    level = coverage_fraction(coverage)
    rank = ceil((len(values)+1)*level)
    return dict(coverage=float(level), n=len(values), rank=rank,
                radius=None if rank > len(values) else float(np.partition(values, rank-1)[rank-1]),
                status="unbounded" if rank > len(values) else "finite")


def intervals(predicted, quantile_record: dict, scales=None) -> tuple[np.ndarray, np.ndarray]:
    predicted = vector(predicted, "predicted")
    scale = np.ones_like(predicted) if scales is None else vector(scales, "scale", positive=True)
    if predicted.shape != scale.shape:
        raise ValueError("Prediction and scale shapes must agree")
    coverage_fraction(quantile_record["coverage"])
    radius = quantile_record["radius"]
    if radius is None:
        if quantile_record["status"] != "unbounded":
            raise ValueError("Missing finite radius")
        return np.full_like(predicted, -np.inf), np.full_like(predicted, np.inf)
    if isinstance(radius, bool) or not isfinite(radius) or radius < 0:
        raise ValueError("Radius must be finite and nonnegative")
    with np.errstate(over="ignore"):
        lower, upper = predicted-radius*scale, predicted+radius*scale
    if not np.isfinite(lower).all() or not np.isfinite(upper).all():
        raise ValueError("Interval arithmetic overflow")
    return lower, upper


def scale_values(frame, method: str) -> np.ndarray:
    """Fixed observable heuristic; no fitted parameters or calibration-label access."""
    if method == "standard":
        return np.ones(len(frame))
    if method != "adaptive_fixed":
        raise ValueError("Unknown uncertainty method")
    # 1 price point plus transparent staleness, volatility and bid-ask components.
    result = (1 + frame.days_since_last_trade.astype(float).fillna(90).to_numpy()/90
              + frame.bid_ask_spread_proxy_bps.to_numpy()/100
              + frame.market_volatility.to_numpy()/0.01)
    return vector(result, "adaptive scale", positive=True)
