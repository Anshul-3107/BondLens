"""Interval evaluation on explicitly supplied labels; no dataset loading or fitting."""

import numpy as np
from src.uncertainty.conformal import coverage_fraction, vector


def interval_metrics(actual, lower, upper, coverage, review=None, ood=None) -> dict:
    y = vector(actual, "actual")
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if (
        lower.shape != y.shape
        or upper.shape != y.shape
        or np.isnan(lower).any()
        or np.isnan(upper).any()
        or (lower > upper).any()
    ):
        raise ValueError("Invalid interval endpoints")
    if np.isposinf(lower).any() or np.isneginf(upper).any():
        raise ValueError("Infinite endpoints must describe unbounded intervals")
    level = float(coverage_fraction(coverage))
    review = np.zeros(len(y), dtype=bool) if review is None else np.asarray(review)
    ood = np.zeros(len(y), dtype=bool) if ood is None else np.asarray(ood)
    if review.shape != y.shape or ood.shape != y.shape or review.dtype.kind != "b" or ood.dtype.kind != "b":
        raise ValueError("Review and OOD masks must be boolean and shape matched")
    inside = (lower <= y) & (y <= upper)
    widths = upper - lower
    score = widths + 2 / (1 - level) * (np.maximum(lower - y, 0) + np.maximum(y - upper, 0))
    ordered = np.sort(widths)
    percentiles = {str(p): float(ordered[int(np.ceil(p / 100 * len(y))) - 1]) for p in (50, 90, 95, 99)}
    return dict(
        count=len(y),
        nominal_coverage=level,
        empirical_coverage=float(inside.mean()),
        coverage_gap=float(inside.mean() - level),
        lower_miss_rate=float((y < lower).mean()),
        upper_miss_rate=float((y > upper).mean()),
        mean_width=float(widths.mean()),
        median_width=float(np.median(widths)),
        width_percentiles=percentiles,
        winkler_score=float(score.mean()),
        ood_rate=float(ood.mean()),
        review_rate=float(review.mean()),
        accepted_count=int((~review).sum()),
        accepted_coverage=float(inside[~review].mean()) if (~review).any() else None,
        unbounded_count=int(np.isinf(widths).sum()),
        minimum_subgroup_support_met=len(y) >= 20,
    )


def subgroup_metrics(rows, actual, lower, upper, coverage, review, ood, known_bonds, known_issuers) -> dict:
    groups = {key: [row[key] for row in rows] for key in ("liquidity_category", "market_regime", "credit_rating")}
    groups["maturity"] = [
        "under5"
        if row["remaining_maturity_years"] < 5
        else "5to10"
        if row["remaining_maturity_years"] <= 10
        else "over10"
        for row in rows
    ]
    groups["staleness"] = [
        "no_history"
        if row["days_since_last_trade"] is None
        else "up_to30"
        if row["days_since_last_trade"] <= 30
        else "over30"
        for row in rows
    ]
    groups["issuer"] = ["seen" if row["issuer_id"] in known_issuers else "unseen" for row in rows]
    groups["bond"] = ["seen" if row["bond_id"] in known_bonds else "unseen" for row in rows]
    groups["month"] = [row["valuation_date"][:7] for row in rows]
    result = {}
    for field, labels in groups.items():
        result[field] = {}
        for label in sorted(set(labels)):
            mask = np.asarray(labels) == label
            result[field][label] = interval_metrics(
                np.asarray(actual)[mask],
                np.asarray(lower)[mask],
                np.asarray(upper)[mask],
                coverage,
                np.asarray(review)[mask],
                np.asarray(ood)[mask],
            )
    return result
