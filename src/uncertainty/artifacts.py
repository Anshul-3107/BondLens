"""Separate Phase 4 persistence and combined DCF/uncertainty inference."""

import hashlib
import json
from pathlib import Path
from importlib.metadata import version
from math import ceil
import joblib
import numpy as np
from src.data.features import FEATURES, feature_frame
from src.ml.models import load_model
from src.ml.evaluation import write_json
from src.uncertainty.conformal import coverage_fraction, intervals, scale_values

SCHEMA_VERSION = 1
PREPROCESSING = "phase3-median-indicators-onehot-v1"


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def point_fingerprint(directory: Path) -> str:
    return hashlib.sha256(
        (file_hash(directory / "model.joblib") + file_hash(directory / "metadata.json")).encode()
    ).hexdigest()


def runtime_fingerprint() -> str:
    """DCF is code-backed, so saved joblib identity alone is insufficient."""
    source = Path(__file__).resolve().parents[1]
    paths = (
        "pricing/engine.py",
        "data/simulation.py",
        "data/features.py",
        "ml/models.py",
        "uncertainty/conformal.py",
        "uncertainty/ood.py",
    )
    return hashlib.sha256("".join(file_hash(source / path) for path in paths).encode()).hexdigest()


def validate_metadata(metadata: dict, point_directory: Path) -> None:
    if (
        metadata["schema_version"] != SCHEMA_VERSION
        or metadata["features"] != FEATURES
        or metadata["preprocessing"] != PREPROCESSING
    ):
        raise ValueError("Incompatible uncertainty schema/features/preprocessing")
    if metadata["point_model"] != "dcf" or metadata["point_fingerprint"] != point_fingerprint(point_directory):
        raise ValueError("Frozen DCF fingerprint mismatch")
    if metadata["runtime_fingerprint"] != runtime_fingerprint():
        raise ValueError("Pricing, feature or uncertainty implementation changed")
    for package, expected in metadata["versions"].items():
        if version(package) != expected:
            raise ValueError(f"Dependency mismatch for {package}")
    if metadata["active_method"] not in metadata["quantiles"]:
        raise ValueError("Missing active uncertainty method")
    levels = metadata["coverage_levels"]
    if len(set(levels)) != len(levels) or not levels:
        raise ValueError("Duplicate or empty coverage levels")
    n = metadata["calibration_n"]
    if type(n) is not int or n <= 0:
        raise ValueError("Invalid calibration sample size")
    for method, records in metadata["quantiles"].items():
        if method not in ("standard", "adaptive_fixed") or len(records) != len(levels):
            raise ValueError("Invalid quantile method or level count")
        previous = -1.0
        for level, record in sorted(zip(levels, records)):
            rank = ceil((n + 1) * coverage_fraction(level))
            if record["n"] != n or record["rank"] != rank or record["coverage"] != level:
                raise ValueError("Quantile rank metadata mismatch")
            if rank > n:
                if record["radius"] is not None or record["status"] != "unbounded":
                    raise ValueError("Insufficient sample must be unbounded")
                radius = np.inf
            else:
                radius = record["radius"]
                if radius is None or not np.isfinite(radius) or radius < 0 or record["status"] != "finite":
                    raise ValueError("Invalid quantile radius")
            if radius < previous:
                raise ValueError("Quantiles must be nested")
            previous = radius


class UncertaintyEngine:
    def __init__(self, point_model, metadata, detector=None):
        self.point_model = point_model
        self.metadata = metadata
        self.detector = detector

    def predict(self, rows: list[dict]) -> list[dict]:
        """Preserve batch order; invalid rows receive explicit errors and no valuation."""
        result = [None] * len(rows)
        valid, indices = [], []
        for index, row in enumerate(rows):
            try:
                feature_frame([row])
            except (ValueError, KeyError, TypeError, OverflowError) as error:
                result[index] = dict(status="invalid_input", error=str(error), price=None, intervals=[])
            else:
                valid.append(row)
                indices.append(index)
        if not valid:
            return result
        frame = feature_frame(valid)
        points = self.point_model.predict_frame(frame)
        diagnostics = (
            self.detector.score(frame)
            if self.detector
            else [
                dict(
                    anomaly_score=None,
                    ood=None,
                    out_of_range=[],
                    data_quality_warnings=[],
                    reliability_limitations=["OOD detection disabled"],
                )
            ]
            * len(valid)
        )
        method = self.metadata["active_method"]
        scale = scale_values(frame, method)
        bounds = [(record, *intervals(points, record, scale)) for record in self.metadata["quantiles"][method]]
        for position, index in enumerate(indices):
            factor = valid[position]["face_value"] / 100
            output = []
            for record, lower, upper in bounds:
                finite = record["status"] == "finite"
                output.append(
                    dict(
                        coverage=record["coverage"],
                        status=record["status"],
                        lower_100=float(lower[position]) if finite else None,
                        upper_100=float(upper[position]) if finite else None,
                        lower=float(lower[position] * factor) if finite else None,
                        upper=float(upper[position] * factor) if finite else None,
                    )
                )
            review = bool(
                diagnostics[position]["ood"]
                or points[position] <= 0
                or any(item["status"] == "unbounded" for item in output)
            )
            result[index] = dict(
                status="review_required" if review else "within_reference" if self.detector else "valid_unchecked",
                price=float(points[position] * factor),
                normalized_price=float(points[position]),
                intervals=output,
                method=method,
                **diagnostics[position],
            )
        return result


def save_artifacts(directory: Path, metadata: dict, detector) -> None:
    """Owner-only artifact generation, with manifest written last as completion marker."""
    directory.mkdir(parents=True, exist_ok=False)
    if detector is not None:
        joblib.dump(detector, directory / "ood.joblib")
        metadata = {**metadata, "ood_artifact_hash": file_hash(directory / "ood.joblib")}
    write_json(directory / "metadata.json", metadata)


def load_artifacts(directory: Path, point_directory: Path, *, trusted=False) -> UncertaintyEngine:
    if not trusted:
        raise ValueError("Loading local joblib artifacts requires trusted=True")
    metadata = json.loads((directory / "metadata.json").read_text())
    validate_metadata(metadata, point_directory)
    point = load_model(point_directory, trusted=True)
    if point.name != "dcf":
        raise ValueError("Only approved DCF is supported")
    detector = None
    if metadata["ood_enabled"]:
        if file_hash(directory / "ood.joblib") != metadata["ood_artifact_hash"]:
            raise ValueError("OOD artifact fingerprint mismatch")
        detector = joblib.load(directory / "ood.joblib")
        if detector.threshold != metadata["ood_threshold"] or list(detector.transform.feature_names_in_) != FEATURES:
            raise ValueError("OOD threshold or preprocessing mismatch")
    return UncertaintyEngine(point, metadata, detector)
