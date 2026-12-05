"""Candidate construction and trusted-local persistence. Importing never fits."""
from dataclasses import dataclass
import json
from importlib.metadata import version
from pathlib import Path
import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from src.data.features import NUMERIC, CATEGORICAL, FEATURES, feature_frame


def preprocessor(scale: bool) -> ColumnTransformer:
    steps = [("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("numeric", Pipeline(steps), NUMERIC),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
                                  ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CATEGORICAL)],
        remainder="drop", verbose_feature_names_out=True)


@dataclass
class PointModel:
    name: str
    transform: object = None
    estimator: object = None

    def predict_frame(self, frame):
        baseline = frame["baseline_100"].to_numpy()
        if self.name == "dcf":
            result = baseline
        else:
            result = self.estimator.predict(self.transform.transform(frame))
            if self.name == "hybrid":
                result = baseline + result
        result = np.asarray(result, dtype=float)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite model prediction requires review")
        return result

    def predict(self, rows: list[dict]) -> list[dict]:
        if not rows:
            return []
        frame = feature_frame(rows)
        values = self.predict_frame(frame)
        outputs = []
        for row, value, base in zip(rows, values, frame["baseline_100"]):
            scale = row["face_value"] / 100
            outputs.append(dict(price=value*scale, normalized_price=value, baseline_price=base*scale,
                                ml_adjustment=(value-base)*scale, status="review_required" if value <= 0 else "ok"))
        return outputs


def candidate(name: str, seed: int, device: str, variant: int = 0) -> PointModel:
    if name == "dcf":
        return PointModel(name)
    if name == "ridge":
        estimator = Ridge(alpha=(1.0, 10.0)[variant])
    elif name == "forest":
        estimator = RandomForestRegressor(n_estimators=120, max_depth=(10, 16)[variant], min_samples_leaf=5, random_state=seed, n_jobs=1)
    elif name in ("xgboost", "hybrid"):
        estimator = XGBRegressor(n_estimators=400, max_depth=(3, 5)[variant], learning_rate=0.05,
                                 min_child_weight=5, subsample=1, colsample_bytree=1, reg_lambda=10,
                                 tree_method="hist", max_bin=128, device=device, n_jobs=1,
                                 random_state=seed, objective="reg:squarederror", early_stopping_rounds=30)
    else:
        raise ValueError(f"Unknown candidate {name}")
    return PointModel(name, preprocessor(name == "ridge"), estimator)


def save_model(model: PointModel, directory: Path, metadata: dict) -> None:
    """Write a new artifact directory, avoiding accidental overwrite of frozen models."""
    directory.mkdir(parents=True, exist_ok=False)
    joblib.dump(model, directory / "model.joblib")
    if model.name in ("xgboost", "hybrid"):
        model.estimator.save_model(directory / "booster.ubj")
    from src.ml.evaluation import write_json
    write_json(directory / "metadata.json", {**metadata, "name": model.name, "features": FEATURES})


def load_model(directory: Path, *, trusted: bool = False) -> PointModel:
    """Load once per process, only from an explicitly trusted local directory."""
    if not trusted:
        raise ValueError("Joblib requires trusted=True for locally produced artifacts")
    metadata = json.loads((directory / "metadata.json").read_text())
    if metadata["features"] != FEATURES:
        raise ValueError("Artifact feature schema differs from runtime")
    for name, expected in metadata.get("versions", {}).items():
        if version(name) != expected:
            raise ValueError(f"Artifact requires {name}=={expected}")
    model = joblib.load(directory / "model.joblib")
    if model.name != metadata["name"]:
        raise ValueError("Artifact identity mismatch")
    return model
