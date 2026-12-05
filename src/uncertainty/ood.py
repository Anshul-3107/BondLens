"""Training-only Isolation Forest and deterministic reference support checks."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from src.data.features import FEATURES, NUMERIC, CATEGORICAL
from src.ml.models import preprocessor


@dataclass
class OODDetector:
    transform: object
    forest: object
    threshold: float
    minimum: dict
    maximum: dict
    categories: dict

    @classmethod
    def fit(cls, training_frame, validation_frame, seed=42, acceptance=0.95):
        """Owner-only fitting. High anomaly scores mean more unusual inputs."""
        if not 0 < acceptance < 1 or not len(training_frame) or not len(validation_frame):
            raise ValueError("Need nonempty training/validation and acceptance in (0,1)")
        transform = preprocessor(False)
        train = transform.fit_transform(training_frame[FEATURES])
        forest = IsolationForest(n_estimators=100, max_samples=min(256,len(train)), contamination="auto", random_state=seed, n_jobs=1)
        forest.fit(train)
        validation_scores = -forest.score_samples(transform.transform(validation_frame[FEATURES]))
        threshold = float(np.quantile(validation_scores, acceptance, method="higher"))
        return cls(transform, forest, threshold, training_frame[NUMERIC].min().to_dict(),
                   training_frame[NUMERIC].max().to_dict(),
                   {name:set(training_frame[name].dropna()) for name in CATEGORICAL})

    def score(self, frame) -> list[dict]:
        ordered = frame[FEATURES]
        values = -self.forest.score_samples(self.transform.transform(ordered))
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite anomaly score")
        result = []
        for (_, row), value in zip(ordered.iterrows(), values):
            outside = [name for name in NUMERIC if not pd.isna(row[name]) and
                       (not np.isfinite(self.minimum[name]) or row[name] < self.minimum[name] or row[name] > self.maximum[name])]
            unknown = [name for name in CATEGORICAL if row[name] not in self.categories[name]]
            missing = [name for name in FEATURES if row.isna()[name]]
            flag = bool(value > self.threshold or outside or unknown)
            result.append(dict(anomaly_score=float(value), ood=flag, out_of_range=outside,
                               unfamiliar_categories=unknown, data_quality_warnings=[f"missing:{name}" for name in missing],
                               reliability_limitations=["Anomaly scores are not correctness probabilities", "Reference support does not establish prediction reliability"]))
        return result
