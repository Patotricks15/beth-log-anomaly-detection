"""Training, thresholding and evaluation for the Isolation Forest and the supervised baseline."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from beth_anomaly.data import PROJECT_ROOT, benign_mask, load_split
from beth_anomaly.features import FEATURE_COLUMNS, EventNameFrequency, build_features

MODEL_PATH = PROJECT_ROOT / "models" / "isolation_forest.joblib"
RANDOM_STATE = 42
VALIDATION_ALERT_RATE = 0.01


def fit_isolation_forest(X: pd.DataFrame, random_state: int = RANDOM_STATE) -> IsolationForest:
    model = IsolationForest(n_estimators=200, max_samples=256, random_state=random_state, n_jobs=-1)
    return model.fit(X)


def anomaly_scores(model: IsolationForest, X: pd.DataFrame) -> np.ndarray:
    """Higher score means more anomalous."""
    return -model.score_samples(X)


def unsupervised_threshold(validation_scores: np.ndarray, alert_rate: float = VALIDATION_ALERT_RATE) -> float:
    """Label-free cut-off: flags `alert_rate` of validation events, which are benign-only in BETH."""
    return float(np.quantile(validation_scores, 1 - alert_rate))


def fit_supervised(X: pd.DataFrame, y: pd.Series) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(
        max_iter=300, class_weight="balanced", random_state=RANDOM_STATE
    )
    return model.fit(X, y)


def f1_optimal_threshold(y_true: pd.Series, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def evaluate(y_true: pd.Series, scores: np.ndarray, threshold: float) -> dict[str, float]:
    y_pred = (scores >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "alert_rate": float(y_pred.mean()),
        "threshold": float(threshold),
    }


def train_unsupervised(train: pd.DataFrame, validation: pd.DataFrame) -> dict[str, Any]:
    benign = train[benign_mask(train)]
    encoder = EventNameFrequency().fit(benign["event_name"])
    model = fit_isolation_forest(build_features(benign, encoder))
    threshold = unsupervised_threshold(anomaly_scores(model, build_features(validation, encoder)))
    return {"model": model, "encoder": encoder, "threshold": threshold}


def save_bundle(bundle: dict[str, Any], path: Path = MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_bundle(path: Path = MODEL_PATH) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found at {path}. Run `python -m beth_anomaly.train` to create it."
        )
    return joblib.load(path)


def main() -> None:
    bundle = train_unsupervised(load_split("train"), load_split("validation"))
    save_bundle(bundle)
    print(f"Saved {MODEL_PATH} (features: {FEATURE_COLUMNS}, threshold={bundle['threshold']:.6f})")


if __name__ == "__main__":
    main()
