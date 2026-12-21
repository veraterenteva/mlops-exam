"""Model training and Kaggle submission output for the Titanic pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

MODEL_PARAMS: dict[str, int] = {"n_estimators": 100, "max_depth": 5, "random_state": 1}


def train_model(X: pd.DataFrame, y: pd.Series) -> RandomForestClassifier:
    """Fit a ``RandomForestClassifier`` on ``X``/``y`` and return the model."""
    model = RandomForestClassifier(**MODEL_PARAMS)
    model.fit(X, y)
    return model


def predict(model: RandomForestClassifier, X: pd.DataFrame) -> np.ndarray:
    """Return binary predictions for ``X`` as a 1-D ``numpy.ndarray``."""
    return model.predict(X)


def save_submission(
    passenger_ids: pd.Series,
    predictions: np.ndarray,
    output_path: str | Path,
) -> None:
    """Write a Kaggle ``submission.csv`` with ``PassengerId`` and ``Survived``."""
    output = pd.DataFrame({"PassengerId": passenger_ids, "Survived": predictions})
    output.to_csv(output_path, index=False)
