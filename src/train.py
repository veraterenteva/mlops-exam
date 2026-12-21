"""Model training and Kaggle submission output for the Titanic pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier

_MODEL_PARAMS_DEFAULT: dict[str, int] = {"n_estimators": 100, "max_depth": 5, "random_state": 1}
_PARAMS_PATH = Path(__file__).resolve().parent.parent / "params.yaml"


def _load_model_params() -> dict[str, int]:
    if _PARAMS_PATH.exists():
        data: dict[str, Any] = yaml.safe_load(_PARAMS_PATH.read_text()) or {}
        train_params = data.get("train", {})
        if train_params:
            return {key: int(value) for key, value in train_params.items()}
    return dict(_MODEL_PARAMS_DEFAULT)


MODEL_PARAMS: dict[str, int] = _load_model_params()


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
