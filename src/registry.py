"""Реестр моделей MLflow: регистрация кандидатов и выбор champion."""

from __future__ import annotations

import os

import mlflow
from mlflow import MlflowClient

TRACKING_URI: str = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIMENT_NAME: str = "titanic"
MODEL_NAME: str = "titanic-survival-classifier"
CHAMPION_ALIAS: str = "champion"
METRIC_NAME: str = "accuracy"


def get_client() -> MlflowClient:
    """Настроить MLflow на хранилище и вернуть клиент реестра."""
    mlflow.set_tracking_uri(TRACKING_URI)
    return MlflowClient()
