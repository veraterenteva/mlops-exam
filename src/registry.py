'''Реестр моделей MLflow: регистрация кандидатов и выбор champion.'''

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from sklearn.base import BaseEstimator

from src.preprocessing import TitanicEncoder

TRACKING_URI: str = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIMENT_NAME: str = "titanic"
MODEL_NAME: str = "titanic-survival-classifier"
CHAMPION_ALIAS: str = "champion"
METRIC_NAME: str = "accuracy"
SKOPS_TRUSTED_TYPES: list[str] = ["sklearn.tree._tree.Tree"]
MODEL_ARTIFACT_PATH: str = "model"
ENCODER_ARTIFACT_DIR: str = "encoder"
ENCODER_FILE_NAME: str = "encoder.joblib"


def get_client() -> MlflowClient:
    '''Настроить MLflow на хранилище и вернуть клиент реестра.'''
    mlflow.set_tracking_uri(TRACKING_URI)
    return MlflowClient()


def register_candidate(
    model: BaseEstimator,
    encoder: TitanicEncoder,
    params: dict[str, Any],
    metrics: dict[str, float],
) -> ModelVersion:
    '''Залогировать запуск и зарегистрировать новую версию модели.

    Модель и энкодер сохраняются в одном запуске MLflow, чтобы их версии
    всегда совпадали. Алиас champion функция не меняет.
    '''
    get_client()
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run():
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        info = mlflow.sklearn.log_model(
            model,
            name=MODEL_ARTIFACT_PATH,
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            encoder_path = Path(tmp_dir) / ENCODER_FILE_NAME
            joblib.dump(encoder, encoder_path)
            mlflow.log_artifact(str(encoder_path), ENCODER_ARTIFACT_DIR)

        return mlflow.register_model(info.model_uri, MODEL_NAME)
