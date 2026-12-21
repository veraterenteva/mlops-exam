'''Реестр моделей MLflow: регистрация кандидатов и выбор champion.'''

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.artifacts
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


def get_metric(client: MlflowClient, version: int) -> float:
    '''Вернуть значение метрики отбора для версии модели из её запуска.'''
    model_version = client.get_model_version(MODEL_NAME, str(version))
    if model_version.run_id is None:
        raise ValueError(f"У версии {version} нет связанного запуска MLflow.")
    return client.get_run(model_version.run_id).data.metrics[METRIC_NAME]


def promote_if_better(version: int) -> bool:
    '''Перевести алиас champion на версию, если её метрика не хуже текущей.

    Если champion ещё нет, им становится переданная версия. При равных
    метриках побеждает более новая версия. Возвращает True, если алиас
    перемещён, и False, если текущий champion остался прежним.
    '''
    client = get_client()
    aliases = client.get_registered_model(MODEL_NAME).aliases
    current = aliases.get(CHAMPION_ALIAS)

    if current is not None and get_metric(client, int(current)) > get_metric(
        client, version
    ):
        return False

    client.set_registered_model_alias(MODEL_NAME, CHAMPION_ALIAS, str(version))
    return True


def load_champion() -> tuple[BaseEstimator, TitanicEncoder]:
    '''Загрузить модель и энкодер версии, на которую указывает алиас champion.

    Возвращает пару (модель, энкодер). Энкодер нужно применять к сырым данным
    перед моделью. Если алиас ещё никому не назначен, выбрасывает LookupError.
    '''
    client = get_client()
    aliases = client.get_registered_model(MODEL_NAME).aliases
    if CHAMPION_ALIAS not in aliases:
        raise LookupError(f"Алиас {CHAMPION_ALIAS} ещё не назначен ни одной версии.")

    version = client.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
    if version.run_id is None:
        raise ValueError(f"У версии {version.version} нет связанного запуска MLflow.")

    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{CHAMPION_ALIAS}")
    encoder_path = mlflow.artifacts.download_artifacts(
        run_id=version.run_id,
        artifact_path=f"{ENCODER_ARTIFACT_DIR}/{ENCODER_FILE_NAME}",
    )
    return model, joblib.load(encoder_path)
