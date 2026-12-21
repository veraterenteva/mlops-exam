'''Тесты реестра моделей (``src.registry``).'''

from pathlib import Path

import mlflow
import pandas as pd
import pytest
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier

from src import registry
from src.preprocessing import TitanicEncoder


@pytest.fixture(autouse=True)
def isolated_mlflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    '''Направить MLflow во временную sqlite-базу и временную папку артефактов.'''
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setattr(registry, "TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    mlflow.create_experiment(
        registry.EXPERIMENT_NAME,
        artifact_location=(tmp_path / "artifacts").as_uri(),
    )


@pytest.fixture
def fitted() -> tuple[BaseEstimator, TitanicEncoder]:
    '''Обучить крошечную модель и энкодер на четырёх пассажирах.'''
    raw = pd.DataFrame(
        {
            "Pclass": [1, 2, 3, 3],
            "Sex": ["female", "female", "male", "male"],
            "SibSp": [0, 1, 0, 1],
            "Parch": [0, 0, 1, 0],
        }
    )
    target = pd.Series([1, 1, 0, 0])
    encoder = TitanicEncoder()
    model = RandomForestClassifier(n_estimators=5, random_state=1)
    model.fit(encoder.fit_transform(raw), target)
    return model, encoder


def test_register_candidate_creates_model_version(
    fitted: tuple[BaseEstimator, TitanicEncoder],
) -> None:
    model, encoder = fitted

    version = registry.register_candidate(
        model, encoder, {"n_estimators": 5}, {"accuracy": 0.75}
    )

    assert version.name == registry.MODEL_NAME
    assert version.version == 1


def test_register_candidate_increments_version(
    fitted: tuple[BaseEstimator, TitanicEncoder],
) -> None:
    model, encoder = fitted
    registry.register_candidate(model, encoder, {}, {"accuracy": 0.5})

    second = registry.register_candidate(model, encoder, {}, {"accuracy": 0.6})

    assert second.version == 2


def test_register_candidate_logs_params_and_metrics(
    fitted: tuple[BaseEstimator, TitanicEncoder],
) -> None:
    model, encoder = fitted

    version = registry.register_candidate(
        model, encoder, {"n_estimators": 5}, {"accuracy": 0.75}
    )

    run = registry.get_client().get_run(version.run_id)
    assert run.data.params["n_estimators"] == "5"
    assert run.data.metrics["accuracy"] == 0.75


def test_register_candidate_saves_encoder_artifact(
    fitted: tuple[BaseEstimator, TitanicEncoder],
) -> None:
    model, encoder = fitted

    version = registry.register_candidate(model, encoder, {}, {"accuracy": 0.75})

    artifacts = registry.get_client().list_artifacts(
        version.run_id, registry.ENCODER_ARTIFACT_DIR
    )
    assert [item.path for item in artifacts] == [
        f"{registry.ENCODER_ARTIFACT_DIR}/{registry.ENCODER_FILE_NAME}"
    ]
