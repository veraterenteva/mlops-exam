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


def register_with_accuracy(
    fitted: tuple[BaseEstimator, TitanicEncoder], accuracy: float
) -> int:
    '''Зарегистрировать версию с заданной accuracy и вернуть её номер.'''
    model, encoder = fitted
    version = registry.register_candidate(model, encoder, {}, {"accuracy": accuracy})
    return int(version.version)


def champion_version() -> int:
    '''Вернуть номер версии, на которую указывает алиас champion.'''
    client = registry.get_client()
    return int(
        client.get_model_version_by_alias(
            registry.MODEL_NAME, registry.CHAMPION_ALIAS
        ).version
    )


def test_first_version_becomes_champion(
    fitted: tuple[BaseEstimator, TitanicEncoder],
) -> None:
    version = register_with_accuracy(fitted, 0.7)

    assert registry.promote_if_better(version) is True
    assert champion_version() == version


def test_better_version_replaces_champion(
    fitted: tuple[BaseEstimator, TitanicEncoder],
) -> None:
    registry.promote_if_better(register_with_accuracy(fitted, 0.7))
    better = register_with_accuracy(fitted, 0.8)

    assert registry.promote_if_better(better) is True
    assert champion_version() == better


def test_worse_version_keeps_champion(
    fitted: tuple[BaseEstimator, TitanicEncoder],
) -> None:
    first = register_with_accuracy(fitted, 0.8)
    registry.promote_if_better(first)
    worse = register_with_accuracy(fitted, 0.7)

    assert registry.promote_if_better(worse) is False
    assert champion_version() == first


def test_equal_version_replaces_champion(
    fitted: tuple[BaseEstimator, TitanicEncoder],
) -> None:
    registry.promote_if_better(register_with_accuracy(fitted, 0.8))
    equal = register_with_accuracy(fitted, 0.8)

    assert registry.promote_if_better(equal) is True
    assert champion_version() == equal


def test_load_champion_returns_equivalent_model_and_encoder(
    fitted: tuple[BaseEstimator, TitanicEncoder],
) -> None:
    model, encoder = fitted
    registry.promote_if_better(register_with_accuracy(fitted, 0.8))

    loaded_model, loaded_encoder = registry.load_champion()

    names = list(encoder.get_feature_names_out())
    assert list(loaded_encoder.get_feature_names_out()) == names
    sample = pd.DataFrame([[1] * len(names)], columns=names)
    assert loaded_model.predict(sample).tolist() == model.predict(sample).tolist()


def test_load_champion_without_alias_raises(
    fitted: tuple[BaseEstimator, TitanicEncoder],
) -> None:
    register_with_accuracy(fitted, 0.8)

    with pytest.raises(LookupError):
        registry.load_champion()
