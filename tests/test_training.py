"""Tests for Titanic model training and submission output (``src.train``)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.train import MODEL_PARAMS, predict, save_submission, train_model


@pytest.fixture
def X() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Pclass_1": [0, 1, 0, 0],
            "Pclass_2": [0, 0, 1, 0],
            "Pclass_3": [1, 0, 0, 1],
            "Sex_female": [0, 1, 1, 0],
            "Sex_male": [1, 0, 0, 1],
            "SibSp": [1, 1, 0, 0],
            "Parch": [0, 0, 0, 0],
        }
    )


@pytest.fixture
def y() -> pd.Series:
    return pd.Series([0, 1, 1, 0], name="Survived")


def test_model_params_are_reproducible() -> None:
    assert MODEL_PARAMS == {"n_estimators": 100, "max_depth": 5, "random_state": 1}


def test_train_model_returns_fitted_classifier(X: pd.DataFrame, y: pd.Series) -> None:
    model = train_model(X, y)

    assert isinstance(model, RandomForestClassifier)
    assert hasattr(model, "estimators_")


def test_train_model_uses_expected_hyperparameters(X: pd.DataFrame, y: pd.Series) -> None:
    model = train_model(X, y)

    assert model.n_estimators == 100
    assert model.max_depth == 5
    assert model.random_state == 1


def test_predictions_have_correct_shape_and_values(X: pd.DataFrame, y: pd.Series) -> None:
    model = train_model(X, y)
    preds = predict(model, X)

    assert isinstance(preds, np.ndarray)
    assert preds.shape == (len(X),)
    assert set(np.unique(preds)).issubset({0, 1})


def test_save_submission_writes_csv_with_no_index(
    tmp_path: Path, X: pd.DataFrame, y: pd.Series
) -> None:
    model = train_model(X, y)
    preds = predict(model, X)
    passenger_ids = pd.Series([892, 893, 894, 895], name="PassengerId")
    out = tmp_path / "submission.csv"

    save_submission(passenger_ids, preds, out)

    assert out.exists()
    df = pd.read_csv(out)
    assert list(df.columns) == ["PassengerId", "Survived"]
    assert len(df) == 4

    first_line = out.read_text(encoding="utf-8").splitlines()[0]
    assert first_line == "PassengerId,Survived"
