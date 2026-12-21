"""Tests for Titanic feature selection and one-hot encoding (``src.preprocessing``)."""

import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from src.preprocessing import FEATURES, TitanicEncoder, select_features


@pytest.fixture
def train_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "PassengerId": [1, 2, 3, 4],
            "Survived": [0, 1, 1, 0],
            "Pclass": [3, 1, 3, 2],
            "Sex": ["male", "female", "female", "male"],
            "SibSp": [1, 1, 0, 0],
            "Parch": [0, 0, 0, 0],
            "Age": [22.0, 38.0, 26.0, 35.0],
        }
    )


def test_features_constant_is_expected() -> None:
    assert FEATURES == ["Pclass", "Sex", "SibSp", "Parch"]


def test_select_features_returns_expected_columns(train_df: pd.DataFrame) -> None:
    selected = select_features(train_df)

    assert isinstance(selected, pd.DataFrame)
    assert list(selected.columns) == FEATURES


def test_select_features_raises_on_missing_column(train_df: pd.DataFrame) -> None:
    with pytest.raises(KeyError):
        select_features(train_df.drop(columns=["Sex"]))


def test_fit_transform_creates_expected_dummies(train_df: pd.DataFrame) -> None:
    encoder = TitanicEncoder()
    encoded = encoder.fit_transform(train_df)

    assert isinstance(encoded, pd.DataFrame)
    expected = {
        "Pclass_1",
        "Pclass_2",
        "Pclass_3",
        "Sex_female",
        "Sex_male",
        "SibSp",
        "Parch",
    }
    assert set(encoded.columns) == expected


def test_transform_handles_unseen_categories_consistently(train_df: pd.DataFrame) -> None:
    encoder = TitanicEncoder()
    train_encoded = encoder.fit_transform(train_df)

    test_df = pd.DataFrame(
        {
            "Pclass": [3, 99],
            "Sex": ["male", "unknown"],
            "SibSp": [0, 0],
            "Parch": [0, 0],
        }
    )
    test_encoded = encoder.transform(test_df)

    assert list(test_encoded.columns) == list(train_encoded.columns)

    unknown_row = test_encoded.iloc[1]
    assert (unknown_row[["Sex_female", "Sex_male"]] == 0).all()
    assert (unknown_row[["Pclass_1", "Pclass_2", "Pclass_3"]] == 0).all()


def test_transform_before_fit_raises() -> None:
    encoder = TitanicEncoder()
    df = pd.DataFrame({"Pclass": [1], "Sex": ["male"], "SibSp": [0], "Parch": [0]})

    with pytest.raises(NotFittedError):
        encoder.transform(df)
