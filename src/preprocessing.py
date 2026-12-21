"""Feature selection and one-hot encoding for the Titanic dataset.

The encoding is train/test-consistent: categories are learned during ``fit``
and unknown categories are mapped to all-zero dummies during ``transform``
(no crash), guaranteeing identical output columns across splits.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.preprocessing import OneHotEncoder

FEATURES: list[str] = ["Pclass", "Sex", "SibSp", "Parch"]
CATEGORICAL_FEATURES: list[str] = ["Pclass", "Sex"]
NUMERIC_FEATURES: list[str] = ["SibSp", "Parch"]


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """Select only the model features from ``df``.

    Raises
    ------
    KeyError
        If any of the required feature columns is missing.
    """
    return df[FEATURES]


class TitanicEncoder:
    """One-hot encode categorical features and passthrough numeric features.

    Uses a fitted :class:`sklearn.preprocessing.OneHotEncoder` internally so
    that the output columns are consistent between ``fit_transform`` and
    ``transform``, even when the test split contains unseen categories.
    """

    def __init__(
        self,
        categorical_features: list[str] | None = None,
        numeric_features: list[str] | None = None,
    ) -> None:
        self.categorical_features = (
            CATEGORICAL_FEATURES if categorical_features is None else categorical_features
        )
        self.numeric_features = (
            NUMERIC_FEATURES if numeric_features is None else numeric_features
        )
        self._encoder: OneHotEncoder | None = None
        self._feature_names_out: list[str] | None = None

    def fit(self, df: pd.DataFrame) -> TitanicEncoder:
        """Learn the categories from ``df``."""
        self._encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self._encoder.fit(df[self.categorical_features])
        cat_names = list(self._encoder.get_feature_names_out(self.categorical_features))
        self._feature_names_out = cat_names + list(self.numeric_features)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode ``df`` using the learned categories.

        Raises
        ------
        NotFittedError
            If called before :meth:`fit`.
        """
        if self._encoder is None:
            raise NotFittedError("TitanicEncoder не обучен: вызовите fit() перед transform().")

        encoded = self._encoder.transform(df[self.categorical_features])
        encoded_df = pd.DataFrame(encoded, columns=self._encoder.get_feature_names_out(self.categorical_features))
        numeric_df = df[self.numeric_features].reset_index(drop=True)
        encoded_df = encoded_df.reset_index(drop=True)

        result = pd.concat([encoded_df, numeric_df], axis=1)
        result.columns = list(result.columns)
        return result

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit on ``df`` and return its encoded representation."""
        return self.fit(df).transform(df)

    @property
    def feature_names_in_(self) -> list[str]:
        return list(self._feature_names_out) if self._feature_names_out else []

    def get_feature_names_out(self) -> np.ndarray:
        """Return the output column names as a numpy array."""
        if self._feature_names_out is None:
            raise NotFittedError("TitanicEncoder не обучен.")
        return np.asarray(self._feature_names_out)
