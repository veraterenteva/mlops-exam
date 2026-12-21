# mlops-exam

MLOps exam project foundation — Titanic survival prediction pipeline.

The project follows a cookiecutter-style data-science layout with `src/` for
source code, `tests/` for the test suite, and `data/` for raw/processed data.
Later phases add Docker, MLFlow, ONNX and other MLOps tooling on top of this base.

## Project structure

```
.
├── data/
│   ├── raw/        # downloaded datasets (gitignored)
│   └── processed/  # transformed datasets (gitignored)
├── src/            # source code (data loading, preprocessing, training)
├── tests/          # pytest test suite (TDD)
├── pyproject.toml  # project metadata + uv dependencies
└── uv.lock         # locked dependencies
```

## Environment

Managed with [`uv`](https://docs.astral.sh/uv/). Requires Python `>=3.14`.

```bash
uv sync          # install base + dev dependencies
uv run pytest    # run the test suite (with coverage)
```

Base dependencies: `numpy`, `pandas`, `scikit-learn`.
Dev dependencies: `pytest`, `pytest-cov`, `ruff`, `ty`.

---

## Notebook analysis (Titanic tutorial)

Source: [`titanic-tutorial.ipynb`](titanic-tutorial.ipynb) — the Kaggle
"Titanic — Machine Learning from Disaster" getting-started tutorial.

### Overview

The notebook loads the classic Kaggle Titanic `train.csv` / `test.csv` datasets,
performs a minimal one-hot-encoding preprocessing step, and fits a
`RandomForestClassifier` to predict survival (`Survived`). The final output is a
`submission.csv` in the Kaggle submission format.

### Data columns

| Column | Type | Used in model? |
|--------|------|----------------|
| `PassengerId` | int | Only for the output submission |
| `Survived`   | int (0/1) | Target variable (train only) |
| `Pclass`     | int (1/2/3) | feature |
| `Name`       | string | not used |
| `Sex`        | string (`male`/`female`) | feature (one-hot encoded) |
| `Age`        | float | not used |
| `SibSp`      | int | feature |
| `Parch`      | int | feature |
| `Ticket`     | string | not used |
| `Fare`       | float | not used |
| `Cabin`      | string | not used |
| `Embarked`   | string | not used |

Only 4 features are used: `Pclass`, `Sex`, `SibSp`, `Parch`.

### Preprocessing

Minimal — a single one-hot encoding step:

```python
features = ["Pclass", "Sex", "SibSp", "Parch"]
X = pd.get_dummies(train_data[features])
X_test = pd.get_dummies(test_data[features])
```

- Feature selection: `Pclass`, `Sex`, `SibSp`, `Parch`.
- One-hot encoding via `pd.get_dummies`.
- No explicit column dropping, no missing-value handling, no scaling, no other
  feature engineering.

> Caveat for a robust implementation: `pd.get_dummies` is applied separately to
> train and test, so column sets can diverge on unseen categories. A proper
> re-implementation should use a consistent encoder (e.g. `OneHotEncoder` with
> `handle_unknown="ignore"`) to guarantee train/test feature alignment.

### Train / test split

No `train_test_split` from scikit-learn is used. The split is pre-defined by the
Kaggle competition: `train.csv` for training, `test.csv` for prediction.

### Model & training

```python
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=1)
model.fit(X, y)
predictions = model.predict(X_test)
```

- Model: `RandomForestClassifier`
- Hyperparameters: `n_estimators=100`, `max_depth=5`, `random_state=1`
- Output: `submission.csv` with columns `PassengerId` and `Survived`
  (`index=False`).
