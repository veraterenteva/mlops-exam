# mlops-exam

This project trains a random forest to predict Titanic passenger survival.
Docker Compose runs the three pipeline stages in order and checks the predictions.

## Run with Docker Compose

Start Docker with Compose v2.20.2 or newer. Run these commands from the
repository root. The first build and uncached downloads need internet access.

```bash
docker compose up --build --wait
docker compose ps -a
docker compose logs prepare train predict
curl -fsS http://127.0.0.1:8000/health
```

Each stage starts after the previous one exits successfully. An exit code of
zero is expected for all three jobs. Only the health service stays running.

| Stage | Output on the host |
| --- | --- |
| `prepare` | Cached CSVs in `data/raw/`, encoded CSVs in `data/processed/` and `models/encoder.pkl` |
| `train` | `models/model.pkl` and `models/metrics.json` with training accuracy |
| `predict` | `models/submission.csv` with one prediction per test passenger |

**Demo data.** The loader uses the same public CSV for both downloads.
For a separate Kaggle test set, place the competition files at
`data/raw/train.csv` and `data/raw/test.csv` before running the pipeline.
Compose sets `MLOPS_RAW_DIR=/app/data/raw` to reuse these files. Outside
Compose, the pipeline defaults to `~/.cache/mlops-exam/raw/`. Set
`MLOPS_RAW_DIR=data/raw` to use the same files locally.
Existing files take precedence over downloads. Training accuracy measures
performance on the training rows only.

The Docker healthcheck calls `GET /health` every 10 seconds after startup.
A healthy response is HTTP 200 with `{"status":"ok"}`. The endpoint returns
HTTP 503 if the submission is missing, empty, has the wrong columns, contains
non-binary predictions, or fails to match the test passenger IDs in order.

Stop the service and remove the containers with the command below. Bind mounts
keep the data and models on the host. Running the pipeline again overwrites
the processed files and model outputs.

```bash
docker compose down
```

## Model Registry

Model versions are stored in the MLflow registry. By default it is a local
sqlite database `mlflow.db` in the project root; override the address with the
`MLFLOW_TRACKING_URI` environment variable. The model is named
`titanic-survival-classifier`, and the `champion` alias points to the version
with the best `accuracy`.

| Function in `src/registry.py` | What it does |
| --- | --- |
| `register_candidate(model, encoder, params, metrics)` | Logs a run and registers a new model version. The encoder is saved as an artifact of the same run as the model. |
| `promote_if_better(version)` | Moves `champion` to the version if its `accuracy` is not worse than the current one. On a tie the newer version wins. |
| `load_champion()` | Returns the `(model, encoder)` pair of the `champion` version. Raises `LookupError` if the alias is not assigned. |

```python
from src.registry import load_champion, promote_if_better, register_candidate

version = register_candidate(model, encoder, params, {"accuracy": 0.81})
promote_if_better(version.version)
model, encoder = load_champion()
```

Predict on the test data with the `champion` model:

```bash
uv run python -m src.predict_registry
```

The result is written to `models/submission_registry.csv`; the
`models/submission.csv` of the regular `predict` stage is left untouched. The
data comes from `MLOPS_RAW_DIR` or the `~/.cache/mlops-exam/raw/` cache, as in
the pipeline.

Browse versions and metrics in the browser:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

**Limitations.**

- The registry does not compute metrics: `accuracy` is passed in as a ready
  value. The pipeline currently logs only `train_accuracy` on the training
  rows, so `champion` should be chosen by a metric on a held-out set.
- The pipeline does not call `register_candidate` and `promote_if_better` yet,
  so `champion` does not exist until a version is registered manually.
- The encoder is loaded with `joblib.load`, which uses pickle. Load artifacts
  only from a trusted store.
- The registry tests use a temporary sqlite database and do not touch
  `mlflow.db`:
  `uv run pytest tests/test_registry.py tests/test_predict_registry.py`.

## Project structure

```
.
├── data/
│   ├── raw/        # downloaded datasets (gitignored)
│   └── processed/  # transformed datasets (gitignored)
├── models/         # generated models, metrics and predictions (gitignored)
├── Dockerfile      # shared Python runtime
├── docker-compose.yml
├── notebooks/      # exploration notebooks
├── src/            # source code (data loading, preprocessing, training)
├── tests/          # pytest test suite (TDD)
├── pyproject.toml  # project metadata + uv dependencies
├── uv.lock         # locked dependencies
├── params.yaml     # model hyperparameters tracked by DVC
├── dvc.yaml        # DVC pipeline (prepare, train, predict)
└── dvc.lock        # DVC pipeline state and output hashes
```

## Environment

Managed with [`uv`](https://docs.astral.sh/uv/). Requires Python `>=3.14`.

```bash
uv sync          # install base + dev dependencies
uv run pytest    # run the test suite (with coverage)
```

Base dependencies: `numpy`, `pandas`, `scikit-learn`, `pyyaml`, `mlflow`.
Dev dependencies: `dvc`, `pytest`, `pytest-cov`, `ruff`, `ty`.

## Reproduce with DVC

The three stages are defined in `dvc.yaml`; their data and model outputs are
tracked by DVC and the resolved run is committed in `dvc.lock`. Model
hyperparameters are kept in `params.yaml` and read by the training code.

```bash
uv run dvc repro   # run only the changed stages, in order
uv run dvc status  # show data/pipeline drift
uv run dvc push    # send cached outputs to the local remote
uv run dvc pull    # restore outputs from the local remote
```

The default remote is local: `../.dvc-store` relative to `.dvc/`, i.e. a
`.dvc-store/` directory next to the repository. Change it with
`uv run dvc remote add -d <name> <url>` (S3, GCS, SSH, etc.) to share data with
other machines. `dvc repro` runs locally and downloads the public CSVs into
`data/raw/` on the first run.

---

## Notebook analysis (Titanic tutorial)

Source: [`notebooks/titanic-tutorial.ipynb`](notebooks/titanic-tutorial.ipynb) — the
Kaggle "Titanic — Machine Learning from Disaster" getting-started tutorial.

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
