"""Command-line entry point of the Titanic pipeline: ``prepare``, ``train``, ``predict``.

Every stage is one command, ``python -m src.pipeline <stage>``. A stage reads
what the previous one left in ``data/`` and ``models/`` and writes its own files
there, so the stages share no in-memory state and can run one after the other in
separate containers.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
from collections.abc import Callable
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.metrics import precision_score, recall_score

from src.data_loading import DEFAULT_SAVE_DIR, load_data
from src.preprocessing import TitanicEncoder
from src.train import MODEL_PARAMS, predict, save_submission, train_model

PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")

LABEL = "Survived"
ID = "PassengerId"

# What every stage prints: counts and metrics.
Report = dict[str, int | float]


def run_prepare(
    raw_dir: str | Path | None = None,
    processed_dir: str | Path = PROCESSED_DIR,
    models_dir: str | Path = MODELS_DIR,
    source_url: str | None = None,
) -> Report:
    """Download both datasets, fit the encoder on the train set, encode both sets.

    The encoder learns the categories from the train set only, so the test set
    gets the same columns. It is saved for predictions on new data.

    Parameters
    ----------
    raw_dir:
        Defaults to ``MLOPS_RAW_DIR`` or the local download cache.
    processed_dir:
        Folder for the encoded train and test sets.
    models_dir:
        Folder for the fitted encoder.
    source_url:
        Optional override of the download URL, as in ``load_data``.

    Returns
    -------
    Report
        The sizes of the encoded sets and the number of features.
    """
    if raw_dir is None:
        raw_dir = os.environ.get("MLOPS_RAW_DIR", DEFAULT_SAVE_DIR)
    train = load_data("train", save_dir=raw_dir, source_url=source_url)
    test = load_data("test", save_dir=raw_dir, source_url=source_url)
    encoder = TitanicEncoder().fit(train)

    processed_dir, models_dir = Path(processed_dir), Path(models_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    encoded_train = encoder.transform(train)
    encoded_train[LABEL] = train[LABEL].to_numpy()
    encoded_train.to_csv(processed_dir / "train.csv", index=False)

    encoded_test = encoder.transform(test)
    encoded_test[ID] = test[ID].to_numpy()
    encoded_test.to_csv(processed_dir / "test.csv", index=False)

    with (models_dir / "encoder.pkl").open("wb") as file:
        pickle.dump(encoder, file)

    report = {
        "train_rows": len(encoded_train),
        "test_rows": len(encoded_test),
        "features": len(encoder.get_feature_names_out()),
    }
    return report


def run_train(
    processed_dir: str | Path = PROCESSED_DIR,
    models_dir: str | Path = MODELS_DIR,
) -> Report:
    """Fit the model on the processed train set and save it with its metric.

    The metric is the accuracy on the train set itself: the competition defines
    no labelled test set.

    Parameters
    ----------
    processed_dir:
        Folder with the encoded train set.
    models_dir:
        Folder for the model and its metrics.

    Returns
    -------
    Report
        The number of rows and the accuracy on the train set.
    """
    frame = pd.read_csv(Path(processed_dir) / "train.csv")
    features = frame.drop(columns=[LABEL])
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    with mlflow.start_run(run_name="train"):
        mlflow.log_params(MODEL_PARAMS)
        model = train_model(features, frame[LABEL])
        predictions = predict(model, features)
        accuracy = float((predictions == frame[LABEL].to_numpy()).mean())
        report = {
            "rows": len(frame),
            "train_accuracy": round(accuracy, 4),
            "train_precision": round(float(precision_score(frame[LABEL], predictions, zero_division=0)), 4),
            "train_recall": round(float(recall_score(frame[LABEL], predictions, zero_division=0)), 4),
        }

        with (models_dir / "model.pkl").open("wb") as file:
            pickle.dump(model, file)
        metrics = {**MODEL_PARAMS, **{key: value for key, value in report.items() if key != "rows"}}
        (models_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

        mlflow.log_metrics(report)
        mlflow.log_artifact(str(models_dir / "model.pkl"))
        mlflow.log_artifact(str(models_dir / "encoder.pkl"))
        mlflow.log_artifact(str(models_dir / "metrics.json"))
    return report


def run_predict(
    processed_dir: str | Path = PROCESSED_DIR,
    models_dir: str | Path = MODELS_DIR,
) -> Report:
    """Write the submission for the processed test set with the saved model.

    Parameters
    ----------
    processed_dir:
        Folder with the encoded test set.
    models_dir:
        Folder with the saved model; the submission is written next to it.

    Returns
    -------
    Report
        The number of rows and how many passengers are predicted to survive.
    """
    frame = pd.read_csv(Path(processed_dir) / "test.csv")
    with (Path(models_dir) / "model.pkl").open("rb") as file:
        model = pickle.load(file)
    predictions = predict(model, frame.drop(columns=[ID]))
    submission_path = Path(models_dir) / "submission.csv"
    save_submission(frame[ID], predictions, submission_path)
    report = {"rows": len(frame), "survived": int(predictions.sum())}
    return report


STAGES: dict[str, Callable[[], Report]] = {
    "prepare": run_prepare,
    "train": run_train,
    "predict": run_predict,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the name of the stage from the command line."""
    parser = argparse.ArgumentParser(
        description="Run one stage of the Titanic pipeline."
    )
    parser.add_argument("stage", choices=sorted(STAGES), help="stage to run")
    parser.add_argument(
        "--raw-dir",
        help="folder for downloaded data in the prepare stage (DVC uses data/raw)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run the stage named on the command line and print what it did."""
    args = parse_args(argv)
    if args.stage == "prepare" and args.raw_dir is not None:
        report = run_prepare(raw_dir=args.raw_dir)
    else:
        report = STAGES[args.stage]()
    print(json.dumps({"stage": args.stage, **report}))


if __name__ == "__main__":
    main()
