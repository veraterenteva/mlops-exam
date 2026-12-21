"""Tests for the pipeline entry point (``src.pipeline``)."""

import json
import pickle
from pathlib import Path

import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src import pipeline


def write_source(path: Path, frame: pd.DataFrame) -> str:
    """Write a CSV that stands in for the remote dataset; return its file URL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path.as_uri()


@pytest.fixture
def source_url(tmp_path: Path) -> str:
    """A tiny labelled dataset, used for both the train and the test download."""
    frame = pd.DataFrame(
        {
            "PassengerId": [1, 2, 3, 4, 5, 6],
            "Survived": [0, 1, 1, 0, 1, 0],
            "Pclass": [3, 1, 2, 3, 1, 3],
            "Sex": ["male", "female", "female", "male", "female", "male"],
            "SibSp": [1, 1, 0, 0, 0, 1],
            "Parch": [0, 0, 0, 1, 0, 0],
        }
    )
    return write_source(tmp_path / "source" / "titanic.csv", frame)


@pytest.fixture
def dirs(tmp_path: Path) -> dict[str, Path]:
    """The folders of one pipeline run, away from the repository."""
    return {name: tmp_path / name for name in ("raw", "processed", "models")}


def test_prepare_encodes_both_sets_and_saves_the_encoder(
    tmp_path: Path, dirs: dict[str, Path], source_url: str
) -> None:
    result = pipeline.run_prepare(
        dirs["raw"], dirs["processed"], dirs["models"], source_url=source_url
    )

    assert result == {"train_rows": 6, "test_rows": 6, "features": 7}
    assert (dirs["raw"] / "train.csv").exists()
    assert (dirs["raw"] / "test.csv").exists()
    train = pd.read_csv(dirs["processed"] / "train.csv")
    test = pd.read_csv(dirs["processed"] / "test.csv")
    assert list(train) == list(test.drop(columns=["PassengerId"])) + ["Survived"]
    assert train["Survived"].tolist() == [0, 1, 1, 0, 1, 0]
    assert test["PassengerId"].tolist() == [1, 2, 3, 4, 5, 6]
    with (dirs["models"] / "encoder.pkl").open("rb") as file:
        assert pickle.load(file).get_feature_names_out().tolist() == list(
            test.drop(columns=["PassengerId"])
        )


def test_train_saves_the_model_and_its_metric(
    dirs: dict[str, Path], source_url: str
) -> None:
    pipeline.run_prepare(
        dirs["raw"], dirs["processed"], dirs["models"], source_url=source_url
    )

    result = pipeline.run_train(dirs["processed"], dirs["models"])

    assert result["rows"] == 6
    assert 0.0 <= result["train_accuracy"] <= 1.0
    with (dirs["models"] / "model.pkl").open("rb") as file:
        assert isinstance(pickle.load(file), RandomForestClassifier)
    metrics = json.loads((dirs["models"] / "metrics.json").read_text())
    assert metrics["train_accuracy"] == result["train_accuracy"]
    assert metrics["n_estimators"] == pipeline.MODEL_PARAMS["n_estimators"]


def test_predict_writes_the_submission(dirs: dict[str, Path], source_url: str) -> None:
    pipeline.run_prepare(
        dirs["raw"], dirs["processed"], dirs["models"], source_url=source_url
    )
    pipeline.run_train(dirs["processed"], dirs["models"])

    result = pipeline.run_predict(dirs["processed"], dirs["models"])

    submission = pd.read_csv(dirs["models"] / "submission.csv")
    assert list(submission) == ["PassengerId", "Survived"]
    assert len(submission) == result["rows"] == 6
    assert submission["Survived"].isin([0, 1]).all()
    assert int(submission["Survived"].sum()) == result["survived"]


def test_stages_run_from_the_command_line_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The real paths, relative to the working folder; the data is already there."""
    raw = tmp_path / "data" / "raw"
    frame = pd.read_csv(
        write_source(
            tmp_path / "titanic.csv",
            pd.DataFrame(
                {
                    "PassengerId": [1, 2, 3, 4],
                    "Survived": [0, 1, 1, 0],
                    "Pclass": [3, 1, 3, 2],
                    "Sex": ["male", "female", "female", "male"],
                    "SibSp": [1, 1, 0, 0],
                    "Parch": [0, 0, 0, 0],
                }
            ),
        )
    )
    raw.mkdir(parents=True)
    frame.to_csv(raw / "train.csv", index=False)
    frame.to_csv(raw / "test.csv", index=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLOPS_RAW_DIR", "data/raw")

    for stage in ("prepare", "train", "predict"):
        pipeline.main([stage])

    reports = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [report["stage"] for report in reports] == ["prepare", "train", "predict"]
    assert (tmp_path / "models" / "submission.csv").exists()


def test_unknown_stage_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        pipeline.main(["evaluate"])
    assert "invalid choice" in capsys.readouterr().err
