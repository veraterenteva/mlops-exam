"""Tests for the remote Titanic data loader (``src.data_loading``)."""

from pathlib import Path

import pandas as pd
import pytest

from src.data_loading import DEFAULT_SAVE_DIR, load_data

TRAIN_COLUMNS = [
    "PassengerId",
    "Survived",
    "Pclass",
    "Name",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Ticket",
    "Fare",
    "Cabin",
    "Embarked",
]


@pytest.fixture
def train_csv(tmp_path: Path) -> Path:
    """A tiny local CSV fixture that mimics the Titanic ``train.csv``."""
    df = pd.DataFrame(
        {
            "PassengerId": [1, 2],
            "Survived": [0, 1],
            "Pclass": [3, 1],
            "Name": ["Braund, Mr. Owen Harris", "Cumings, Mrs. John Bradley"],
            "Sex": ["male", "female"],
            "Age": [22.0, 38.0],
            "SibSp": [1, 1],
            "Parch": [0, 0],
            "Ticket": ["A/5 21171", "PC 17599"],
            "Fare": [7.25, 71.2833],
            "Cabin": [None, "C85"],
            "Embarked": ["S", "C"],
        }
    )
    path = tmp_path / "source_train.csv"
    df.to_csv(path, index=False)
    return path


def test_load_data_returns_dataframe_with_expected_columns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, train_csv: Path
) -> None:
    def fake_fetch(_url: str, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(train_csv.read_bytes())

    monkeypatch.setattr("src.data_loading._fetch", fake_fetch)

    df = load_data("train", save_dir=tmp_path)

    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == TRAIN_COLUMNS


def test_load_data_saves_csv_into_save_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, train_csv: Path
) -> None:
    destinations: list[Path] = []

    def fake_fetch(_url: str, destination: Path) -> None:
        destinations.append(Path(destination))
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(train_csv.read_bytes())

    monkeypatch.setattr("src.data_loading._fetch", fake_fetch)

    load_data("train", save_dir=tmp_path)

    assert destinations == [tmp_path / "train.csv"]
    assert (tmp_path / "train.csv").exists()


def test_load_data_skips_download_when_file_exists(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, train_csv: Path
) -> None:
    (tmp_path / "train.csv").write_bytes(train_csv.read_bytes())

    def fail_if_called(_url: str, _destination: Path) -> None:
        raise AssertionError("_fetch must not be called when the file already exists")

    monkeypatch.setattr("src.data_loading._fetch", fail_if_called)

    df = load_data("train", save_dir=tmp_path)

    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == TRAIN_COLUMNS


def test_load_data_unknown_dataset_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        load_data("unknown", save_dir=tmp_path)


def test_load_data_missing_source_raises_clear_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def failing_fetch(_url: str, _destination: Path) -> None:
        raise RuntimeError("download failed")

    monkeypatch.setattr("src.data_loading._fetch", failing_fetch)

    with pytest.raises(RuntimeError):
        load_data("train", save_dir=tmp_path, source_url="https://example.invalid/train.csv")


def test_load_data_default_save_dir_is_outside_repository() -> None:
    assert DEFAULT_SAVE_DIR == Path.home() / ".cache" / "mlops-exam" / "raw"

    # The default save directory must never live inside the repository.
    assert not str(DEFAULT_SAVE_DIR).startswith("data")
