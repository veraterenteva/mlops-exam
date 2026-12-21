'''Тесты предсказания моделью champion (``src.predict_registry``).'''

import json
from pathlib import Path

import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src import predict_registry
from src.preprocessing import TitanicEncoder


@pytest.fixture
def raw_test() -> pd.DataFrame:
    '''Четыре пассажира в сыром виде, как в test.csv.'''
    return pd.DataFrame(
        {
            "PassengerId": [892, 893, 894, 895],
            "Pclass": [1, 2, 3, 3],
            "Sex": ["female", "female", "male", "male"],
            "SibSp": [0, 1, 0, 1],
            "Parch": [0, 0, 1, 0],
        }
    )


@pytest.fixture(autouse=True)
def fake_registry(raw_test: pd.DataFrame, monkeypatch: pytest.MonkeyPatch) -> None:
    '''Подменить реестр и загрузку данных, чтобы тест не ходил в MLflow и сеть.'''
    encoder = TitanicEncoder().fit(raw_test)
    model = RandomForestClassifier(n_estimators=5, random_state=1)
    model.fit(encoder.transform(raw_test), [1, 1, 0, 0])
    monkeypatch.setattr(predict_registry, "load_champion", lambda: (model, encoder))
    monkeypatch.setattr(predict_registry, "load_data", lambda name, save_dir: raw_test)


def test_run_predict_registry_writes_submission(
    tmp_path: Path, raw_test: pd.DataFrame
) -> None:
    output = tmp_path / "submission.csv"

    report = predict_registry.run_predict_registry(raw_dir=tmp_path, output_path=output)

    submission = pd.read_csv(output)
    assert list(submission.columns) == ["PassengerId", "Survived"]
    assert submission["PassengerId"].tolist() == raw_test["PassengerId"].tolist()
    assert report["rows"] == 4
    assert report["survived"] == int(submission["Survived"].sum())


def test_main_prints_json_report(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        predict_registry,
        "run_predict_registry",
        lambda: {"rows": 4, "survived": 2},
    )

    predict_registry.main()

    assert json.loads(capsys.readouterr().out) == {"rows": 4, "survived": 2}
