'''Предсказание на тестовых данных моделью champion из реестра MLflow.

Запуск: ``python -m src.predict_registry``
'''

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import cast

from sklearn.ensemble import RandomForestClassifier

from src.data_loading import DEFAULT_SAVE_DIR, load_data
from src.pipeline import ID, MODELS_DIR
from src.registry import load_champion
from src.train import save_submission

SUBMISSION_PATH = MODELS_DIR / "submission_registry.csv"


def run_predict_registry(
    raw_dir: str | Path | None = None,
    output_path: str | Path = SUBMISSION_PATH,
) -> dict[str, int]:
    '''Предсказать выживание пассажиров моделью champion и сохранить submission.

    Сырые тестовые данные кодируются энкодером из той же версии реестра,
    что и модель. Файл пишется в отдельный путь, чтобы не затереть
    submission.csv обычного этапа predict.
    '''
    if raw_dir is None:
        raw_dir = os.environ.get("MLOPS_RAW_DIR", DEFAULT_SAVE_DIR)

    estimator, encoder = load_champion()
    model = cast(RandomForestClassifier, estimator)
    test = load_data("test", save_dir=raw_dir)
    predictions = model.predict(encoder.transform(test))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_submission(test[ID], predictions, output_path)
    return {"rows": len(test), "survived": int(predictions.sum())}


def main() -> None:
    '''Выполнить предсказание и вывести краткий отчёт в формате JSON.'''
    print(json.dumps(run_predict_registry()))


if __name__ == "__main__":
    main()
