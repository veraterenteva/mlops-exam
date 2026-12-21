"""Remote loader for the Kaggle Titanic ``train.csv`` / ``test.csv`` datasets.

Data is downloaded into an OS cache directory outside the repository and is
never committed. The download logic is isolated in the ``_fetch`` helper so
tests can monkeypatch it for offline execution.
"""

from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path

import pandas as pd

# Downloaded data is kept outside the repository so it is never committed.
DEFAULT_SAVE_DIR = Path.home() / ".cache" / "mlops-exam" / "raw"

# Public remote sources for the Titanic competition data. No secrets are
# hardcoded here; users can override the URL via ``load_data(source_url=...)``.
TITANIC_URLS: dict[str, str] = {
    "train": "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv",
    "test": "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv",
}

_ALLOWED_DATASETS = {"train", "test"}


def _fetch(source_url: str, destination: Path) -> None:
    """Download a single file from ``source_url`` to ``destination``.

    Raises
    ------
    RuntimeError
        If the download fails for any reason.
    """
    try:
        with urllib.request.urlopen(source_url) as response, destination.open("wb") as out_file:
            shutil.copyfileobj(response, out_file)
    except Exception as exc:
        raise RuntimeError(f"Не удалось скачать данные из {source_url}: {exc}") from exc


def load_data(
    dataset_name: str,
    save_dir: str | Path = DEFAULT_SAVE_DIR,
    source_url: str | None = None,
) -> pd.DataFrame:
    """Load the Titanic dataset by name, downloading it if necessary.

    Parameters
    ----------
    dataset_name:
        Either ``"train"`` or ``"test"``. Any other value raises ``ValueError``.
    save_dir:
        Directory where the CSV is stored; created if missing.
    source_url:
        Optional override of the download URL. When omitted, the default URL
        from ``TITANIC_URLS`` is used.

    Returns
    -------
    pd.DataFrame
        The loaded dataset.

    Raises
    ------
    ValueError
        If ``dataset_name`` is not one of the supported names.
    RuntimeError
        If the remote source is unavailable and the file is not cached locally.
    """
    if dataset_name not in _ALLOWED_DATASETS:
        allowed = ", ".join(sorted(_ALLOWED_DATASETS))
        raise ValueError(f"Неизвестный набор данных '{dataset_name}'. Ожидается один из: {allowed}.")

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    destination = save_dir / f"{dataset_name}.csv"

    if not destination.exists():
        url = source_url if source_url is not None else TITANIC_URLS[dataset_name]
        _fetch(url, destination)

    return pd.read_csv(destination)
