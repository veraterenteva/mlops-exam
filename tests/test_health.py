from pathlib import Path

import pytest

from src.health import ready


@pytest.mark.parametrize(
    ("submission", "healthy"),
    [
        (None, False),
        ("PassengerId,Survived\n1,1\n2,0\n", True),
        ("PassengerId,Survived\n1,1\n", False),
        ("PassengerId,Survived\n2,1\n1,0\n", False),
        ("PassengerId,Survived\n1,2\n2,0\n", False),
        ("PassengerId,Score\n1,1\n2,0\n", False),
    ],
)
def test_submission_health(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, submission: str | None, healthy: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    Path("data/processed").mkdir(parents=True)
    Path("data/processed/test.csv").write_text("PassengerId\n1\n2\n")
    Path("models").mkdir()
    if submission is not None:
        Path("models/submission.csv").write_text(submission)
    assert ready() is healthy
