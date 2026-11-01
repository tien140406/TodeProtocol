import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _split(env: str, default: str) -> Path:
    p = Path(os.environ.get(env, ROOT / default))
    if not (p / "questions.jsonl").exists():
        pytest.skip(f"{env} split not available at {p}")
    return p


@pytest.fixture
def train_split() -> Path:
    return _split("DATAMATE_TRAIN", "data/train")


@pytest.fixture
def public_split() -> Path:
    return _split("DATAMATE_PUBLIC", "data/public_test")
