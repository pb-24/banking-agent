import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.llm import MockLLM  # noqa: E402
from db.seed import seed  # noqa: E402


@pytest.fixture
def db_path(tmp_path):
    path = str(tmp_path / "test.db")
    seed(path, reset=True)
    return path


@pytest.fixture
def mock_llm():
    return MockLLM()
