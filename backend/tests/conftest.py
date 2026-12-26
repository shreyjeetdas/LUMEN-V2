import os
import tempfile
from pathlib import Path

import pytest

temp = tempfile.TemporaryDirectory()
root = Path(temp.name)
os.environ.update(
    DATABASE_URL="sqlite:///" + str(root / "test.db"),
    CHROMA_DIRECTORY=str(root / "chroma"),
    DOCUMENT_DIRECTORY=str(root / "docs"),
    GROQ_API_KEY="",
)


@pytest.fixture(autouse=True)
def isolate_quota(monkeypatch):
    from app import inference

    monkeypatch.setattr(inference, "quota", inference.GroqPacer())
