"""Offline replay of reviewed, public Groq answers. No external calls."""

import json
import re

import pytest

from app.evaluate import BASE, faithfulness
from app.validation import Claim, check

directory = BASE / "benchmarks"
paper = (BASE / "acceptance/Handbook.md").read_bytes()
lines = paper.decode().splitlines()
rows = json.loads((directory / "answers.json").read_text())["results"]
cases = [
    json.loads(line)
    for line in (BASE / "acceptance/questions.jsonl").read_text().splitlines()
]


@pytest.mark.parametrize("case,row", list(zip(cases, rows, strict=True)))
def test_saved_content(case, row):
    assert row["question"] == case["question"] and row["id"] == case["id"]
    text = row["answer"]
    if not case["lines"]:
        assert (
            row["status"] == "insufficient"
            and not row["source_lines"]
            and not row["warning"]
        )
        assert "enough evidence" in text
        return
    assert row["status"] == "answered"
    assert all(re.search(pattern, text, re.I) for pattern in case["expected"])
    assert set(case["lines"]) <= set(sum(row["source_lines"].values(), []))
    sources = {
        key: dict(body="\n".join(lines[i - 1] for i in ns))
        for key, ns in row["source_lines"].items()
    }
    if case["id"] == 9:
        assert row["source_lines"] == rows[7]["source_lines"] and row["calls"] == 0
        return
    if case["id"] == 3:
        assert 180 <= len(re.sub(r"\[S\d+\]", "", text).split()) <= 220
    for paragraph in text.split("\n\n"):
        claim, key = paragraph.rsplit(" [", 1)
        check(Claim(text=claim, source=key.rstrip("]")), sources)


def test_faithfulness():
    review = json.loads((directory / "review.json").read_text())
    assert faithfulness(rows, review, paper) == pytest.approx(14 / 15)
    for row, grade in zip(rows[:8], review["judgments"][:8], strict=True):
        assert len(grade["supported"]) == len(row["answer"].split("\n\n"))
    with pytest.raises(ValueError):
        faithfulness([dict(rows[0], answer="Changed"), *rows[1:]], review, paper)
