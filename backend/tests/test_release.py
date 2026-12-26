import asyncio
import json
from collections import Counter

import pytest

from app import evaluate, generate, summary
from app.config import cfg
from app.intent import classify


def test_evidence_is_page_specific():
    labels = [
        evaluate.Evidence(file="a.pdf", page=p, text="Known result") for p in (1, 2)
    ]
    row = dict(filename="a.pdf", page=1, body="Known\nresult")
    scores = evaluate.score(labels, [row, row])
    assert scores["Recall@5"] == 0.5 and scores["NDCG@5"] is None
    with pytest.raises(ValueError, match="Invalid indexed"):
        evaluate.verify_papers(
            [
                evaluate.Case(
                    id="a",
                    category="fact",
                    split="dev",
                    question="Which?",
                    expected="known",
                    evidence=labels,
                )
            ],
            [row],
        )


def test_paper_splits_and_labels():
    directory = evaluate.BASE / "real-papers"
    cases = [
        evaluate.Case.model_validate_json(line)
        for line in (directory / "questions.jsonl").read_text().splitlines()
    ]
    papers = json.loads((directory / "manifest.json").read_text())
    assert len(set(c.id for c in cases)) == len(cases) == 50
    assert Counter(c.split for c in cases) == {"dev": 30, "heldout": 20}
    assert sum(not c.evidence for c in cases) == 5
    for name in papers:
        group = [c for c in cases if c.id.split("-")[0] + ".pdf" == name]
        assert len(group) == 10 and len({c.split for c in group}) == 1
        assert all(
            e.file == name and e.text and 1 <= e.page <= papers[name]["pages"]
            for c in group
            for e in c.evidence
        )


def test_paper_hash_guard(tmp_path):
    (tmp_path / "rag.pdf").write_bytes(b"wrong version")
    with pytest.raises(ValueError, match="mismatched"):
        list(evaluate.paper_files(tmp_path))


def test_explanations_and_summary_lengths():
    assert "summary" not in classify("Explain this paper in detail step by step")
    assert "summary" in classify("Give a comprehensive summary of this paper")
    assert summary.short_summary("Summarize this paper")
    assert summary.short_summary("Give a 300-word summary")
    assert not summary.short_summary("Summarise in 600 words")
    assert not summary.short_summary("Provide a detailed summary")


@pytest.mark.parametrize(
    "question", ["Summarise this paper.", "Give a 200-word summary."]
)
def test_sampled_summary_reuses_original_citations(monkeypatch, question):
    monkeypatch.setattr(cfg, "groq_summary_budget", (1600, 500))
    headings = [
        "Abstract",
        "Introduction",
        "Methods",
        "Experiments",
        "Results",
        "Limitations",
        "Conclusion",
        "References",
    ]
    rows = [
        dict(
            doc="d",
            version=1,
            name="paper",
            id=str(i),
            page=i + 1,
            section=title,
            body=f"{title} reports the controller pressure was 47 kPa. "
            + "Study context. " * 18,
        )
        for i, title in enumerate(headings)
    ]
    rows[1:1] = [dict(rows[1], id="copy" + str(i)) for i in range(35)]
    calls = []

    async def reply(*args):
        prompt = args[3][1]["content"]
        calls.append(prompt)
        assert (
            "References" not in prompt
            and "Conclusion" in prompt
            and "Methods" in prompt
        )
        assert "Results" in prompt and "Limitations" in prompt
        assert prompt.count("Introduction reports") <= 1
        assert args[-1]["estimated_input"] <= 1600
        return json.dumps(
            dict(
                status="answered",
                claims=[dict(source="S1", text="The controller pressure was 47 kPa.")],
            )
        )

    monkeypatch.setattr(generate, "complete", reply)
    for cached in (False, True):
        d = {}
        result = asyncio.run(
            summary.summarize(
                question, rows, "groq", "sample-test", {}, d, lambda stage: None
            )
        )
        assert d["cache_hit"] is cached and d["planned_requests"] == int(not cached)
        assert d["planned_tokens"] <= 2100
        assert len(calls) == 1 and result[2] == "partial" and "Sampled" in result[3]
        assert result[1]["S1"]["id"] == "0" and "[S1]" in result[0]
        assert result[4] == len(rows) - d["selected_chunks"]


def test_excerpt_requires_support():
    body = "The documented operating pressure of OR-492 is 47 kPa."
    sources = {"S2": dict(body=body)}
    assert generate.excerpt("What is the pressure of OR-492?", sources) == dict(
        source="S2", text=body
    )
    assert generate.excerpt("What was the exact electricity cost?", sources) is None


def test_reviewed_local_answers():
    """Replay provenance and grade accounting without network or a model server."""
    import hashlib
    import re

    folder = evaluate.BASE / "real-papers"
    review = json.loads((folder / "review.json").read_text())
    manifest = (folder / "manifest.json").read_bytes()
    papers = json.loads(manifest)
    rows = []
    for split in ("dev", "heldout"):
        raw = (folder / f"local-{split}.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == review["runs"][split]
        run = json.loads(raw)
        retrieval = json.loads((folder / f"retrieval-{split}.json").read_text())
        assert (run["dataset"], run["corpus"]) == (
            retrieval["dataset"],
            retrieval["corpus"],
        )
        assert run["summary"]["rerank"]["completion_attempts"] == sum(
            r["completion_attempts"] for r in run["results"]
        )
        rows.extend(run["results"])
    assert len(rows) == 50
    for r, grade in zip(rows, review["judgments"], strict=True):
        labels = re.findall(r"\[(S\d+)\]", r["answer"])
        assert len(labels) == len(grade["supported"]) and set(labels) == set(
            r["citations"]
        )
        assert (grade["complete"] is None) == (not r["evidence"])
        assert type(grade["correct"]) is bool and grade["notes"]
        for name, page, position in r["citations"].values():
            assert 1 <= page <= papers[name]["pages"]
            assert any(
                (p["file"], p["page"], p["position"]) == (name, page, position)
                for p in r["passages"]
            )
    assert (
        evaluate.faithfulness(rows, review, manifest)
        == review["metrics"]["faithfulness"]
    )
    assert (
        sum(g["correct"] for g in review["judgments"]) / len(rows)
        == review["metrics"]["correctness"]
    )
    complete = [g["complete"] for g in review["judgments"] if g["complete"] is not None]
    assert (
        len(complete) == 45
        and sum(complete) / len(complete) == review["metrics"]["completeness"]
    )
