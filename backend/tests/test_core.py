import numpy as np
import pytest

from app.config import Tuning
from app.evaluate import Evidence, generation_scores, score
from app.generate import Answer, context, validate
from app.ingest import chunks
from app.models import encode, encoder, rerank
from app.ranking import fuse, lexical, terms


def test_settings():
    with pytest.raises(ValueError):
        Tuning(chunk_size=20, chunk_overlap=20)


def test_exact():
    assert terms("HTTP 429 CS-401 OR-492 TCP/IP v2.9") == [
        "http",
        "429",
        "cs-401",
        "or-492",
        "tcp/ip",
        "v2.9",
    ]
    assert lexical(
        "CS-401", {"x": {"terms": "cs-402"}, "y": {"terms": "cs-401"}}, 5
    ) == [("y", pytest.approx(np.log(3)))]


def test_rrf():
    result = fuse({"a": [("x", 3)], "b": [("y", 3), ("x", 1)]}, 60)
    assert result[0][1]["rrf"] == 1 / 61 + 1 / 62
    assert fuse({"a": [("z", 1)], "b": [("a", 1)]}, 60)[0][0] == "a"


def test_model_limits():
    m = encoder()
    text = "# Section\n" + ("TCP/IP typically uses port 443. " * 100)
    rows = list(chunks([text], "md", m.tokenizer, 200, 30))
    assert len(rows) > 2 and m.max_seq_length == 256
    assert all(
        r["tokens"] <= 200 and text[r["start"] : r["end"]] == r["body"] for r in rows
    )
    assert rows[-1]["start"] < rows[-2]["end"]
    with pytest.raises(ValueError):
        encode([text])
    assert np.linalg.norm(encode(["hello"])) == pytest.approx(1)


def test_rerank():
    hits = rerank(
        "Where do birds live?",
        [
            dict(id="x", body="Cars use petrol."),
            dict(id="y", body="Birds live in nests."),
        ],
    )
    assert hits[0]["id"] == "y"


def test_context():
    row = dict(body="The pressure is 47 kPa", name="manual", section="", page=1)
    _, sources, n = context("pressure?", [row, dict(row, body="x" * 5000)], 4096)
    assert n == 1 and list(sources) == ["S1"]
    claim = dict(text="47 kPa", source="S1", quote="47 kPa")

    def check(**fields):
        return validate(
            Answer(status="answered", claims=[{**claim, **fields}]), sources
        )

    assert check()[1]["S1"]["page"] == 1
    for bad in [dict(text="147 kPa"), dict(source="S9"), dict(quote="47 psi")]:
        with pytest.raises(ValueError):
            check(**bad)


def test_metrics():
    rows = [dict(filename="a", line=1, body=s) for s in ["bad", "known", "known"]]
    evidence = Evidence(file="a", text="known")
    result = score([evidence, evidence], rows)
    assert result["Recall@5"] == 1 and result["Precision@5"] == 0.2
    assert result["MRR@5"] == 0.5 and result["NDCG@5"] == pytest.approx(1 / np.log2(3))
    assert score([], rows) == {}
    m = generation_scores(
        [
            dict(
                status="insufficient",
                evidence=[],
                claims=0,
                references=0,
                covered=0,
                valid=0,
            )
        ]
    )
    assert m["abstention recall"] == 1 and m["citation coverage"] is None


def test_generation_accounting():
    from app.generate import audit_claims

    answer = Answer(
        status="answered",
        claims=[
            dict(text="47 kPa", quote="47 kPa", source="S1"),
            dict(text="31 kPa", quote="31 kPa", source="S2"),
        ],
    )
    counts = audit_claims(answer, {"S1": dict(body="Limit 47 kPa")})
    assert counts == dict(claims=2, references=2, valid=1, covered=1)
    metrics = generation_scores([dict(status="answered", evidence=[1], **counts)])
    assert metrics["citation validity"] == metrics["citation coverage"] == 0.5


def test_full_mrr_and_curated_references():
    from app.evaluate import BASE, Case, verify_sources

    rows = [dict(filename="a", body="irrelevant")] * 5 + [
        dict(filename="a", body="gold")
    ]
    scores = score([Evidence(file="a", text="gold")], rows)
    assert scores["MRR"] == 1 / 6 and scores["MRR@5"] == 0
    cases = [
        Case.model_validate_json(line)
        for line in (BASE / "datasets/starter.jsonl").read_text().splitlines()
    ]
    verify_sources(cases, BASE / "sources")
    cases[0].evidence[0].line = 999
    with pytest.raises(ValueError):
        verify_sources(cases, BASE / "sources")
