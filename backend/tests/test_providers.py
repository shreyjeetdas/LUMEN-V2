"""Provider failures only. See scripts/local_generation.py for live Ollama."""

import asyncio

import httpx
import pytest

from app import generate

row = dict(body="The pressure is 47 kPa", name="manual", section="", page=1)


@pytest.mark.parametrize(
    "provider,code,expected",
    [
        ("groq", 401, "Authentication failed"),
        ("groq", 429, "Rate limited"),
        ("ollama", 404, "Model unavailable"),
        ("ollama", 0, "Provider timed out"),
        ("ollama", -1, "Provider unavailable"),
    ],
)
def test_errors(monkeypatch, provider, code, expected):
    from pydantic import SecretStr

    monkeypatch.setattr(generate.cfg, "groq_api_key", SecretStr("dummy-test"))
    monkeypatch.setattr(generate.cfg, "cloud_processing_enabled", True)

    def fail(request):
        if code == 0:
            raise httpx.ReadTimeout("timeout")
        if code == -1:
            raise httpx.ConnectError("offline")
        return httpx.Response(code)

    client = httpx.AsyncClient(transport=httpx.MockTransport(fail))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client)
    result = asyncio.run(generate.answer("pressure?", [row], provider, "test", {}))
    assert result[2:4] == ("unavailable", expected)
    assert result[0] != generate.INSUFFICIENT and row["body"] not in result[0]


def test_invalid_retry(monkeypatch):
    async def invalid(*args):
        return '{"status":"answered","claims":[]}'

    monkeypatch.setattr(generate, "complete", invalid)
    times = {}
    result = asyncio.run(generate.answer("pressure?", [row], "groq", "test", times))
    assert "generation1" in times and result[2:4] == (
        "unavailable",
        "Invalid structured response",
    )
    assert result[0] != generate.INSUFFICIENT


def test_retrieval_error_is_not_an_abstention(monkeypatch):
    from fastapi.testclient import TestClient

    from app import main

    def broken(*args, **kwargs):
        raise RuntimeError("private index details")

    monkeypatch.setattr(main, "search", broken)
    with TestClient(main.app) as client:
        response = client.post(
            "/api/v1/chat",
            json={
                "question": "Test failure",
                "answer_mode": "strict",
                "provider": "ollama",
            },
        )
        data = response.json()
        assert (
            data["status"] == "unavailable" and data["answer"] != generate.INSUFFICIENT
        )
        assert data["details"]["generation"]["failure_stage"] == "retrieval"
        assert "private index details" not in response.text


def test_strict_uses_the_current_subject(monkeypatch):
    from app import main

    monkeypatch.setattr(main, "scope", lambda _: "same")
    monkeypatch.setattr(
        main, "query", lambda *a, **kw: [{"question": "Earlier irrelevant question?"}]
    )
    monkeypatch.setattr(main, "search", lambda q, *a, **kw: {"query": q})
    for text in (
        "What is the role of ABC in this design?",
        "What are the limitations of this approach?",
        "Explain it again",
    ):
        q = main.Chat(
            question=text, conversation="chat", answer_mode="strict", provider="groq"
        )
        _, question, data = main.retrieve_chat(q, {})
        assert data["query"] == question
        assert (question == text) == ("again" not in text)


def test_strict_secondary_pass():
    from app.retrieve import supplement

    def make(n, text):
        return dict(
            id=n, doc="study", position=n, body=text, terms=text.lower(), section=""
        )

    base = make(0, "The component is mentioned in the introduction.")
    target = make(1, "Detector: Nova-XL")
    definition = make(2, "Adaptive Beam Control, henceforth ABC, adjusts the angle.")
    risk = make(3, "Potential downsides include increased latency.")
    rows = {r["id"]: r for r in [base, target, definition, risk]}
    for question, expected in [
        ("Which model is used as the detector?", target),
        ("What is the role of ABC in this system?", definition),
        ("What are the limitations of this approach?", risk),
    ]:
        info = {}
        assert supplement(question, rows, [base], info)[0] == expected
        assert info["secondary_hits"] == 1
    assert supplement("What was the energy cost?", rows, [base], {}) == [base]
    more = make(4, "The sensor cannot always recover from outages.")
    later = make(5, "The sensor fails to detect frost.")
    rows.update({4: more, 5: later})
    # The original last-ranked caveat must survive a fixed top-k cutoff.
    chosen = supplement(
        "What are the limitations?", rows, [base, target, definition, risk], {}
    )[:4]
    assert chosen[:3] == [risk, more, later]


def test_strict_concise_paraphrase_and_unknown_source(monkeypatch):
    import json

    passage = dict(
        row, body="Detector: Nova-XL. We use the pretrained Nova-XL encoder."
    )
    for key in ["S1", "S2"]:

        async def reply(*args):
            return json.dumps(
                dict(status="answered", claims=[dict(text="Nova-XL.", source=key)])
            )

        monkeypatch.setattr(generate, "complete", reply)
        r = asyncio.run(
            generate.answer("Which detector?", [passage], "groq", "test", {})
        )
        if key == "S1":
            assert r[0] == "Nova-XL. [S1]" and r[2] == "answered"
        else:
            assert r[2:4] == ("unavailable", "Citation validation failed")


def test_secondary_table_uses_document_abbreviations_only():
    from app.retrieve import supplement

    common = dict(doc="a", section="", terms="")
    definition = dict(
        common,
        id="a",
        position=0,
        body="Our Blue Hills (BH) evaluation uses two systems.",
    )
    table = dict(
        common,
        id="b",
        position=1,
        body="Table 4. Test scores. System BH RK FK. Alpha 18.4 14.2 13.1",
    )
    rows = {"a": definition, "b": table}
    assert supplement(
        "What scores were obtained on Blue Hills?", rows, [definition], {}
    ) == [table, definition]
    assert supplement(
        "What scores were obtained on Green Hills?", rows, [definition], {}
    ) == [definition]
