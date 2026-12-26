"""Synthetic local responses exercise parsing, failure policies and grounding."""

import asyncio
import json

import pytest

from app import generate as g
from app.intent import classify, plan, signals
from app.validation import locate

questions = [
    ("What do you mean by RAG?", "definition"),
    ("Explain RAG like I am a beginner.", "definition"),
    ("How does retrieval-augmented generation work?", "concept"),
    ("What is the difference between RAG and fine-tuning?", "comparison"),
    ("What is a vector embedding?", "definition"),
    ("Explain the research paper in simple language.", "summary"),
    ("What are the limitations of this research?", "tradeoffs"),
    ("Compare RAG-Sequence and RAG-Token.", "comparison"),
    ("Give me a real-world example of RAG.", "concept"),
    ("Explain that again with an analogy.", "follow-up"),
    ("Explain the equation.", "math"),
    ("How many examples?", "numerical"),
    ("What was the research method?", "methodology"),
    ("According to page 3", "document"),
]


@pytest.mark.parametrize("question,category", questions)
def test_intent(question, category):
    assert category in classify(question)


row = dict(
    name="paper",
    section="",
    doc="d",
    page=1,
    body="Retrieval-augmented generation\n(RAG) combines a retriever with a generator. The beneﬁts include updating knowledge.",
)
claim = dict(text="RAG combines retrieval and generation.", source=" [s1] ")


def payload(*items):
    return json.dumps(dict(status="answered", claims=list(items)))


def simulate(monkeypatch, outputs, mode="strict", docs=None):
    calls = []

    async def complete(*args):
        calls.append(args[3])
        out = outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out

    monkeypatch.setattr(g, "complete", complete)
    diag = {}
    result = asyncio.run(
        g.answer(
            questions[0][0],
            [row] if docs is None else docs,
            "groq",
            "test",
            {},
            mode=mode,
            diagnostics=diag,
        )
    )
    return result, calls, diag


def test_expansion_scope():
    q = questions[0][0]
    rows = {
        "a": row.copy(),
        "b": dict(row, body="Broader Impact\nRAG can be useful.", page=10),
    }
    p = plan(q, rows, True)
    assert p["original"] == q and "retrieval augmented generation" in p["variant"]
    signals(rows, p)
    assert rows["a"]["boost"] > rows["b"]["boost"]
    assert not plan(q, {}, True)["expansions"]
    assert not plan(q, rows, False)["variant"]
    assert not plan(q, dict(rows, c=dict(row, body="Red apple garden (RAG)")), True)[
        "expansions"
    ]


def test_pdf_wrap_and_paraphrase():
    assert locate("generation (RAG)", row["body"]) == "generation\n(RAG)"
    assert locate("benefits", row["body"]) == "beneﬁts"
    answer = g.Answer(status="answered", claims=[claim])
    assert g.validate(answer, {"S1": row})[0].endswith("[S1]")


@pytest.mark.parametrize(
    "bad",
    [
        "{",
        '{"status": "answered", "claims":[{"text":"x"}]}',
        payload(dict(claim, source="S99")),
        payload(dict(claim, quote="made up")),
        payload(dict(claim, text="RAG is a brand of cleaning cloth.")),
        payload(dict(claim, text='RAG says "fake phrase".')),
        g.Incomplete("output token limit reached"),
    ],
)
def test_targeted_retry(monkeypatch, bad):
    r, calls, diag = simulate(monkeypatch, [bad, payload(claim)])
    assert r[2] == "answered" and "[S1]" in r[0]
    assert diag["attempts"][0]["errors"][0] in calls[1][0]["content"]


def test_modes_no_dump(monkeypatch):
    for mode in ("strict", "conversational"):
        r, calls, _ = simulate(
            monkeypatch, ["{}", "{}", "A general explanation."], mode
        )
        assert row["body"] not in r[0]
        assert r[2:4] == ("unavailable", "Invalid structured response")
        assert len(calls) == 2
    r, calls, _ = simulate(monkeypatch, ["Direct answer"], "general")
    assert r[:3] == ("Direct answer", {}, "general") and "retriever" not in str(calls)
    r, calls, _ = simulate(monkeypatch, [], docs=[])
    assert not calls and r[0] == g.INSUFFICIENT
    r, calls, _ = simulate(monkeypatch, ["Explanation"], "conversational", [])
    assert r[2] == "supplementary" and not r[1]


def test_partial_conflict(monkeypatch):
    a = dict(text="The 2023 guide prescribes 9 minutes.", source="S1")
    b = dict(text="The 2025 guide prescribes 14 minutes.", source="S2")
    bad = payload(a, b, dict(claim, source="S9"))
    r, _, _ = simulate(
        monkeypatch,
        [bad, bad],
        docs=[dict(row, body=a["text"]), dict(row, body=b["text"])],
    )
    assert set(r[1]) == {"S1", "S2"} and r[2] == "partial" and "S9" not in r[0]


def test_unrelated(monkeypatch):
    r, _, _ = simulate(
        monkeypatch,
        [payload(claim), payload(claim)],
        docs=[dict(row, body="Orchards grow apples.")],
    )
    assert r[2:4] == ("unavailable", "Citation validation failed")


def test_truncated_direct(monkeypatch):
    r, _, _ = simulate(
        monkeypatch, [g.Incomplete("output token limit reached")] * 2, "general"
    )
    assert r[2] == "unavailable" and "token limit" in r[3]


def test_malformed_sibling(monkeypatch):
    invalid = payload(claim, dict(text="No source"))
    result, _, _ = simulate(monkeypatch, [invalid, invalid])
    assert result[2] == "partial" and result[0].endswith("[S1]")


def test_analogy_label(monkeypatch):
    example = payload(dict(claim, text=claim["text"] + " Think of it as a library."))
    result, _, _ = simulate(monkeypatch, [example], "conversational")
    assert "[S1]\n\n**General knowledge**" in result[0]
    result, _, _ = simulate(monkeypatch, [example], "strict")
    assert "library" not in result[0]


def test_diagnostics_private(monkeypatch, caplog):
    monkeypatch.setattr(g.cfg, "local_diagnostics", True)
    result, _, diag = simulate(
        monkeypatch, [payload(dict(claim, source="S999")), payload(claim)]
    )
    assert result[2] == "answered" and "unknown evidence ID" in caplog.text
    assert row["body"] not in caplog.text and claim["text"] not in caplog.text
    assert "errors" in diag["attempts"][0]
    monkeypatch.setattr(g.cfg, "local_diagnostics", False)
    caplog.clear()
    simulate(monkeypatch, ["{}", "{}"])
    assert not caplog.text


def test_dedup_and_omission():
    diag = {}
    _, selected, n = g.context(
        "What is RAG?", [row, row, dict(row, body="z" * 5000)], 4096, diagnostics=diag
    )
    assert n == 2 and list(selected) == ["S1"]
    assert diag["omissions"] == {2: "near duplicate", 3: "context budget"}


def test_model_parameters(monkeypatch):
    import httpx

    sent = []

    def respond(request):
        body = json.loads(request.content)
        if request.url.path == "/api/show":
            return httpx.Response(
                200, json={"model_info": {"qwen2.context_length": 3072}}
            )
        sent.append(body)
        return httpx.Response(
            200,
            json={
                "message": {"content": payload(claim)},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 300,
            },
        )

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: original(transport=httpx.MockTransport(respond)),
    )
    result = asyncio.run(g.answer("What is RAG?", [row], "ollama", "local", {}))
    assert result[2] == "answered"
    request = sent[0]
    assert request["messages"][0]["role"] == "system"
    assert "outside knowledge" in request["messages"][0]["content"]
    assert request["options"]["num_ctx"] <= 3072
    assert (
        request["options"]["num_predict"] == 512
        and request["options"]["temperature"] == 0
    )
    assert "stop" not in request["options"]
    assert request["format"]["properties"]["claims"]["items"]["properties"]["source"][
        "enum"
    ] == ["S1"]


def test_real_ollama_length_signal():
    import httpx

    def respond(request):
        return httpx.Response(
            200,
            json={
                "message": {"content": "incomplete"},
                "done_reason": "length",
                "done": True,
            },
        )

    async def call():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            await g.complete(client, "ollama", "local", [], False, 4096, 768, {})

    with pytest.raises(g.Incomplete):
        asyncio.run(call())


def test_general_skips_search(monkeypatch):
    from app import main

    def fail(*args, **kwargs):
        raise AssertionError("General AI touched the corpus")

    monkeypatch.setattr(main, "search", fail)
    monkeypatch.setattr(main, "active", fail)
    q = main.Chat(question="Explain sorting", answer_mode="general")
    assert main.retrieve_chat(q, {})[2]["hits"] == []
    assert main.scope(q) == "general"


def test_definition_beats_broader_impact():
    from app.intent import plan, signals

    rows = {
        "a": dict(row, page=10, body="Broader Impact\nPeople benefit from RAG."),
        "b": dict(row, page=1),
    }
    info = plan("what do you mean by rag", rows, True)
    signals(rows, info)
    assert info["expansions"]["RAG"] == "retrieval augmented generation"
    assert rows["b"]["boost"] > rows["a"]["boost"]
    signals(rows, plan("Explain the broader impact of RAG", rows, True))
    assert "peripheral" not in rows["a"]["signals"]


def test_prevent_one_sided_comparison(monkeypatch):
    from app.intent import missing_comparison

    q = questions[3][0]
    assert missing_comparison(q, "RAG retrieves information.") == ["fine-tuning"]
    assert not missing_comparison(q, "RAG and fine tuning differ.")
    calls = []

    async def respond(*args):
        calls.append(args[3])
        if len(calls) == 1:
            return payload(claim)
        return json.dumps(
            dict(
                status="partial",
                claims=[claim],
                supplement="Fine-tuning changes trained weights.",
            )
        )

    monkeypatch.setattr(g, "complete", respond)
    result = asyncio.run(g.answer(q, [row], "groq", "test", {}, mode="conversational"))
    assert "incomplete comparison" in calls[1][0]["content"]
    assert result[2] == "partial" and "**General knowledge**" in result[0]


def test_context_and_selected_evidence():
    sources = [
        dict(row, signals={"defines_acronym": 3}, boost=3),
        dict(row, body="RAG retrieves evidence before generating a response.", boost=2),
        dict(row, body="Broader impact and empirical results", boost=-1),
    ]
    diag = {}
    _, selected, n = g.context(questions[0][0], sources, 4096, diagnostics=diag)
    assert list(selected) == ["S1", "S2"] and n == 1
    assert diag["omissions"] == {3: "lower relevance for definition"}


def test_no_storage_of_diagnostic_raw_output(monkeypatch):
    from fastapi.testclient import TestClient

    from app import main

    async def reply(*args, diagnostics, **kwargs):
        diagnostics["attempts"] = [dict(raw_output="transient raw output")]
        return "A short response", {}, "general", None, 0

    monkeypatch.setattr(g, "answer", reply)
    with TestClient(main.app) as c:
        data = c.post(
            "/api/v1/chat",
            json=dict(answer_mode="general", provider="ollama", question="Hello"),
        ).json()
        assert data["details"]["raw_output"] == ["transient raw output"]
        history = c.get("/api/v1/conversations/" + data["conversation"])
        assert (
            "transient raw output" not in history.text
            and "A short response" in history.text
        )


def test_no_document_generalization(monkeypatch):
    async def forbidden(*args):
        raise AssertionError("Missing paper must not invoke general generation")

    monkeypatch.setattr(g, "complete", forbidden)
    for q in questions[5:7]:
        result = asyncio.run(
            g.answer(q[0], [], "ollama", "local", {}, mode="conversational")
        )
        assert result[0] == g.INSUFFICIENT


def test_retrieval_only_panel():
    result = asyncio.run(
        g.answer("OR-492", [row], "retrieval", "retrieval", {}, mode="conversational")
    )
    assert row["body"] not in result[0] and result[1]["S1"]["body"] == row["body"]


def test_supported_sentence_survives_unrelated_continuation(monkeypatch):
    text = "RAG combines retrieval and generation. It was invented by astronomers at a lunar observatory."
    response = payload(dict(claim, text=text))
    result, _, diag = simulate(monkeypatch, [response, response])
    assert result[2] == "partial" and "astronomers" not in result[0]
    assert (
        "generation" in result[0] and "sentence 2" in diag["attempts"][0]["errors"][0]
    )


def test_original_quote_replay():
    source = dict(
        body="Broader Impact\nOur models are more\nstrongly grounded in factual knowledge. RAG has uses."
    )
    quote = "Our models are more strongly grounded in factual knowledge."
    parsed = g.Answer(
        status="answered",
        claims=[
            dict(
                source="S1",
                text="The models are more strongly grounded in factual knowledge.",
                quote=quote,
            )
        ],
    )
    _, links = g.validate(parsed, {"S1": source})
    assert "more\nstrongly" in links["S1"]["quotes"][0]
    parsed.claims[0].text = "RAG stands for Retrieval-Augmented Generation."
    with pytest.raises(ValueError):
        g.validate(parsed, {"S1": source})


def test_standalone_analogy_cannot_inherit_a_source_badge(monkeypatch):
    illustration = "Imagine a librarian consulting a book to answer your question."
    output = payload(dict(source="S1", text=illustration))
    result, _, _ = simulate(monkeypatch, [output], "conversational")
    assert result[2] == "supplementary"
    assert result[0] == illustration and "[S1]" not in result[0]
    strict, _, _ = simulate(monkeypatch, [output, output], "strict")
    assert strict[2:4] == ("unavailable", "Citation validation failed")


@pytest.mark.parametrize("include_supported", [True, False])
def test_hypothetical_survives_rejected_sibling(monkeypatch, include_supported):
    illustration = (
        "For example, if asked about the plot of a novel, RAG could retrieve a summary."
    )
    items = [
        dict(text="Unsupported.", source="S88"),
        dict(text=illustration, source="S1"),
    ]
    if include_supported:
        items.insert(0, claim)
    output = payload(*items)
    result, _, _ = simulate(monkeypatch, [output, output], "conversational")
    assert "Unsupported" not in result[0]
    if include_supported:
        assert result[2] == "partial"
        assert result[0].endswith("**General knowledge**\n\n" + illustration)
    else:
        assert result[2] == "supplementary" and result[0] == illustration
