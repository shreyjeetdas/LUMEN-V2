import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app import generate, inference, main, summary
from app.config import cfg


def sample(n=1):
    return [
        dict(
            id=f"sample-{i}",
            version=1,
            name="fixture",
            doc="demo",
            section=f"Part {i}",
            page=i + 1,
            body="RAG uses a dense retriever. The dense retriever fetches relevant passages for generation. "
            + "Evidence from the handbook. " * 50,
        )
        for i in range(n)
    ]


@pytest.mark.parametrize(
    "question,kind",
    [
        ("Summarise this paper.", "summary"),
        ("Summarise this paper in 200 words.", "summary"),
        ("Explain this research paper.", "summary"),
        ("Give me the major contributions of this paper.", "summary"),
        ("What is RAG?", "definition"),
        ("Explain RAG using a real-world analogy.", "concept"),
        ("Explain the mathematical formulation.", "technical"),
        ("What are the major experimental results?", "research"),
        ("Compare RAG-Sequence and RAG-Token.", "comparison"),
    ],
)
def test_profiles(question, kind):
    assert inference.profile(question)[0] == kind


def test_partial_skips_correction(monkeypatch):
    calls = []

    async def respond(*args):
        calls.append(1)
        return json.dumps(
            dict(
                status="answered",
                claims=[
                    dict(
                        source="S1",
                        text="The dense retriever fetches relevant passages.",
                    ),
                    dict(source="S2", text="An unverified sentence."),
                ],
            )
        )

    monkeypatch.setattr(generate, "complete", respond)
    result = asyncio.run(generate.answer("What is RAG?", sample(), "groq", "test", {}))
    assert len(calls) == 1 and result[2] == "partial" and "unverified" not in result[0]


def test_timeout_of_correction(monkeypatch):
    async def respond(*args):
        if "Correct your previous" in args[3][0]["content"]:
            raise httpx.ReadTimeout("private")
        return json.dumps(
            dict(
                status="answered",
                claims=[
                    dict(
                        source="S1",
                        text="RAG uses a dense retriever to fetch relevant passages.",
                    )
                ],
            )
        )

    monkeypatch.setattr(generate, "complete", respond)
    diag = {}
    result = asyncio.run(
        generate.answer(
            "Compare RAG and fine-tuning.",
            sample(),
            "groq",
            "test",
            {},
            diagnostics=diag,
        )
    )
    assert (
        result[2] == "partial" and "timed out" not in result[3] and "[S1]" in result[0]
    )
    assert diag["failure_stage"] == "correction" and diag["exception"] == "ReadTimeout"


def test_deadline(monkeypatch):
    async def slow(*args):
        await asyncio.sleep(2)

    monkeypatch.setattr(generate, "complete", slow)
    monkeypatch.setattr(cfg, "groq_timeout", 0.03)
    d = {}
    result = asyncio.run(
        generate.answer("hello", [], "groq", "test", {}, mode="general", diagnostics=d)
    )
    assert result[3] == "Provider timed out" and d["exception"] == "TimeoutError"


def test_retry_after_and_stream(monkeypatch):
    monkeypatch.setattr(cfg, "cloud_processing_enabled", True)
    monkeypatch.setattr(cfg, "groq_api_key", SecretStr("test-only"))
    clock = [100.0]
    monkeypatch.setattr(
        inference,
        "time",
        type(
            "Clock", (), dict(monotonic=lambda: clock[0], time=lambda: 1000 + clock[0])
        ),
    )
    requests = []

    def deliver(req):
        requests.append(req)
        if len(requests) == 1:
            return httpx.Response(429, headers={"Retry-After": "2"})
        assert json.loads(req.content)["stream"]
        return httpx.Response(
            200,
            text='data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}],"x_groq":{"usage":{"prompt_tokens":8,"completion_tokens":2}}}\n\ndata: [DONE]\n',
        )

    async def call():
        async with httpx.AsyncClient(transport=httpx.MockTransport(deliver)) as client:
            for second in (100, 101):
                clock[0] = second
                d = {}
                with pytest.raises(inference.RequestLimit):
                    await inference.complete(
                        client, "groq", cfg.groq_model, [], False, 4096, 768, d
                    )
                assert d["retry_after_s"] == 102 - second and d["retry_at"] == 1102
                assert len(requests) == 1
            clock[0] = 102
            d = {}
            assert (
                await inference.complete(
                    client, "groq", cfg.groq_model, [], False, 4096, 768, d
                )
                == "ok"
            )
            assert d["calls"] == 1 and d["generated_tokens"] == 2 and d["ttft_ms"] >= 0

    asyncio.run(call())
    assert len(requests) == 2


def test_summary_hierarchy_and_cache(monkeypatch):
    monkeypatch.setattr(cfg, "groq_context_window", 2500)
    rows = sample(6)
    seen = []

    async def reply(*args):
        prompt = args[3][1]["content"]
        seen.append(prompt)
        return json.dumps(
            dict(
                status="answered",
                claims=[
                    dict(
                        source="S1",
                        text="The dense retriever fetches relevant passages.",
                    )
                ],
            )
        )

    monkeypatch.setattr(generate, "complete", reply)

    def run(rows):
        d = {}
        result = asyncio.run(
            summary.summarize(
                "Summarise this paper comprehensively, section by section.",
                rows,
                "groq",
                "fixture",
                {},
                d,
                lambda stage: None,
            )
        )
        assert result[2] == "answered" and result[1]["S1"]["body"] == rows[0]["body"]
        assert "summary_note" not in result[1]["S1"]
        return d

    assert not run(rows)["cache_hit"]
    assert len(seen) > 1 and "handbook" not in seen[-1]
    assert all(any(row["section"] in p for p in seen[:-1]) for row in rows)
    assert run(rows)["cache_hit"]
    seen.clear()
    assert not run([dict(rows[0], version=2)])["cache_hit"] and len(seen) == 1


def test_cloud_gate_and_progress(monkeypatch):
    monkeypatch.setattr(cfg, "cloud_processing_enabled", False)
    spec = dict(provider="groq", question="hello", answer_mode="general", consent=True)
    with TestClient(main.app) as c:
        assert c.post("/api/v1/chat", json=spec).status_code == 403
        monkeypatch.setattr(cfg, "cloud_processing_enabled", True)

        async def available():
            return [cfg.groq_model], "Connected"

        monkeypatch.setattr(generate, "catalog", available)
        assert c.post("/api/v1/chat", json=dict(spec, consent=False)).status_code == 403
        assert c.get("/api/v1/models").json()["provider"] == "groq"
        result = c.post("/api/v1/chat", json=dict(spec, model="unsupported")).json()
        assert result["details"]["generation"]["model_calls"] == 0

        async def reply(*args):
            return "Hello"

        monkeypatch.setattr(generate, "complete", reply)
        data = c.post(
            "/api/v1/chat", headers={"Accept": "application/x-ndjson"}, json=spec
        )
        events = [json.loads(line) for line in data.text.splitlines() if line]
        assert all(list(e) == ["stage"] for e in events[:-1])
        assert events[-1]["result"]["answer"] == "Hello"


def test_summary_cancel(monkeypatch):
    async def run():
        started = asyncio.Event()
        stopped = asyncio.Event()

        async def respond(*args):
            started.set()
            try:
                await asyncio.sleep(60)
            finally:
                stopped.set()

        monkeypatch.setattr(generate, "complete", respond)
        task = asyncio.create_task(
            summary.summarize(
                "Summarise this paper.",
                sample(),
                "groq",
                "cancel-test",
                {},
                {},
                lambda stage: None,
            )
        )
        await asyncio.wait_for(started.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert stopped.is_set()
        assert all(key[3] != "cancel-test" for key in summary.CACHE)

    asyncio.run(run())


def test_summary_deadline_keeps_section_notes(monkeypatch):
    monkeypatch.setattr(cfg, "groq_context_window", 2500)
    monkeypatch.setattr(cfg, "summary_timeout", 0.3)
    calls = []

    async def respond(*args):
        if calls:
            await asyncio.sleep(2)
        calls.append(1)
        return json.dumps(
            dict(
                status="answered",
                claims=[
                    dict(
                        source="S1",
                        text="The dense retriever fetches relevant passages.",
                    )
                ],
            )
        )

    monkeypatch.setattr(generate, "complete", respond)
    diag = {}
    result = asyncio.run(
        summary.summarize(
            "Summarise this paper comprehensively, section by section.",
            sample(6),
            "groq",
            "timeout-test",
            {},
            diag,
            lambda stage: None,
        )
    )
    assert (
        result[2] == "partial" and "[S1]" in result[0] and result[1]["S1"]["page"] == 1
    )
    assert diag["failure_stage"] == "summary"


def test_summary_preserves_mode_and_structured_paragraphs(monkeypatch):
    from app.validation import Answer, review

    rows = sample()
    records = []
    text = "The dense retriever fetches relevant passages.\n\nThe retriever uses passages for generation."
    parsed = Answer(status="answered", claims=[dict(source=" [s1] ", text=text)])
    _, _, errors = review(parsed, {"S1": rows[0]}, records)
    assert not errors and records == [("S1", text.replace("\n\n", " "))]
    systems = []

    async def reply(*args):
        systems.append(args[3][0]["content"])
        return parsed.model_dump_json()

    monkeypatch.setattr(generate, "complete", reply)
    for mode in ("conversational", "strict"):
        result = asyncio.run(
            summary.summarize(
                "Summarise this paper.",
                rows,
                "groq",
                "modes",
                {},
                {},
                lambda event: None,
                mode=mode,
            )
        )
        assert result[2] == "answered"
    assert (
        len(systems) == 2
        and "outside knowledge" not in systems[0]
        and "outside knowledge" in systems[1]
    )


def test_length_miss_keeps_valid_primary_without_retry(monkeypatch):
    async def reply(*args):
        if "Correct your previous" in args[3][0]["content"]:
            raise httpx.ReadTimeout("late")
        return json.dumps(
            dict(
                status="answered",
                claims=[
                    dict(
                        source="S1",
                        text="The dense retriever fetches relevant passages.",
                    )
                ],
            )
        )

    monkeypatch.setattr(generate, "complete", reply)
    d = {}
    result = asyncio.run(
        generate.answer(
            "Summarise this paper in 200 words.",
            sample(),
            "groq",
            "fixture",
            {},
            diagnostics=d,
        )
    )
    assert (
        len(d["attempts"]) == 1
        and result[2:4] == ("answered", None)
        and "[S1]" in result[0]
    )


def test_corrected_abstention(monkeypatch):
    outputs = iter(["{}", '{"status":"insufficient","claims":[]}'])

    async def reply(*args):
        return next(outputs)

    monkeypatch.setattr(generate, "complete", reply)
    result = asyncio.run(
        generate.answer(
            "What is the licence number?",
            sample(),
            "groq",
            "fixture",
            {},
            mode="conversational",
        )
    )
    assert result[2:4] == ("insufficient", None)
