"""Offline quota, prompt and citation regressions."""

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from pydantic import SecretStr

from app import generate, inference, summary
from app.config import cfg

ROW = dict(
    id="a",
    version=1,
    name="sample",
    section="Results",
    doc="one",
    page=1,
    body="The measured pressure was 47 kPa.",
)
CLAIM = json.dumps(
    dict(status="answered", claims=[dict(source="S1", text=ROW["body"])])
)


@pytest.mark.parametrize(
    "question,inputs,output",
    [
        ("What is RAG?", 1200, 400),
        ("Explain RAG", 1800, 700),
        ("Compare A and B", 2500, 1000),
        ("Explain the mathematical formula", 3000, 1200),
        ("What are the experimental results?", 3000, 1200),
        ("Summarize this paper", 4500, 1200),
    ],
)
def test_limits(question, inputs, output):
    assert generate.limits(question, "groq") == (inputs + output, output)


def test_prompt_and_history(monkeypatch):
    sent = []

    async def reply(*args):
        system, prompt = (m["content"] for m in args[3])
        sent.append(prompt)
        assert args[-1]["estimated_input"] == generate.input_cost(system, prompt) <= 600
        return CLAIM if args[4] else "Hello"

    monkeypatch.setattr(generate, "complete", reply)
    monkeypatch.setattr(cfg, "groq_definition_budget", (600, 300))
    q = "What is pressure?"
    result = asyncio.run(
        generate.answer(q, [ROW, dict(ROW, body="long " * 1000)], "groq", "fixture", {})
    )
    assert result[2] == "partial" and "budget" in result[3] and "[S1]" in result[0]
    assert ROW["body"] in sent[0] and q in sent[0]
    for history in ("previous chat", "previous chat " * 400):
        result = asyncio.run(
            generate.answer(
                q, [], "groq", "fixture", {}, history=history, mode="general"
            )
        )
    assert sent[1] == "previous chat\n" + q and len(sent) == 2
    assert result[2] == "unavailable" and "context" in result[3]


def test_multi_source_selection():
    other = dict(ROW, doc="two", name="second")
    variant = dict(ROW, body=ROW["body"].replace("47", "48"))
    prompt, links, omitted = generate.context(
        "Compare both", [ROW, ROW, variant, other], 3500, output=1000
    )
    assert list(links.values()) == [ROW, other, variant] and omitted == 1
    assert "48 kPa" in prompt


def mock_groq(monkeypatch, handler):
    monkeypatch.setattr(cfg, "groq_api_key", SecretStr("test-only"))
    monkeypatch.setattr(cfg, "cloud_processing_enabled", True)
    factory = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: factory(transport=httpx.MockTransport(handler)),
    )


def ask():
    d = {}
    result = asyncio.run(
        generate.answer(
            "What is pressure?", [ROW], "groq", "fixture", {}, diagnostics=d
        )
    )
    return result, d


def test_quota_headers_and_blocked_calls(monkeypatch):
    calls = []

    def exhausted(request):
        calls.append(request)
        return httpx.Response(
            429,
            headers={
                "x-ratelimit-remaining-requests": "0",
                "x-ratelimit-remaining-tokens": "250",
                "x-ratelimit-reset-requests": "1m2s",
                "x-ratelimit-reset-tokens": "350ms",
                "x-private": "hidden",
            },
            text="hidden",
        )

    mock_groq(monkeypatch, exhausted)
    first, d = ask()
    assert d["rate_limit"] == dict(
        remaining_requests=0,
        remaining_tokens=250,
        reset_requests_s=62,
        reset_tokens_s=pytest.approx(0.35),
    )
    assert first[2:4] == ("unavailable", "Rate limited") and d["http_status"] == 429
    assert d["retry_after_s"] == 62 and "hidden" not in str(d)
    assert ask()[1]["model_calls"] == 0
    assert asyncio.run(inference.catalog()) == ([], "Rate limited")
    assert len(calls) == 1


@pytest.mark.parametrize("code", [413, 429, 503])
def test_size_and_service_errors_do_not_replay(monkeypatch, code):
    mock_groq(
        monkeypatch,
        lambda req: httpx.Response(
            code, json={"error": {"message": "Limit 6000, Requested 7000 private"}}
        ),
    )
    result, d = ask()
    assert d["model_calls"] == 1 and result[2] == "unavailable"
    assert ("size limit" in result[3]) == (code != 503)
    assert not inference.quota.blocked_until and "private" not in str(d)


def test_pacing_and_usage(monkeypatch):
    clock = [100.0]

    async def sleep(seconds):
        clock[0] += seconds

    monkeypatch.setattr(
        inference,
        "time",
        SimpleNamespace(monotonic=lambda: clock[0], time=lambda: clock[0]),
    )
    monkeypatch.setattr(inference.asyncio, "sleep", sleep)

    def deliver(req):
        assert json.loads(req.content)["max_completion_tokens"] == 400
        frame = dict(
            choices=[dict(delta=dict(content=CLAIM), finish_reason="stop")],
            usage=dict(prompt_tokens=280, completion_tokens=20),
        )
        return httpx.Response(
            200,
            text="data: " + json.dumps(frame) + "\n\n",
            headers={
                "x-ratelimit-remaining-tokens": "5",
                "x-ratelimit-reset-tokens": "2.5s",
            },
        )

    mock_groq(monkeypatch, deliver)
    result, d = ask()
    assert (
        result[2] == "answered"
        and result[1] == {"S1": dict(ROW, quotes=[])}
        and d["model_calls"] == 1
    )
    assert inference.quota.charges[0][1] == 300
    assert ask()[1]["attempts"][0]["pacing_s"] == 2.5
    monkeypatch.setattr(
        cfg, "groq_tokens_per_minute", d["attempts"][0]["estimated_input"] + 400
    )
    assert ask()[1]["attempts"][0]["pacing_s"] == 60
    monkeypatch.setattr(cfg, "groq_tokens_per_minute", 200)
    result, d = ask()
    assert d["model_calls"] == 0 and "per-minute" in result[3]


def test_bounded_summary(monkeypatch):
    seen = []

    async def reply(*args):
        seen.append(args[3][1]["content"])
        return CLAIM

    monkeypatch.setattr(generate, "complete", reply)
    monkeypatch.setattr(cfg, "groq_summary_budget", (1000, 400))
    rows = [
        dict(ROW, id=str(i), section=f"Part {i}", body=ROW["body"] + " words " * 170)
        for i in range(12)
    ]
    d = {}
    result = asyncio.run(
        summary.summarize(
            "Summarise this paper comprehensively, section by section.",
            rows,
            "groq",
            "bounded",
            {},
            d,
            lambda s: None,
        )
    )
    assert len(seen) == 5 and "Part 0" in seen[0] and "Part 11" in seen[-2]
    assert d["selected_chunks"] < d["total_chunks"] == 12
    assert result[2] == "partial" and "sections" in result[3]
    assert result[1]["S1"]["id"] == "0" and "summary_note" not in result[1]["S1"]


def test_correction_stops_at_rate_limit(monkeypatch):
    calls = []

    def deliver(req):
        calls.append(req)
        if len(calls) == 1:
            frame = dict(
                choices=[
                    dict(
                        delta=dict(content=CLAIM.replace("S1", "S99")),
                        finish_reason="stop",
                    )
                ]
            )
            return httpx.Response(200, text="data: " + json.dumps(frame) + "\n\n")
        return httpx.Response(429, headers={"retry-after": "30"})

    mock_groq(monkeypatch, deliver)
    result, d = ask()
    assert result[2:4] == ("unavailable", "Rate limited")
    assert d["model_calls"] == 2 and d["retries"] == 1
    assert "unknown evidence ID" in str(d["attempts"][0]["errors"])
    assert ask()[1]["model_calls"] == 0 and len(calls) == 2


def test_stream_interruption_is_not_an_abstention(monkeypatch):
    mock_groq(
        monkeypatch,
        lambda req: httpx.Response(200, text='data: {"error":"hidden"}\n\n'),
    )
    result, d = ask()
    assert d["model_calls"] == 1 and result[2] == "unavailable"
    assert result[3] == "Provider interrupted generation" and "hidden" not in str(d)


def test_cooldown_reaches_chat_warning_without_network(monkeypatch):
    from fastapi.testclient import TestClient

    from app import main

    monkeypatch.setattr(cfg, "groq_api_key", SecretStr("test-only"))
    monkeypatch.setattr(cfg, "cloud_processing_enabled", True)
    inference.quota.observe(httpx.Response(429, headers={"retry-after": "90"}), {})

    async def unexpected(*args, **kwargs):
        pytest.fail("contacted provider during cooldown")

    monkeypatch.setattr(httpx.AsyncClient, "send", unexpected)
    with TestClient(main.app) as client:
        result = client.post(
            "/api/v1/chat",
            json=dict(
                provider="groq", question="Hello", answer_mode="general", consent=True
            ),
        ).json()
    assert result["status"] == "unavailable"
    assert result["details"]["generation_warning"] == "Rate limited"
    diag = result["details"]["generation"]
    assert (
        diag["retry_at"]
        and 0 < diag["retry_after_s"] <= 90
        and diag["model_calls"] == 0
    )
