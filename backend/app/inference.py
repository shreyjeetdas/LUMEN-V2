"""Bounded asynchronous inference. No provider bodies or headers in errors."""

import asyncio
import json
import math
import re
import time
from collections import deque
from contextvars import ContextVar
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import httpx

from .config import cfg
from .intent import classify
from .prompts import response_schema

direct_stream = ContextVar("direct_stream", default=None)
BASE = "https://api.groq.com/openai/v1/"
PRODUCTION = (
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
)


class Incomplete(ValueError):
    pass


def auth():
    if not cfg.cloud_processing_enabled or not cfg.groq_api_key.get_secret_value():
        raise Incomplete("Cloud processing disabled or key missing")
    return {"Authorization": "Bearer " + cfg.groq_api_key.get_secret_value()}


def problem(code):
    return {
        400: "Invalid request or context limit exceeded",
        401: "Authentication failed",
        403: "Access denied",
        404: "Model unavailable",
        413: "Input exceeds provider limit",
        422: "Invalid generation format",
        429: "Rate limited",
    }.get(code, "Provider error")


async def catalog():
    try:
        headers = auth()
        quota.check({})
        async with (
            asyncio.timeout(6),
            httpx.AsyncClient(timeout=5, trust_env=False) as client,
        ):
            response = await client.get(BASE + "models", headers=headers)
            if response.status_code == 429:
                quota.observe(response, {})
                quota.check({})
            response.raise_for_status()
            ids = {m["id"] for m in response.json()["data"] if m.get("active", True)}
            available = [m for m in PRODUCTION if m in ids]
            return (
                available,
                "Connected"
                if cfg.groq_model in available
                else "Configured model unavailable",
            )
    except (Incomplete, RequestLimit) as e:
        return [], str(e)
    except httpx.HTTPStatusError as e:
        return [], problem(e.response.status_code)
    except (TimeoutError, httpx.HTTPError, ValueError, KeyError, TypeError):
        return [], "Model directory unavailable"


def profile(q):
    tags = set(classify(q))
    if "summary" in tags:
        return "summary", 32768, 3072
    if "comparison" in tags:
        return "comparison", 12288, 2200
    if "math" in tags or re.search(
        r"detailed|technical|in depth|step by step", q, re.I
    ):
        return "technical", 10240, 2500
    if tags & {"document", "methodology", "tradeoffs", "numerical"}:
        return "research", 16384, 2048
    if "definition" in tags and not re.search("analogy|example|explain", q, re.I):
        return "definition", 3072, 1024
    return "concept", 6144, 1500


def retry_delay(response, attempt=None):
    value = response.headers.get("retry-after")
    if value:
        try:
            if math.isfinite(float(value)):
                return max(0, float(value))
        except ValueError:
            try:
                return max(
                    0,
                    (
                        parsedate_to_datetime(value) - datetime.now(timezone.utc)
                    ).total_seconds(),
                )
            except (TypeError, ValueError, OverflowError):
                pass
    return 2**attempt if attempt is not None else None


class RequestLimit(Exception):
    """Safe, actionable message. Never include provider text."""


def duration(value):
    if not value:
        return None
    value = value.strip().lower()
    if re.fullmatch(r"\d+(?:\.\d+)?", value):
        return float(value) if math.isfinite(float(value)) else None
    if not re.fullmatch(r"(?:\d+(?:\.\d+)?(?:ms|[smhd]))+", value):
        return None
    scales = {"ms": 0.001, "s": 1, "m": 60, "h": 3600, "d": 86400}
    seconds = sum(
        float(n) * scales[u]
        for n, u in re.findall(r"(\d+(?:\.\d+)?)(ms|[smhd])", value)
    )
    return seconds if math.isfinite(seconds) else None


def rate_headers(response):
    info = {}
    for unit in ("tokens", "requests"):
        left = response.headers.get("x-ratelimit-remaining-" + unit, "")
        if re.fullmatch(r"\d{1,18}", left):
            info["remaining_" + unit] = int(left)
        reset = duration(response.headers.get("x-ratelimit-reset-" + unit))
        if reset is not None:
            info["reset_" + unit + "_s"] = reset
    if "retry-after" in response.headers:
        delay = retry_delay(response)
        if delay is not None:
            info["retry_after_s"] = delay
    return info


class GroqPacer:
    """The chat gate serializes generation. Keep quota state across chats."""

    def __init__(self):
        self.blocked_until = 0
        self.remaining = None
        self.reset = 0
        self.charges = deque()
        self.feedback = {}

    def observe(self, response, diag):
        info = rate_headers(response)
        diag["rate_limit"] = info
        now = time.monotonic()
        if "remaining_tokens" in info:
            self.remaining = info["remaining_tokens"]
            self.reset = now + info.get("reset_tokens_s", 60)
        waits = [
            info["reset_" + u + "_s"]
            for u in ("requests", "tokens")
            if info.get("remaining_" + u) == 0 and "reset_" + u + "_s" in info
        ]
        if response.status_code == 429:
            delay = (
                info.get("retry_after_s")
                or max(waits, default=0)
                or info.get("reset_tokens_s")
                or info.get("reset_requests_s")
                or 60
            )
            self.reset = now + delay
        elif info.get("remaining_requests") == 0:
            delay = info.get("reset_requests_s", 60)
        else:
            delay = 0
        if delay:
            self.blocked_until = max(self.blocked_until, now + delay)
        self.feedback = info

    def cooldown(self):
        delay = self.blocked_until - time.monotonic()
        if delay > 0:
            return dict(
                rate_limit=self.feedback,
                retry_after_s=math.ceil(delay),
                retry_at=time.time() + delay,
            )
        return {}

    def check(self, diag):
        if blocked := self.cooldown():
            diag.update(blocked)
            raise RequestLimit("Rate limited")

    async def pace(self, cost, diag):
        limit = cfg.groq_tokens_per_minute
        if cost > limit:
            raise RequestLimit(
                "Request exceeds the configured per-minute budget. Reduce the request size or adjust GROQ_TOKENS_PER_MINUTE."
            )
        deadline = time.monotonic() + diag.get("remaining_s", cfg.groq_timeout)
        while True:
            self.check(diag)
            now = time.monotonic()
            while self.charges and self.charges[0][0] <= now:
                self.charges.popleft()
            need = cost + sum(n for _, n in self.charges) - limit
            until = now
            for expiry, tokens in self.charges:
                if need <= 0:
                    break
                until = expiry
                need -= tokens
            if (
                self.remaining is not None
                and cost > self.remaining
                and now < self.reset
            ):
                until = max(until, self.reset)
                diag["rate_limit"] = self.feedback
            if until <= now:
                if diag.get("pacing_s") and (progress := pacing_progress.get()):
                    progress("Generating response")
                return
            delay = until - now
            if until + 5 >= deadline:
                diag.update(
                    retry_after_s=math.ceil(delay), retry_at=time.time() + delay
                )
                raise RequestLimit("Waiting for token budget")
            tick = min(1, delay)
            if progress := pacing_progress.get():
                progress(f"Waiting for token budget · {math.ceil(delay)}s")
            await asyncio.sleep(tick)
            diag["pacing_s"] = round(diag.get("pacing_s", 0) + tick, 3)


pacing_progress = ContextVar("pacing_progress", default=None)
quota = GroqPacer()


async def too_large(response):
    if response.status_code == 413:
        return True
    if response.status_code not in (400, 429):
        return False
    await response.aread()
    # Use the error only for classification. Never log or persist it.
    message = response.text[:4096].lower()
    sizes = re.search(r"limit\D{0,15}([\d,]+).*?requested\D{0,15}([\d,]+)", message)
    return (
        "request too large" in message
        or "context_length_exceeded" in message
        or (
            sizes
            and int(sizes[2].replace(",", "") or 0)
            > int(sizes[1].replace(",", "") or 0)
        )
    )


async def decode(response, local, diag, start, output):
    text = []
    done = False
    finish = None
    async for line in response.aiter_lines():
        if not line or line.startswith(":"):
            continue
        if line.startswith("data:"):
            line = line[5:].strip()
        if line == "[DONE]":
            break
        data = json.loads(line)
        if "error" in data:
            raise Incomplete("Provider interrupted generation")
        if local:
            piece = data.get("message", {}).get("content")
            if data.get("done"):
                done = True
                finish = data.get("done_reason")
                diag.update(
                    prompt_tokens=data.get("prompt_eval_count"),
                    generated_tokens=data.get("eval_count"),
                )
        else:
            usage = data.get("usage") or (data.get("x_groq") or {}).get("usage")
            if usage:
                diag.update(
                    prompt_tokens=usage.get("prompt_tokens"),
                    generated_tokens=usage.get("completion_tokens"),
                )
            if not data.get("choices"):
                continue
            choice = data["choices"][0]
            piece = (choice.get("delta") or choice.get("message") or {}).get("content")
            if choice.get("finish_reason"):
                done = True
                finish = choice["finish_reason"]
        if piece:
            if not text:
                diag["ttft_ms"] = round(1000 * (time.monotonic() - start), 2)
            text.append(piece)
            if direct_stream.get():
                direct_stream.get()({"delta": piece})
    diag["finish"] = finish
    if (
        not done
        or finish == "length"
        or (not finish and (diag.get("generated_tokens") or 0) >= output)
    ):
        raise Incomplete(
            "output token limit reached" if done else "interrupted response"
        )
    if finish not in (None, "stop"):
        raise Incomplete("Provider stopped generation")
    raw = "".join(text).strip()
    if not raw:
        raise Incomplete("empty model response")
    return raw


async def complete(client, provider, model, messages, structured, window, output, diag):
    local = provider == "ollama"
    temperature = 0 if structured else 0.3
    payload = dict(model=model, messages=messages, stream=True)
    headers = {}
    if local:
        url = cfg.ollama_base_url + "/api/chat"
        payload["options"] = dict(
            num_gpu=0, temperature=temperature, num_ctx=window, num_predict=output
        )
        if structured:
            payload["format"] = response_schema(diag["allowed_ids"])
    else:
        if provider != "groq":
            raise Incomplete("Unknown provider")
        url = BASE + "chat/completions"
        headers = auth()
        payload.update(temperature=temperature, max_completion_tokens=output)
        if model.startswith("openai/gpt-oss"):
            payload.update(reasoning_effort="low", reasoning_format="hidden")
        if structured:
            payload["response_format"] = {"type": "json_object"}
    if not local:
        cost = diag.get("estimated_input", 0) + output
        await quota.pace(cost, diag)
    start = time.monotonic()
    retries = 0
    while True:
        diag["calls"] = diag.get("calls", 0) + 1
        async with client.stream(
            "POST", url, json=payload, headers=headers
        ) as response:
            code = response.status_code
            diag.setdefault("http_statuses", []).append(code)
            if (
                local
                and structured
                and code in (400, 422)
                and payload["format"] != "json"
            ):
                payload["format"] = "json"
                diag["schema_fallback"] = True
                continue
            if not local:
                if await too_large(response):
                    diag["rate_limit"] = rate_headers(response)
                    raise RequestLimit(
                        "Request exceeds provider size limit. Reduce the input or output budget."
                    )
                quota.observe(response, diag)
                if code == 429:
                    quota.check(diag)
            if local and code in (429, 503):
                delay = retry_delay(response, retries)
                diag["retry_after_s"] = delay
                remaining = diag.get("remaining_s", cfg.ollama_timeout) - (
                    time.monotonic() - start
                )
                if retries < 2 and delay + 1 < remaining:
                    retries += 1
                    await asyncio.sleep(delay)
                    continue
            response.raise_for_status()
            try:
                return await decode(response, local, diag, start, output)
            finally:
                if not local:
                    used = (
                        diag.get("prompt_tokens") or diag.get("estimated_input", 0)
                    ) + (diag.get("generated_tokens") or output)
                    quota.charges.append((time.monotonic() + 60, used))
