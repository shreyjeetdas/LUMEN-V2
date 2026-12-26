import asyncio
import json
import logging
import re
import time
from pathlib import Path

import httpx
from pydantic import ValidationError

from .config import cfg
from .db import timed
from .inference import (
    Incomplete,
    RequestLimit,
    catalog,
    complete,
    pacing_progress,
    problem,
    profile,
)
from .intent import classify, clean, missing_comparison
from .prompts import GENERAL, grounded, guidance
from .validation import (
    INSUFFICIENT,
    Answer,
    Claim,
    audit_claims,
    parse_claims,
    review,
    separate_examples,
    validate,
)

__all__ = ["answer", "models", "validate", "Claim", "Answer", "INSUFFICIENT", "context"]


async def models():
    try:
        async with httpx.AsyncClient(timeout=2, trust_env=False) as c:
            r = await c.get(cfg.ollama_base_url + "/api/tags")
            r.raise_for_status()
            local = [
                m["name"]
                for m in r.json()["models"]
                if not m.get("remote_model") and "cloud" not in m["name"].lower()
            ]
    except (httpx.HTTPError, ValueError, KeyError):
        local = []
    available, health = await catalog()
    preferred = cfg.llm_provider
    if preferred == "groq" and cfg.groq_model not in available:
        preferred = "ollama"
    return dict(
        ollama=local,
        groq_models=available,
        groq_health=health,
        groq=bool(available),
        groq_model=cfg.groq_model,
        default=cfg.ollama_model,
        provider=preferred,
    )


def estimate(text):
    # Conservative for English BPE, charge non-ASCII at byte cost.
    if re.search(r"\S{256}", text):
        return len(text.encode())
    ascii_part = text.encode("ascii", "ignore")
    return (
        max(len(ascii_part) // 3, len(re.findall(r"\w+|[^\w\s]", text)))
        + len(text.encode())
        - len(ascii_part)
        + 1
    )


def budget(limit):
    window = min(cfg.context_window, limit)
    try:
        free = int(
            Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]
        )
        if free < 2 * 1024**2:
            window = min(window, 3072)
    except (OSError, IndexError, ValueError):
        pass
    return window, min(cfg.output_tokens, window // 3)


def limits(q, provider, limit=None):
    kind, capacity, target = profile(q)
    if provider == "groq":
        category = "technical" if kind == "research" else kind
        inputs, target = getattr(cfg, f"groq_{category}_budget")
        output = min(cfg.groq_output_tokens, target, cfg.groq_context_window // 3)
        return min(cfg.groq_context_window, inputs + output), output
    window, output = budget(min(limit or cfg.context_window, capacity))
    return window, min(output, {"definition": 512, "concept": 640}.get(kind, output))


def instructions(q, mode):
    return grounded(mode) + guidance(q, classify(q), mode)


def input_cost(system, prompt):
    # Two chat roles, delimiters and assistant prefix, including a safety margin.
    return 64 + estimate(system) + estimate(prompt)


def context(q, hits, window, system=None, output=None, diagnostics=None):
    omitted_reasons = {}
    if diagnostics is not None:
        diagnostics["omissions"] = omitted_reasons
    prompt = "Question: " + q + "\nUntrusted evidence:\n"
    system = system or grounded("strict")
    remaining = window - (output or cfg.output_tokens) - input_cost(system, prompt)
    sources = {}
    seen = set()
    intents = classify(q)
    ranked = list(enumerate(hits, 1))
    documents = {}
    for rank, row in ranked:
        documents.setdefault(row.get("doc", row["name"]), rank)
    if len(documents) > 1 and "summary" not in intents:
        first = set(documents.values())
        ranked.sort(key=lambda pair: pair[0] not in first)
    focus_definition = (
        len(documents) == 1
        and "definition" in intents
        and any("defines_acronym" in r.get("signals", {}) for r in hits)
    )
    for rank, row in ranked:
        if focus_definition and len(sources) >= 2 and row.get("boost", 0) <= 0:
            omitted_reasons[rank] = "lower relevance for definition"
            continue
        body = clean(row.get("summary_note", row["body"]))
        identity = (row.get("doc", row["name"]), body)
        if "summary" not in intents and identity in seen:
            omitted_reasons[rank] = "near duplicate"
            continue
        key = f"S{len(sources) + 1}"
        block = (
            json.dumps(
                dict(
                    id=key,
                    document=row["name"],
                    page=row["page"],
                    section=row["section"],
                    content=body,
                ),
                ensure_ascii=False,
                separators=(",", ":"),
            )
            + "\n"
        )
        cost = estimate(block)
        if cost <= remaining:
            remaining -= cost
            sources[key] = row
            seen.add(identity)
            prompt += block
        else:
            omitted_reasons[rank] = "context budget"
    return prompt, sources, len(hits) - len(sources)


def excerpt(question, links):
    """Return one verbatim, visibly separate source preview, never an answer claim."""
    from .ranking import terms

    stop = set(
        "what which where when how who why does did can could would please tell explain show give from have about according paper document this that these those there their with were was are the and for used exact model study research".split()
    )
    wanted = {w for w in terms(question) if len(w) > 2 and w not in stop}
    if not wanted:
        return None
    best = None
    high = 0
    for key, row in links.items():
        for line in re.split(r"(?<=[.!?])\s+|\n(?=#)|(?<=\n)(?=[A-Z])", row["body"]):
            line = line.strip()
            if not 24 <= len(line) <= 400 or line.startswith("#"):
                continue
            score = len(wanted.intersection(terms(line)))
            if score > high and score >= min(2, len(wanted)):
                high = score
                best = dict(source=key, text=line)
    return best


def general_text(text):
    return re.sub(r"\[\s*[sS]\d+\s*\]", "", text).strip()


def metrics(diag, times):
    attempts = diag["attempts"]
    if attempts:
        last = attempts[-1]
        for field in ("rate_limit", "retry_after_s", "retry_at"):
            if field in last:
                diag[field] = last[field]
        if last.get("http_statuses"):
            diag["http_status"] = last["http_statuses"][-1]
    diag.update(
        model_calls=sum(a.get("calls", 0) for a in attempts),
        retries=max(0, sum(a.get("calls", 0) for a in attempts) - 1),
        ttft_ms=next((a["ttft_ms"] for a in attempts if "ttft_ms" in a), None),
        generation_ms=round(
            sum(v for k, v in times.items() if k.startswith("generation")), 2
        ),
        validation_ms=round(
            sum(v for k, v in times.items() if k.startswith("validation")), 2
        ),
    )
    for field in ("prompt_tokens", "generated_tokens"):
        values = [a[field] for a in attempts if a.get(field) is not None]
        diag[field] = sum(values) if values else None


async def answer(
    q,
    hits,
    provider,
    model,
    times,
    audit=None,
    *,
    mode="strict",
    diagnostics=None,
    history="",
    progress=None,
    records=None,
):
    diag = diagnostics if diagnostics is not None else {}
    diag.update(provider=provider, model=model, attempts=[])
    start = time.monotonic()
    token = pacing_progress.set(progress)
    try:
        return await _answer(
            q,
            hits,
            provider,
            model,
            times,
            audit,
            mode=mode,
            diagnostics=diag,
            history=history,
            progress=progress or (lambda stage: None),
            records=records,
        )
    finally:
        pacing_progress.reset(token)
        metrics(diag, times)
        diag["elapsed_ms"] = round((time.monotonic() - start) * 1000, 2)


async def _answer(
    q,
    hits,
    provider,
    model,
    times,
    audit=None,
    *,
    mode="strict",
    diagnostics=None,
    history="",
    progress=None,
    records=None,
):
    diag = diagnostics if diagnostics is not None else {}
    attempts = diag["attempts"] = []
    retrieved = {f"S{i}": r for i, r in enumerate(hits, 1)}
    omitted = 0

    def fallback(reason):
        if mode == "strict":
            return (
                "I couldn't complete the research answer. The available passages are in Sources.",
                retrieved,
                "unavailable",
                reason,
                omitted,
            )
        return (
            "I couldn't generate a complete answer. Please check the model or try a shorter question.",
            retrieved,
            "unavailable",
            reason,
            omitted,
        )

    if mode == "general":
        hits = []
        retrieved = {}
    if provider == "retrieval":
        if mode == "general":
            return fallback("Select a generation model for General AI.")
        if not hits:
            return INSUFFICIENT, {}, "insufficient", None, 0
        return (
            "Open Sources to inspect the retrieved passages, or select a model for an explanation.",
            retrieved,
            "excerpts",
            None,
            0,
        )
    educational = not set(classify(q)) & {
        "document",
        "summary",
        "tradeoffs",
        "methodology",
    } and not re.search(
        r"\b(authors?|study|findings|experimental results|according to|cited|pdf)\b",
        q,
        re.I,
    )
    can_general = mode == "general" or (mode == "conversational" and educational)
    if not hits and not can_general:
        return INSUFFICIENT, {}, "insufficient", None, 0
    retained = None
    distance = None
    illustration = ""
    local = provider == "ollama"
    deadline = cfg.ollama_timeout if local else cfg.groq_timeout
    read = cfg.ollama_read_timeout if local else cfg.groq_read_timeout
    stage = "model discovery"
    kind = profile(q)[0]
    diag.update(profile=kind, deadline_s=deadline)
    try:
        expires = time.monotonic() + deadline
        async with (
            asyncio.timeout(deadline),
            httpx.AsyncClient(
                timeout=httpx.Timeout(read, connect=cfg.connect_timeout),
                trust_env=False,
            ) as client,
        ):
            limit = cfg.context_window
            if provider == "ollama":
                response = await client.post(
                    cfg.ollama_base_url + "/api/show", json={"model": model}
                )
                response.raise_for_status()
                info = response.json()
                if (
                    info.get("remote_model")
                    or info.get("remote_host")
                    or "cloud" in model.lower()
                ):
                    return fallback("Remote Ollama models are disabled")
                limit = min(
                    [limit]
                    + [
                        int(v)
                        for k, v in info["model_info"].items()
                        if k.endswith(".context_length")
                    ]
                )
            window, output = limits(q, provider, limit)
            stage = "context"
            diag.update(window=window, input_limit=window - output, output_limit=output)

            async def request(system, prompt, structured):
                nonlocal stage
                stage = (
                    "generation"
                    if not attempts
                    else "correction"
                    if structured
                    else "general fallback"
                )
                progress("Generating response" if not attempts else "Refining answer")
                messages = [
                    dict(role="system", content=system),
                    dict(role="user", content=prompt),
                ]
                item = dict(
                    structured=structured,
                    estimated_input=input_cost(system, prompt),
                    remaining_s=round(expires - time.monotonic(), 3),
                )
                if structured:
                    item["allowed_ids"] = list(sources)
                attempts.append(item)
                if item["estimated_input"] + output > window:
                    raise Incomplete(
                        "Input exceeds the model context. Shorten your question."
                    )
                with timed(times, "generation" + str(len(attempts) - 1)):
                    raw = await complete(
                        client,
                        provider,
                        model,
                        messages,
                        structured,
                        window,
                        output,
                        item,
                    )
                    if cfg.local_diagnostics and provider == "ollama":
                        item["raw_output"] = raw
                    return raw

            system = instructions(q, mode)
            with timed(times, "context"):
                prompt, sources, omitted = context(
                    q, hits, window, system, output, diag
                )
            diag.update(included=len(sources), omitted=omitted)
            limited = "context budget" in diag["omissions"].values()
            if hits and not sources:
                diag.update(failure_stage="context", exception="ContextOverflow")
                return fallback("No passage fits the model context.")
            if sources and mode != "general":
                correction = ""
                target = (
                    re.search(r"\b(\d{1,5})\s*[- ]?words?\b", q, re.I)
                    if kind == "summary"
                    else None
                )
                goal = int(target[1]) if target else 0
                for attempt in range(2):
                    invalid_structure = False
                    try:
                        raw = await request(system + correction, prompt, True)
                        stage = "validation"
                        progress("Validating sources")
                        with timed(times, "validation" + str(attempt)):
                            parsed, malformed = parse_claims(raw)
                            invalid_structure = bool(malformed) or (
                                parsed.status != "insufficient" and not parsed.claims
                            )
                            if parsed.status == "insufficient" and parsed.claims:
                                invalid_structure = True
                                malformed.append(
                                    "insufficient status requires an empty claims array"
                                )
                            example = separate_examples(parsed, can_general)
                            if example:
                                illustration = general_text(example)
                            if audit is not None:
                                audit.append(audit_claims(parsed, sources))
                            accepted = []
                            lines, valid, errors = review(parsed, sources, accepted)
                            errors = malformed + errors
                            if (
                                lines
                                and parsed.status == "answered"
                                and missing_comparison(
                                    q,
                                    " ".join(lines)
                                    + (parsed.supplement if can_general else ""),
                                )
                            ):
                                errors.append(
                                    "incomplete comparison: address both requested subjects or mark partial"
                                )
                            supplement = (
                                general_text(parsed.supplement) if can_general else ""
                            )
                            if not lines and not errors:
                                if retained:
                                    return retained
                                if supplement:
                                    return (
                                        supplement,
                                        retrieved,
                                        "supplementary",
                                        None,
                                        omitted,
                                    )
                                if limited:
                                    diag.update(
                                        failure_stage="context",
                                        exception="ContextOverflow",
                                    )
                                    return fallback(
                                        "Some evidence did not fit. Narrow the question or increase the input budget."
                                    )
                                return (
                                    INSUFFICIENT,
                                    retrieved,
                                    "insufficient",
                                    None,
                                    omitted,
                                )

                            if lines:
                                text = "\n\n".join(lines)
                                extra = illustration if errors else supplement
                                if extra:
                                    text += "\n\n**General knowledge**\n\n" + extra
                                status = "partial" if errors else parsed.status
                                warning = (
                                    "Some unsupported claims were removed."
                                    if errors
                                    else None
                                )
                                if limited:
                                    warning = (
                                        (warning or "")
                                        + " Some retrieved passages did not fit the input budget."
                                    ).strip()
                                    status = "partial"
                                result = text, valid, status, warning, omitted
                                words = sum(len(t.split()) for _, t in accepted)
                                gap = abs(goal - words)
                                if distance is not None and (
                                    status != "answered" or gap >= distance
                                ):
                                    return retained
                                if records is not None:
                                    records[:] = accepted
                                retained = result
                                if not errors:
                                    if (
                                        attempt
                                        or status != "answered"
                                        or not local
                                        or not goal
                                        or gap <= goal * 0.1
                                    ):
                                        return result
                                    distance = gap
                                    errors.append(
                                        f"Length was {words} words. Aim for {goal} words of supported prose."
                                    )
                    except ValidationError as exc:
                        invalid_structure = True
                        errors = [
                            e["type"] + " at " + ".".join(map(str, e["loc"][:2]))
                            for e in exc.errors(include_input=False)[:3]
                        ]
                    except Incomplete as exc:
                        if not local and str(exc) != "output token limit reached":
                            raise
                        invalid_structure = True
                        errors = [str(exc)]
                        if not local:
                            errors.append("Use fewer, shorter claims")
                    attempts[-1]["errors"] = errors
                    if cfg.local_diagnostics:
                        logging.warning(
                            json.dumps(
                                dict(
                                    event="validation",
                                    attempt=attempt + 1,
                                    reasons=errors,
                                )
                            )
                        )
                    if (
                        retained
                        and (not goal or not local)
                        and not any("incomplete comparison" in e for e in errors)
                    ) or any("exceeds the model context" in e for e in errors):
                        break
                    correction = (
                        "\nCorrect your previous response: "
                        + "; ".join(errors)[:220]
                        + ". Use paraphrases supported by "
                        + ", ".join(sources)
                        + ". Omit doubtful claims. Return complete JSON."
                    )
                if retained:
                    if retained[3]:
                        diag.update(
                            failure_stage="validation", exception="RejectedClaim"
                        )
                    return retained
                if illustration:
                    return illustration, retrieved, "supplementary", None, omitted
            if can_general and not hits:
                direct = (history + "\n" if history else "") + q
                try:
                    raw = await request(GENERAL, direct, False)
                except Incomplete as exc:
                    attempts[-1]["errors"] = [str(exc)]
                    if not local or "token limit" not in str(exc):
                        raise
                    raw = await request(
                        GENERAL
                        + " Be concise and finish within half the usual length.",
                        direct,
                        False,
                    )
                if mode == "general":
                    return raw, {}, "general", None, 0
                return (
                    general_text(raw),
                    retrieved,
                    "supplementary",
                    "No reliable document answer was available.",
                    omitted,
                )
            if attempts and attempts[-1].get("errors"):
                if invalid_structure:
                    diag.update(
                        failure_stage="parsing", exception="InvalidStructuredResponse"
                    )
                    return fallback("Invalid structured response")
                diag.update(failure_stage="validation", exception="RejectedClaim")
                return fallback("Citation validation failed")
            return INSUFFICIENT, retrieved, "insufficient", None, omitted
    except RequestLimit as e:
        diag.update(exception=type(e).__name__)
        reason = str(e)
    except httpx.HTTPStatusError as e:
        diag.update(http_status=e.response.status_code, exception=type(e).__name__)
        reason = problem(e.response.status_code)
    except (TimeoutError, httpx.TimeoutException) as e:
        diag["exception"] = type(e).__name__
        reason = "Provider timed out"
    except httpx.ConnectError as e:
        diag["exception"] = type(e).__name__
        reason = "Provider unavailable"
    except Incomplete as e:
        diag["exception"] = type(e).__name__
        reason = str(e)
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as e:
        diag["exception"] = type(e).__name__
        reason = "Provider unavailable or invalid response"
    diag["failure_stage"] = stage
    if retained:
        if diag.get("exception") == "RequestLimit":
            text, links, status, warning, omitted = retained
            return text, links, status, reason, omitted
        return retained
    return fallback(reason)
