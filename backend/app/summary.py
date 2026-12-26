"""Document summaries over ordered active chunks with original-source validation."""

import asyncio
import re
from collections import OrderedDict

from . import generate
from .config import cfg

CACHE = OrderedDict()
MAP = "Summarize the key evidence from these sections for a later synthesis. Preserve the important findings, quantities and caveats. Be concise."


HEADING = re.compile(
    r"(?im)^\s*(?:\d+(?:\.\d+)*[. ]+)?(abstract|introduction|background|related work|method(?:s|ology)?|approach|experiments?|experimental results|evaluation|results|discussion|limitations|conclusions?|references)\s*$"
)


def sections(rows):
    # PDF extraction often supplies page offsets but no Markdown headings.
    current = {}
    for row in rows:
        doc = row["doc"]
        detected = HEADING.search(row["body"])
        if row["section"]:
            current[doc] = row["section"]
        elif detected:
            current[doc] = detected[1].title()
        yield dict(row, section=current.get(doc, ""))


def batches(rows, question, window, output, mode):
    def fits(group):
        _, _, missing = generate.context(prompt, group, window, system, output)
        return not missing

    prompt, system = question, generate.instructions(question, mode)
    if fits(rows):
        return [rows]
    prompt, system = MAP, generate.instructions(MAP, mode)
    groups = []
    current = []
    boundary = 0
    for row in rows:
        if current and (row["doc"], row["section"]) != (
            current[-1]["doc"],
            current[-1]["section"],
        ):
            boundary = len(current)
        if current and not fits(current + [row]):
            cut = (
                boundary
                if boundary and fits(current[boundary:] + [row])
                else len(current)
            )
            groups.append(current[:cut])
            current = current[cut:]
            boundary = 0
        current.append(row)
    if current:
        groups.append(current)
    # A shorter intermediate prompt can fit the entire input when the final one cannot.
    if len(groups) == 1 and len(rows) > 1:
        mid = len(rows) // 2
        return [rows[:mid], rows[mid:]]
    return groups


def detail_failure(detail):
    return detail.get("failure_stage") in {
        "model discovery",
        "generation",
        "correction",
    } and detail.get("exception") not in (None, "Incomplete")


def partial(rows, reason=None):
    links = {}
    lines = []
    for i, row in enumerate(rows, 1):
        key = f"S{i}"
        links[key] = original(row)
        lines.append(row["summary_note"] + f" [{key}]")
    return (
        "\n\n".join(lines),
        links,
        "partial",
        "Summary incomplete. Showing verified section notes."
        + (f" {reason}" if reason else ""),
        0,
    )


def original(row):
    return {k: v for k, v in row.items() if k != "summary_note"}


async def summarize(
    question, hits, provider, model, times, diagnostics, progress, mode="conversational"
):
    key = (
        question,
        mode,
        provider,
        model,
        cfg.context_window,
        cfg.output_tokens,
        cfg.groq_context_window,
        cfg.groq_output_tokens,
        cfg.groq_summary_budget,
        tuple((r["doc"], r["id"], r["version"], r["name"]) for r in hits),
    )
    diagnostics.update(
        profile="summary",
        provider=provider,
        model=model,
        attempts=[],
        passes=[],
        cache_hit=key in CACHE,
    )
    if key in CACHE:
        CACHE.move_to_end(key)
        generate.metrics(diagnostics, times)
        return CACHE[key]
    window, output = generate.limits(question, provider)
    rows = list(sections(hits))
    saved = []
    incomplete = False
    accepted = []

    async def step(prompt, group):
        nonlocal window, output
        accepted.clear()
        detail = {}
        durations = {}
        try:
            result = await generate.answer(
                prompt,
                group,
                provider,
                model,
                durations,
                mode=mode,
                records=accepted,
                diagnostics=detail,
                progress=progress,
            )
        finally:
            for k, v in durations.items():
                times[k] = times.get(k, 0) + v
            for attempt in detail.pop("attempts", []):
                attempt.pop("raw_output", None)
                diagnostics["attempts"].append(attempt)
            diagnostics["passes"].append(detail)
            if detail.get("exception"):
                diagnostics.update(
                    exception=detail["exception"], failure_stage=detail["failure_stage"]
                )
        window = detail.get("window", window)
        output = detail.get("output_limit", output)
        return result

    try:
        async with asyncio.timeout(cfg.summary_timeout):
            cloud = provider == "groq"
            for level in range(2 if cloud else 8):
                groups = (
                    [rows]
                    if cloud and level
                    else batches(rows, question, window, output, mode)
                )
                if cloud and len(groups) > 4:
                    # Sample complete section groups across the document, including both ends.
                    groups = [
                        groups[round(i * (len(groups) - 1) / 3)] for i in range(4)
                    ]
                    incomplete = True
                if not level:
                    diagnostics.update(
                        selected_chunks=sum(map(len, groups)), total_chunks=len(rows)
                    )
                if len(groups) == 1:
                    progress(
                        "Synthesizing summary" if level else "Summarizing document"
                    )
                    previous_window = window
                    result = await step(question, rows)
                    if (
                        not cloud
                        and result[4]
                        and len(rows) > 1
                        and window < previous_window
                    ):
                        continue
                    if saved and result[2] not in ("answered", "partial"):
                        return partial(saved, result[3])
                    text, links, status, warning, omitted = result
                    if (incomplete or omitted) and status in ("answered", "partial"):
                        status, warning = (
                            "partial",
                            "Some sections could not be summarized."
                            + (f" {warning}" if warning else ""),
                        )
                    result = (
                        text,
                        {k: original(r) for k, r in links.items()},
                        status,
                        warning,
                        omitted,
                    )
                    if status == "answered" and not warning:
                        CACHE[key] = result
                        if len(CACHE) > 16:
                            CACHE.popitem(last=False)
                    return result
                new = []
                for i, group in enumerate(groups, 1):
                    progress(f"Summarizing section group {i} of {len(groups)}")
                    result = await step(MAP, group)
                    if result[2] != "answered" or result[4]:
                        incomplete = True
                    new.extend(
                        dict(result[1][key], summary_note=text)
                        for key, text in accepted
                    )
                    if not level:
                        saved = new
                    if detail_failure(diagnostics["passes"][-1]):
                        return partial(saved, result[3]) if saved else result
                if not new and incomplete and result[2] == "insufficient":
                    return (
                        "The selected sections did not support a summary.",
                        {},
                        "unavailable",
                        "Document coverage was incomplete.",
                        len(hits),
                    )
                if not new:
                    return partial(saved, result[3]) if saved else result
                if (
                    level
                    and len(new) >= len(rows)
                    and sum(len(r["summary_note"]) for r in new)
                    >= sum(len(r["summary_note"]) for r in rows)
                ):
                    return partial(saved)
                rows = saved = new
            return partial(saved, result[3]) if saved else result
    except TimeoutError:
        diagnostics.update(failure_stage="summary", exception="TimeoutError")
        if saved:
            return partial(saved)
        return (
            "The summary deadline expired.",
            {f"S{i}": r for i, r in enumerate(hits[: cfg.final_context_k], 1)},
            "unavailable",
            "Try a smaller document or extend the summary deadline.",
            0,
        )
    finally:
        generate.metrics(diagnostics, times)
        diagnostics["retries"] = sum(p.get("retries", 0) for p in diagnostics["passes"])
