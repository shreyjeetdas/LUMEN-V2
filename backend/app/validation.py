import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, Field

from .intent import clean

INSUFFICIENT = (
    "I couldn't find enough evidence in the selected documents to answer this question."
)


class Claim(BaseModel):
    text: str = Field(min_length=1, max_length=3000)
    source: str
    quote: str = ""


class Answer(BaseModel):
    status: Literal["answered", "partial", "insufficient"]
    claims: list[Claim]
    supplement: str = ""


def locate(quote, body):
    # Preserve original offsets for highlighting across PDF line wraps and ligatures.
    if quote in body:
        return quote
    chars = []
    offsets = []
    for match in re.finditer(r"(?<=[a-z])-\s*\n(?=[a-z])|\s+|.", body):
        value = match.group()
        if value.startswith("-") and "\n" in value:
            continue
        for ch in " " if value.isspace() else unicodedata.normalize("NFKC", value):
            chars.append(ch)
            offsets.append(match.span())
    target = clean(quote)
    start = "".join(chars).find(target)
    if not target or start < 0:
        raise ValueError("quotation does not match source")
    return body[offsets[start][0] : offsets[start + len(target) - 1][1]]


def numbers(text):
    return set(re.findall(r"(?<!\w)[+-]?\d+(?:[.,]\d+)*%?|(?<=\w)\d+", text))


def anchors(text):
    stop = set(
        "the this with that these those have from are can and its for not which was into their they has how what more than also model models using used".split()
    )
    return {
        w[:5] for w in re.findall(r"\w{3,}", clean(text).casefold()) if w not in stop
    }


def check(c, sources):
    marker = re.fullmatch(r"(?:\[\s*(s\d+)\s*\]|(s\d+))", c.source.strip(), re.I)
    if not marker:
        raise ValueError("invalid citation format")
    key = (marker[1] or marker[2]).upper()
    if key not in sources:
        raise ValueError("unknown evidence ID " + key[:8])
    row = sources[key]
    text = c.text.strip()
    for inline in re.findall(r"\[\s*(s\d+)\s*\]", text, re.I):
        if inline.upper() != key:
            raise ValueError("inconsistent inline citation")
    text = re.sub(r"\[\s*s\d+\s*\]", "", text, flags=re.I).strip()
    if not text:
        raise ValueError("empty claim")
    body = row["body"]
    quotes = [
        locate(q, body)
        for q in [c.quote.strip(), *re.findall(r'["“]([^"”]+)["”]', text)]
        if q
    ]
    reference = quotes[0] if c.quote.strip() else body
    if not numbers(text) <= numbers(reference):
        raise ValueError("unsupported number")
    for number, unit in re.findall(
        r"(\d+(?:\.\d+)?)\s*(kPa|MPa|Pa|kg|mg|km|cm|mm|mL|ms|GHz|MHz|hours?|minutes?|seconds?)\b",
        text,
    ):
        if not re.search(
            r"(?<![\d.])" + re.escape(number) + r"\s*" + re.escape(unit) + r"\b",
            reference,
        ):
            raise ValueError("unsupported unit")
    # Conservative lexical guard, not an entailment model.
    terms = anchors(text)
    common = terms & anchors(body)
    minimum = min(5, 1 + len(terms) // 4) if terms else int(not numbers(text))
    if len(common) < minimum:
        raise ValueError("insufficient shared factual anchors")
    for match in re.finditer(r"\b[A-Z]{3,}\b", text):
        name = match[0]
        if name.lower() in body.lower():
            continue
        preceding = re.findall(r"[A-Za-z]+", text[: match.start()])[-len(name) :]
        if "".join(w[0].upper() for w in preceding) == name and " ".join(
            preceding
        ).lower() in clean(body).lower().replace("-", " "):
            continue
        if name.lower() not in ("the", "and", "not", "for"):
            raise ValueError("unsupported acronym")
    if re.search(r"\b(stands for|short for)\b", text, re.I):
        phrase = re.split(r"\b(?:stands for|short for)\b", text, flags=re.I)[1]
        phrase = re.split(r"[,.;(]|\s+(?:and|which|is)\s+", phrase)[0]
        if not anchors(phrase) <= anchors(body):
            raise ValueError("unsupported acronym expansion")
    if len(text) > 350 and clean(text) in clean(body) and not quotes:
        raise ValueError("summarize instead of copying")
    return key, text, quotes


def review(parsed, sources, records=None):
    lines = []
    links = {}
    errors = []
    if parsed.status == "insufficient":
        return lines, links, errors
    if not parsed.claims:
        errors.append("missing claims")
    for i, c in enumerate(parsed.claims, 1):
        # Preserve syntax in Markdown blocks, math and quoted spans.
        parts = (
            [c.text]
            if c.quote or re.search(r'[`$"“]|^\s*[|#>-]', c.text, re.M)
            else re.split(r"(?<=[.!?])\s+(?=[A-Z])", c.text)
        )
        accepted = []
        quotes = []
        for j, part in enumerate(parts, 1):
            try:
                key, text, matched = check(c.model_copy(update={"text": part}), sources)
            except ValueError as e:
                errors.append(f"claim {i}, sentence {j}: {e}")
                continue
            accepted.append(text)
            quotes.extend(matched)
        if not accepted:
            continue
        if (
            len(c.text) > 350
            and clean(c.text) in clean(sources[key]["body"])
            and not quotes
        ):
            errors.append(f"claim {i}: summarize instead of copying")
            continue
        paragraph = " ".join(accepted)
        lines.append(f"{paragraph} [{key}]")
        if records is not None:
            records.append((key, paragraph))
        links[key] = dict(
            sources[key], quotes=links.get(key, {}).get("quotes", []) + quotes
        )
    return lines, links, errors


def validate(answer, sources):
    lines, links, errors = review(answer, sources)
    if errors:
        raise ValueError("; ".join(errors))
    return "\n\n".join(lines) or INSUFFICIENT, links


def audit_claims(parsed, sources):
    valid = sum(
        not review(Answer(status="answered", claims=[c]), sources)[2]
        for c in parsed.claims
    )
    return dict(
        claims=len(parsed.claims),
        references=sum(bool(c.source) for c in parsed.claims),
        valid=valid,
        covered=valid,
    )


def parse_claims(raw):
    """Return valid siblings even if one claim is malformed. Never salvage incomplete JSON."""
    import json

    from pydantic import ValidationError

    try:
        return Answer.model_validate_json(raw), []
    except ValidationError as exc:
        failures = exc.errors(include_input=False)
        if not all(
            len(e["loc"]) > 1
            and e["loc"][0] == "claims"
            and isinstance(e["loc"][1], int)
            for e in failures
        ):
            raise
        obj = json.loads(raw)
        rejected = {e["loc"][1] for e in failures}
        obj["claims"] = [c for i, c in enumerate(obj["claims"]) if i not in rejected]
        return Answer.model_validate(obj), [
            f"claim {e['loc'][1] + 1}: {e['type']} {e['loc'][-1]}" for e in failures[:3]
        ]


def separate_examples(parsed, allow_supplement):
    """Keep illustrative analogies from inheriting an empirical source badge."""
    examples = []
    for claim in parsed.claims:
        if claim.quote:
            continue
        marker = re.search(
            r"(?:^|(?<=[.!?])\s+)(?:Imagine\b|Think of (?:it|this) as\b|As an analogy\b|For an analogy\b|For example,?\s+(?:if|suppose|imagine|consider|let's|a hypothetical)\b)",
            claim.text,
            re.I,
        )
        if marker:
            if allow_supplement:
                examples.append(claim.text[marker.start() :].strip())
            claim.text = claim.text[: marker.start()].strip()
    if allow_supplement and examples:
        parsed.claims = [c for c in parsed.claims if c.text]
        if not parsed.claims:
            parsed.status = "insufficient"
    if examples:
        parsed.supplement = "\n\n".join([*examples, parsed.supplement]).strip()
    return "\n\n".join(examples)
