"""Query-time signals derived only from the selected, active passages."""

import re
import unicodedata
from collections import Counter

CATEGORIES = {
    "follow-up": r"\b(that|again|previous|it|those|they|them|its|this approach)\b",
    "comparison": r"\b(compare|difference|contrast|versus|vs)\b",
    "tradeoffs": r"\b(advantages?|disadvantages?|limitations?|drawbacks?|strengths?|weaknesses?|pros|cons)\b",
    "summary": r"summari[sz]|\bsummary\b|(?:major |main |key )?contributions of (?:this|the) (?:paper|document)|overview|explain (?:the|this) (?:research )?(?:paper|document)",
    "math": r"equation|formula|derive|mathemat|proof|theorem",
    "numerical": r"how (?:much|many|long)|percentage|number of|value of",
    "methodology": r"method|experiment|procedure|research design|how did",
    "definition": r"^(?:what (?:is|are|does .* mean|do you mean by)|define|meaning of|explain\b)",
    "document": r"paper|research|document|according to|section|page \d+",
    "concept": r"how (?:does|do)|architecture|mechanism|example|explain",
}


def reference_text(question):
    """Ignore impersonal constructions only while checking for references to history."""
    return re.sub(
        r"\b(?:(?:is|was) it (?:that|\w+ to)|(?:does|did) it (?:take to|mean when))\b",
        " ",
        question,
        flags=re.I,
    )


def classify(q):
    result = [
        k
        for k, p in CATEGORIES.items()
        if re.search(p, reference_text(q) if k == "follow-up" else q.strip(), re.I)
    ]
    if (
        "summary" in result
        and re.search(
            r"\b(?:in detail|detailed|teach|step[ -]by[ -]step|in[ -]depth|walk me through)\b",
            q,
            re.I,
        )
        and not re.search(r"summar|overview|contributions", q, re.I)
    ):
        result.remove("summary")
    if "definition" in result and set(result) & {
        "tradeoffs",
        "summary",
        "comparison",
        "math",
        "follow-up",
        "numerical",
        "methodology",
    }:
        result.remove("definition")
    return result or ["other"]


def clean(text):
    return " ".join(
        re.sub(
            r"(?<=[a-z])-\s*\n(?=[a-z])", "", unicodedata.normalize("NFKC", text)
        ).split()
    )


def plan(q, rows, expand):
    normalized = clean(q)
    intents = classify(normalized)
    focus = re.sub(
        r"^(?:what (?:do you mean by|is|are)|define|explain|meaning of)\s+",
        "",
        normalized,
        flags=re.I,
    ).strip(" ?.!")
    focus = re.split(r"\s+(?:like I|in simple|for a beginner)", focus, flags=re.I)[0]
    words = set(re.findall(r"\b[A-Za-z]{2,8}\b", normalized.upper()))
    forms = {}
    if expand:
        for row in rows.values():
            if "(" not in row["body"]:
                continue
            body = clean(row["body"])
            for m in re.finditer(r"\(([A-Z]{2,8})\)", body):
                acronym = m[1]
                if acronym not in words:
                    continue
                parts = re.findall(
                    r"[A-Za-z]+", body[max(0, m.start() - 120) : m.start()]
                )[-len(acronym) :]
                if "".join(w[0].upper() for w in parts) == acronym:
                    forms.setdefault(acronym, set()).add(" ".join(parts).lower())
    expansions = {k: next(iter(v)) for k, v in forms.items() if len(v) == 1}
    variant = focus
    for k, v in expansions.items():
        variant = re.sub(r"\b" + k + r"\b", v + " (" + k + ")", variant, flags=re.I)
    if "definition" in intents and variant:
        variant += " definition and architecture"
    if "summary" in intents:
        variant = "abstract introduction main contribution method conclusions"
    if "tradeoffs" in intents:
        variant += " limitations weaknesses discussion"
    return dict(
        original=q,
        normalized=normalized,
        focus=focus,
        intents=intents,
        expansions=expansions,
        variant=variant
        if expand and variant != normalized.strip(" ?.!") and len(variant) < 320
        else "",
    )


def signals(rows, info):
    if not set(info["intents"]) & {"definition", "summary", "comparison", "tradeoffs"}:
        for row in rows.values():
            row.update(signals={}, boost=0)
        return
    repeated = Counter()
    for row in rows.values():
        lines = row["body"].splitlines()
        for line in (lines[0], lines[-1]):
            if 8 < len(line) < 100:
                repeated[(row["doc"], line)] += 1
    definition = "definition" in info["intents"]
    overview = "summary" in info["intents"]
    q = info["original"].lower()
    for row in rows.values():
        body = clean(row["body"]).lower()
        header = (row["section"] + " " + body[:100]).lower()
        features = {}
        if (definition or overview) and not re.search(
            r"bibliograph|reference|table|result|impact|experiment|example|footer|header",
            q,
        ):
            if (
                re.search(
                    r"\b(abstract|introduction|definitions?|background|methodology)\b",
                    header,
                )
                or row["page"] == 1
            ):
                features["opening"] = 0.65
            if (
                re.search(
                    r"\b(references|bibliography|broader impact|experimental results|table \d+)\b",
                    header,
                )
                or len(re.findall(r"\[\d+\]", body)) >= 6
            ):
                features["peripheral"] = -1.5
            if any(
                repeated[row["doc"], line] >= 3 and line.lower() not in q
                for line in row["body"].splitlines()
            ):
                features["repeated_edge"] = -0.4
            for key, form in info["expansions"].items():
                if form + " (" + key.lower() + ")" in body.replace("-", " "):
                    features["defines_acronym"] = 3.0
            if definition and re.search(
                r"\b"
                + re.escape(info["focus"].lower())
                + r" (?:is|means|refers to|stands for)\b",
                body,
            ):
                features["definition"] = 1.5
        if overview and (
            "abstract" in body or "introduction" in body or "conclusion" in header
        ):
            features["summary_section"] = 4.0
        if "comparison" in info["intents"]:
            compounds = re.findall(r"\b[\w]+-[\w-]+", q)
            if len(compounds) > 1 and all(term in body for term in compounds):
                features["both_terms"] = 2.0
            if any(
                term + " model " in body or term + " formulation" in body
                for term in compounds
            ):
                features["model_description"] = 1.5
        if "tradeoffs" in info["intents"] and re.search(
            r"limitations?|disadvantage|weakness|drawback|failure|future work", body
        ):
            features["limitations"] = 2.0
        row["signals"] = features
        row["boost"] = sum(features.values())


def comparison_terms(q):
    match = re.search(
        r"(?:difference between|compare)\s+(.+?)\s+(?:and|with|versus|vs\.?)\s+([^?.!]+)",
        q,
        re.I,
    )
    if not match:
        return []
    return [term.strip() for term in match.groups() if len(term.split()) <= 4]


def missing_comparison(q, text):
    def simplify(s):
        return re.sub(r"[^a-z0-9]", "", s.lower())

    return [
        term for term in comparison_terms(q) if simplify(term) not in simplify(text)
    ]
