import re
from functools import lru_cache

TOKEN = re.compile(r"[\w]+(?:[.\-/:][\w]+)*")
QUESTION_WORDS = set("how when why where who which what".split())
FUNCTION_WORDS = set("is are was were a an the does do did".split())
OPENERS = QUESTION_WORDS | FUNCTION_WORDS | {"can", "compare", "explain"}


def terms(text):
    return TOKEN.findall(text.casefold())


def anchors(q):
    """Whole technical identifiers and contiguous name-like tokens, in query order."""
    tokens = TOKEN.findall(q)
    names = []
    span = []
    for i, word in enumerate(tokens):
        if i == 0 and word.casefold() in OPENERS:
            continue
        if word.istitle() and word.isalpha() and len(word) > 1:
            span.append(word.casefold())
            continue
        if span:
            names.append(" ".join(span))
            span = []
        if (word.isupper() and len(word) > 1) or (
            any(c.isalpha() for c in word) and any(c.isdigit() for c in word)
        ):
            names.append(word.casefold())
    if span:
        names.append(" ".join(span))
    return list(dict.fromkeys(names))


def lexical_winner(question, shortlist):
    # Keep a consensus hit only if the query supplies a literal name or ID.
    names = anchors(question)
    if not names:
        return None
    for hit in shortlist[:2]:
        if hit.get("bm25_rank") == 1 and any(
            f" {name} " in f" {hit['terms']} " for name in names
        ):
            return hit["id"]
    return None


@lru_cache(maxsize=1)
def statistics(documents):
    """Only reuse an identical ordered term matrix. IDs bind scores to the scope."""
    from rank_bm25 import BM25Plus

    tokens = [text.split() for _, text in documents]
    return BM25Plus(tokens, delta=0) if any(tokens) else None


def lexical(q, rows, k):
    index = statistics(tuple((key, row["terms"]) for key, row in rows.items()))
    if index is None:
        return []
    words = terms(q)
    # In short records even an English article can have a large inverse frequency.
    if words and words[0] in QUESTION_WORDS:
        # Keep uppercase acronyms even when their spelling resembles a function word.
        keep = {w.casefold() for w in TOKEN.findall(q) if w.isupper()}
        content = [w for w in words if w not in FUNCTION_WORDS or w in keep]
        if any(w in index.idf for w in content):
            words = content
    scores = index.get_scores(words)
    # Count an exact multiword name once more, capped by its least distinctive token.
    for phrase in anchors(q):
        if " " not in phrase:
            continue
        bonus = min(index.idf.get(w, 0) for w in phrase.split())
        if bonus:
            for i, row in enumerate(rows.values()):
                if f" {phrase} " in f" {row['terms']} ":
                    scores[i] += bonus
    return sorted(
        ((key, float(s)) for key, s in zip(rows, scores) if s > 0),
        key=lambda x: (-x[1], x[0]),
    )[:k]


def fuse(lists, k):
    scores = {}
    for method, hits in lists.items():
        for rank, (key, value) in enumerate(hits, 1):
            row = scores.setdefault(key, {"rrf": 0.0})
            row[method] = value
            row[method + "_rank"] = rank
            row["rrf"] += 1 / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1]["rrf"], pair[0]))
