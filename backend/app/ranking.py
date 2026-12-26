import re


def terms(text):
    return re.findall(r"[\w]+(?:[.\-/:][\w]+)*", text.casefold())


def lexical(q, rows, k):
    from rank_bm25 import BM25Plus

    words = terms(q)
    tokens = [r["terms"].split() for r in rows.values()]
    if not any(tokens):
        return []
    scores = BM25Plus(tokens, delta=0).get_scores(words)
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
