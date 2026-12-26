import json
import re
from functools import lru_cache

from .config import cfg
from .db import lock, query, timed
from .intent import clean, plan, signals
from .models import encode


@lru_cache(maxsize=1)
def vectors():
    import chromadb

    return chromadb.PersistentClient(
        path=str(cfg.chroma_directory)
    ).get_or_create_collection(
        "passages_" + cfg.embedding_revision,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )


def index(rows, times):
    for i in range(0, len(rows), cfg.batch_size):
        batch = rows[i : i + cfg.batch_size]
        values = encode([r["body"] for r in batch])
        vectors().upsert(
            ids=[r["id"] for r in batch],
            embeddings=values,
            metadatas=[{"doc": r["doc"], "version": r["version"]} for r in batch],
        )


def active(docs, collections):
    selected = {
        r["doc"]
        for r in (query("select * from members") if collections else ())
        if r["collection"] in collections
    }
    return [
        d
        for d in query("select * from documents where active>0")
        if d["signature"] == cfg.signature
        and (not docs or d["id"] in docs)
        and (not collections or d["id"] in selected)
    ]


def corpus(docs, collections):
    selected = active(docs, collections)
    if not selected:
        return {}
    # Preserve document order and active versions without one round trip per file.
    keys = [(d["id"], d["active"]) for d in selected]
    passages = query(
        """select c.*, s.key as ordinal from json_each(:keys) s
           join chunks c on c.doc=json_extract(s.value,'$[0]')
                        and c.version=json_extract(s.value,'$[1]')
           order by s.key,c.position""",
        keys=json.dumps(keys),
    )
    rows = {}
    for row in passages:
        doc = selected[row.pop("ordinal")]
        row.update(name=doc["name"], filename=doc["filename"])
        rows[row["id"]] = row
    return rows


def semantic(q, rows, times):
    with timed(times, "embedding"):
        v = encode([q])
    with timed(times, "vector"):
        hits = []
        ids = list(rows)
        for i in range(0, len(ids), 2000):
            batch = ids[i : i + 2000]
            res = vectors().query(
                query_embeddings=v,
                ids=batch,
                n_results=min(len(batch), cfg.vector_top_k),
                include=["distances"],
            )
            hits.extend(zip(res["ids"][0], (1 - float(d) for d in res["distances"][0])))
        return sorted(hits, key=lambda x: (-x[1], x[0]))[: cfg.vector_top_k]


def supplement(question, rows, hits, info):
    """One scoped lexical pass for missing definitions, caveats or score tables."""
    q = clean(question)
    role = re.search(r"\b(?:used|serves?|acts?) as (?:the |an? )?([\w-]+)", q, re.I)
    acronym = re.search(r"\b[A-Z]{2,8}\b", q)
    needed = 1
    if re.search(r"\bscores?\b", q, re.I):
        # Only use abbreviations defined for phrases in the question itself.
        aliases = set()
        for row in hits:
            for phrase, short in re.findall(
                r"\b([A-Z][\w-]+(?: [A-Z][\w-]+){1,4}) \(([A-Z]{2,8})\)",
                clean(row["body"]),
            ):
                name = " ".join(phrase.split()[-len(short) :])
                if name.casefold() in q.casefold():
                    aliases.add(short)
        if not aliases:
            return hits
        pattern = rf"^.*?\btable\b.*?\b(?:{'|'.join(sorted(aliases))})\b(?=.*\d+\.\d+)"
    elif role:
        term = re.escape(role[1])
        pattern = rf"\b{term}\s*(?::|component\b|is\b|uses?\b)"
    elif acronym and re.search(r"\b(role|function|stand|mean)\b", q, re.I):
        term = re.escape(acronym[0])
        pattern = rf"(?:\(\s*|henceforth |hereafter |called |abbreviated as ){term}\b|\b{term} (?:stands for|is a)\b"
    elif re.search(r"\b(limitations?|drawbacks?|weaknesses|shortcomings)\b", q, re.I):
        needed = 2
        pattern = r"\b(limitations?|drawbacks?|weaknesses|shortcomings|downsides?|cannot always|not always|never be|fails? to|prone to|suffers? from)\b"
    else:
        return hits
    match = re.compile(pattern, re.I)

    def matches(row):
        return len(match.findall(clean(row["section"] + " " + row["body"])))

    relevant = [r for r in hits if matches(r)]
    if len(relevant) >= needed:
        return hits
    # Use question terms to disambiguate multiple matching sections.
    terms = set(re.findall(r"\w{4,}", q.casefold()))
    seen = {r["id"] for r in hits}
    candidates = [r for r in rows.values() if r["id"] not in seen and matches(r)]
    adjacent = {(r["doc"], r["position"] + 1) for r in relevant}
    candidates.sort(
        key=lambda r: (
            matches(r),
            (r["doc"], r["position"]) in adjacent,
            len(terms.intersection(r["terms"].split())),
        ),
        reverse=True,
    )
    extra = candidates[:2]
    info["secondary_hits"] = len(extra)
    return relevant + extra + [r for r in hits if r not in relevant] if extra else hits


def search(
    q,
    mode="hybrid",
    docs=(),
    collections=(),
    limit=None,
    strict=False,
    times=None,
    expand=None,
    progress=None,
    strict_question=None,
):
    from .models import rerank
    from .ranking import fuse, lexical, lexical_winner

    if times is None:
        times = {}
    warning = None
    with lock, timed(times, "retrieval"):
        rows = corpus(docs, collections)
        with timed(times, "planning"):
            info = plan(q, rows, cfg.query_expansion if expand is None else expand)
            signals(rows, info)
        rankings = {}
        if rows and mode != "bm25":
            rankings["cosine"] = semantic(q, rows, times)
        if rows and mode != "vector":
            with timed(times, "bm25"):
                rankings["bm25"] = lexical(q, rows, cfg.bm25_top_k)
        variant = info["variant"]
        if variant and rows and mode in ("hybrid", "rerank"):
            with timed(times, "expansion"):
                rankings["expanded_cosine"] = semantic(variant, rows, {})
                rankings["expanded_bm25"] = lexical(variant, rows, cfg.bm25_top_k)
        if (
            rows
            and mode in ("hybrid", "rerank")
            and any(r["boost"] >= 1.5 for r in rows.values())
        ):
            rankings["structural"] = [
                (r["id"], r["boost"])
                for r in sorted(rows.values(), key=lambda r: (-r["boost"], r["id"]))[
                    : cfg.rerank_top_k
                ]
                if r["boost"] >= 1.5
            ]
        if progress:
            progress("Ranking evidence")
        with timed(times, "fusion"):
            hits = []
            seen = set()
            for rank, (key, score) in enumerate(fuse(rankings, cfg.rrf_k), 1):
                row = rows[key]
                if row["body"] in seen:
                    continue
                seen.add(row["body"])
                if len(rankings) < 2:
                    score.pop("rrf")
                hits.append(dict(row, **score, fused_rank=rank))
        if mode in ("hybrid", "rerank"):
            for row in hits:
                row["adjusted_rrf"] = row["rrf"] + row["boost"] / (cfg.rrf_k + 1)
            hits.sort(key=lambda r: (-r["adjusted_rrf"], r["id"]))
            hits = hits[: cfg.rerank_top_k]
        if hits and mode == "rerank":
            with timed(times, "reranking"):
                try:
                    winner = lexical_winner(q, hits)
                    hits = rerank(
                        variant
                        if variant
                        and (info["expansions"] or "summary" in info["intents"])
                        else q,
                        hits,
                    )
                    for r in hits:
                        r["adjusted_rerank"] = r["rerank"] + r["boost"]
                    if winner:
                        info["preserved_lexical_id"] = winner
                    hits.sort(
                        key=lambda r: (
                            r["id"] != winner,
                            -r["adjusted_rerank"],
                            r["id"],
                        )
                    )
                except (OSError, RuntimeError, ValueError, ImportError):
                    if strict:
                        raise
                    warning = (
                        "Reranker unavailable. Showing hybrid ranks. Run make models."
                    )
        if strict_question:
            with timed(times, "secondary_retrieval"):
                hits = supplement(
                    strict_question, rows, hits[: limit or cfg.final_context_k], info
                )
        output = [
            dict(r, rank=i)
            for i, r in enumerate(hits[: limit or cfg.final_context_k], 1)
        ]
        for r in output:
            r.pop("terms")
    return dict(hits=output, warning=warning, timings=times, diagnostics=info)
