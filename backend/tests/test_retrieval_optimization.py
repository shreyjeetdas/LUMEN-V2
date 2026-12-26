"""Offline regression tests for ranking, scope and active-version filtering."""

import pytest
from sqlalchemy import create_engine

from app import db, main, models, ranking, retrieve
from app.config import cfg
from app.intent import classify


def test_literal_phrase_and_identifier_boundaries():
    rows = {
        "a": {"terms": "cedar green valley turbine"},
        "z": {"terms": "cedar valley green turbine"},
    }
    assert ranking.lexical("Where is Cedar Valley?", rows, 2)[0][0] == "z"
    assert (
        ranking.lexical_winner(
            "Where is Cedar Valley?", [dict(rows["a"], id="a", bm25_rank=1)]
        )
        is None
    )
    assert (
        ranking.lexical_winner(
            "Which A7-22/1 port?", [dict(id="a", terms="a7-22/10", bm25_rank=1)]
        )
        is None
    )
    assert (
        ranking.lexical_winner(
            "Which A7-22/1 port?", [dict(id="a", terms="a7-22/1", bm25_rank=1)]
        )
        == "a"
    )


def test_rare_articles_and_cache_keys():
    rows = {
        "a": {"terms": "is a clear sky"},
        "z": {"terms": "southwind permits renewal"},
    }
    ranking.statistics.cache_clear()
    assert ranking.lexical("How long is a Southwind pass valid?", rows, 1)[0][0] == "z"
    assert ranking.lexical("southwind", rows, 1)[0][0] == "z"
    assert ranking.statistics.cache_info().hits == 1
    assert ranking.lexical("southwind", dict(reversed(rows.items())), 1)[0][0] == "z"
    rows["z"]["terms"] = "replacement data"
    assert not ranking.lexical("southwind", rows, 1)
    assert ranking.lexical("a", rows, 1)[0][0] == "a"
    assert ranking.statistics.cache_info().currsize == 1


def test_reranking_retains_literal_consensus(monkeypatch):
    rows = {
        str(i): dict(
            id=str(i),
            body=body,
            terms=" ".join(ranking.terms(body)),
            section="",
            page=None,
            doc=str(i),
        )
        for i, body in enumerate(
            ["Birch Terrace maintenance hours"]
            + [f"Birch works branch {i} maintenance hours" for i in range(8)]
        )
    }
    monkeypatch.setattr(retrieve, "corpus", lambda *_: rows)
    monkeypatch.setattr(
        retrieve,
        "semantic",
        lambda *args: [(key, 1 - i / 10) for i, key in enumerate(rows)],
    )
    monkeypatch.setattr(
        models,
        "rerank",
        lambda q, hits: [dict(r, rerank=float(r["id"])) for r in reversed(hits)],
    )
    result = retrieve.search(
        "When does Birch Terrace close?", "rerank", expand=False, strict=True
    )
    assert result["hits"][0]["id"] == "0"
    assert result["hits"][0]["rerank"] == 0
    assert result["hits"][1]["rerank"] == 8
    assert result["diagnostics"]["preserved_lexical_id"] == "0"
    # Without literal support the cross-encoder remains in charge.
    assert (
        retrieve.search("maintenance hours", "rerank", expand=False)["hits"][0]["id"]
        == "8"
    )


@pytest.mark.parametrize(
    "q,follow",
    [
        ("How long does it take to register a boat?", False),
        ("Is it safe to open the hatch?", False),
        ("Where is it that the samples drain?", False),
        ("What does it mean when the light flashes?", False),
        ("How long does it take?", True),
        ("What does it cost?", True),
        ("Explain that again.", True),
    ],
)
def test_history_and_intent_agree(monkeypatch, q, follow):
    assert ("follow-up" in classify(q)) == follow
    monkeypatch.setattr(main, "scope", lambda _: "test")
    monkeypatch.setattr(main, "query", lambda *a, **k: [{"question": "Last topic"}])
    monkeypatch.setattr(main, "search", lambda *a, **k: dict(hits=[]))
    for mode in ("strict", "conversational"):
        request = main.Chat(question=q, conversation="history", answer_mode=mode)
        _, text, _ = main.retrieve_chat(request, {})
        assert text == ("Last topic " + q if follow else q)


def test_batched_loading_and_index_scope(tmp_path, monkeypatch):
    engine = create_engine("sqlite:///" + str(tmp_path / "scope.db"))
    monkeypatch.setattr(db, "engine", engine)
    monkeypatch.setattr(cfg, "document_directory", tmp_path / "docs")
    db.init()
    with db.transaction() as run:
        for doc in ("first", "second"):
            run(
                "insert into documents(id,name,filename,active,signature) values(:d,:d,:d,1,:sig)",
                d=doc,
                sig=cfg.signature,
            )
            for version in (1, 2):
                word = doc + str(version)
                run("insert into versions(doc,version) values(:d,:v)", d=doc, v=version)
                run(
                    "insert into chunks(id,doc,version,body,terms,section,position) values(:w,:d,:v,:w,:w,'',0)",
                    w=word,
                    d=doc,
                    v=version,
                )
        run("insert into collections(id,name) values('private','private')")
        run("insert into members values('first','private')")
    original = retrieve.query
    calls = []

    def track(sql, **kw):
        if "chunks" in sql:
            calls.append(sql)
        return original(sql, **kw)

    monkeypatch.setattr(retrieve, "query", track)

    def ids(docs=(), collections=()):
        return {
            r["id"]
            for r in retrieve.search(
                "first1 first2 second1", "bm25", docs, collections
            )["hits"]
        }

    assert ids() == {"first1", "second1"} and len(calls) == 1
    assert ids(collections=["private"]) == {"first1"}
    assert ids(["second"], ["private"]) == set()
    db.query("update documents set active=2 where id='first'")
    assert ids(["first"]) == {"first2"}
    db.query("delete from members")
    assert not ids(collections=["private"])
    db.query("update documents set signature='stale' where id='second'")
    assert ids() == {"first2"}
    db.query("delete from documents where id='first'")
    assert not ids()
    engine.dispose()
