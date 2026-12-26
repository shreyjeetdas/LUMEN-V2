"""Profile one isolated retrieval fixture in a fresh process. See RETRIEVAL_OPTIMIZATION.md."""

import argparse
import hashlib
import json
import os
import resource
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import rank_bm25
from lumen_scale_fixed import build

os.environ.update(
    CLOUD_PROCESSING_ENABLED="false", GROQ_API_KEY="", LLM_PROVIDER="retrieval"
)
from app.config import cfg
from app.evaluate import MODES, Case, score, verify_sources


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("size", choices=["10", "100", "500", "1000", "independent"])
    cli.add_argument("label")
    cli.add_argument("--repeats", type=int, default=3)
    cli.add_argument(
        "--prepare",
        action="store_true",
        help="Build the isolated index without measuring it",
    )
    args = cli.parse_args()
    if not args.label.isidentifier() or args.repeats < 1:
        cli.error("Use a simple label and at least one measured pass")
    folder = args.directory.resolve() / args.size
    folder.mkdir(parents=True, exist_ok=True)
    # Never open an existing library, even if a caller passes a workspace directory.
    marker = folder / ".retrieval-fixture"
    if not marker.exists():
        if any(folder.iterdir()):
            raise ValueError("Use an empty benchmark directory")
        if args.size == "independent":
            from retrieval_holdout import build_holdout

            build_holdout(folder)
        else:
            build(folder, int(args.size), 742)
        marker.touch()
    cfg.database_url = "sqlite:///" + str(folder / "bench.db")
    cfg.chroma_directory = folder / "vectors"
    cfg.document_directory = folder / "uploads"
    from app import db, library, retrieve

    db.init()
    dataset = folder / "datasets/starter.jsonl"
    cases = [
        Case.model_validate_json(line) for line in dataset.read_text().splitlines()
    ]
    sources = folder / "sources"
    verify_sources(cases, sources)
    if not (folder / "indexed").exists():
        for f in sorted(sources.iterdir()):
            job = library.queue(f.name, f.read_bytes())
            library.process(db.one("select * from jobs where id=:i", i=job["id"]))
        assert len(retrieve.active([], [])) == len(list(sources.iterdir()))
        (folder / "indexed").touch()
    else:
        # Match the initial model and Chroma state after ingestion.
        from app.models import encoder

        encoder()
        retrieve.vectors()
    if args.prepare:
        return
    stages = defaultdict(float)

    def wrap(obj, name, key):
        original = getattr(obj, name)

        def measured(*a, **kw):
            start = time.perf_counter()
            result = original(*a, **kw)
            stages[key] += (time.perf_counter() - start) * 1000
            return result

        setattr(obj, name, measured)

    wrap(retrieve, "active", "metadata")
    wrap(retrieve, "corpus", "load")
    wrap(rank_bm25.BM25Plus, "__init__", "statistics")
    original_query = retrieve.query

    def counted(sql, *a, **kw):
        if "chunks" in sql:
            stages["chunk_queries"] += 1
        return original_query(sql, *a, **kw)

    retrieve.query = counted
    records = []
    trace = {}
    for mode in MODES:
        for trial in range(args.repeats + 1):
            for case in cases:
                stages.clear()
                start = time.perf_counter()
                output = retrieve.search(case.question, mode, limit=20, strict=True)
                ms = (time.perf_counter() - start) * 1000
                hits = output["hits"]
                times = output["timings"]
                stages["load"] -= stages["metadata"]
                for field in (
                    "planning",
                    "bm25",
                    "embedding",
                    "vector",
                    "fusion",
                    "reranking",
                    "expansion",
                ):
                    stages[field] = times.get(field, 0)
                records.append(
                    dict(
                        mode=mode,
                        id=case.id,
                        trial=trial,
                        ms=round(ms, 4),
                        scores=score(case.evidence, hits),
                        stages={k: round(v, 4) for k, v in stages.items()},
                    )
                )
                if trial == 0:
                    trace.setdefault(case.id, {})[mode] = dict(
                        info=output["diagnostics"],
                        hits=[
                            {
                                k: v
                                for k, v in r.items()
                                if k not in ("doc", "signature", "name")
                            }
                            for r in hits
                        ],
                    )
    report = {}
    for mode in MODES:
        group = [r for r in records if r["mode"] == mode]
        cold = group[0]
        warm = [r for r in group if r["trial"]]

        def median(seq):
            return round(float(np.median(seq)), 3)

        report[mode] = dict(
            first_ms=cold["ms"],
            median=median([r["ms"] for r in warm]),
            p95=round(float(np.percentile([r["ms"] for r in warm], 95)), 3),
            quality={
                key: round(
                    float(
                        np.mean(
                            [
                                r["scores"][key]
                                for r in warm
                                if r["scores"].get(key) is not None
                            ]
                        )
                    ),
                    6,
                )
                for key in ("Recall@5", "Hit@1", "Hit@5", "MRR", "NDCG@5")
            },
            stages={
                k: median([r["stages"].get(k, 0) for r in warm]) for k in cold["stages"]
            },
        )
    result = dict(
        size=args.size,
        runs=args.repeats,
        peak_MiB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        questions_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
        report=report,
        corpus_sha256=hashlib.sha256(
            b"".join(f.read_bytes() for f in sorted(sources.iterdir()))
        ).hexdigest(),
    )
    for suffix, value in [("report", result), ("queries", records), ("trace", trace)]:
        (folder / f"{args.label}-{suffix}.json").write_text(
            json.dumps(value, indent=2) + "\n"
        )
    print(
        args.size,
        args.label,
        result["peak_MiB"],
        [(mode, r["quality"]["Recall@5"], r["median"]) for mode, r in report.items()],
        flush=True,
    )


if __name__ == "__main__":
    main()
