import csv
import hashlib
import io
import json
import math
import os
import platform
import tempfile
import time
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from .config import ROOT, cfg

BASE = ROOT / "evaluation"
MODES = ["bm25", "vector", "hybrid", "rerank"]


class Evidence(BaseModel):
    page: int | None = Field(None, ge=1, exclude_if=lambda value: value is None)
    file: str = ""
    line: int | None = None
    text: str = ""


class Case(BaseModel):
    id: str | int
    split: str
    category: str
    question: str = Field(min_length=1)
    expected: Any
    evidence: list[Evidence]


class Benchmark(BaseModel):
    records: list[Case] = Field(min_length=1, max_length=2000)
    split: str
    mode: Literal["all", "bm25", "vector", "hybrid", "rerank"] = "all"


def matches(e, r):
    if e.file and e.file not in (r["filename"], r.get("name")):
        return False
    if e.page and e.page != r.get("page"):
        return False
    if e.line and not r["line"] <= e.line <= r["line"] + r["body"].count("\n"):
        return False
    if e.text and " ".join(e.text.split()) not in " ".join(r["body"].split()):
        return False
    return bool(e.file or e.line or e.text)


def score(evidence, hits):
    # Credit each labelled fact once, even with overlapping windows.
    labels = list({(x.file, x.page, x.line, x.text): x for x in evidence}.values())
    if not labels:
        return {}
    first = next(
        (rank for rank, r in enumerate(hits, 1) if any(matches(e, r) for e in labels)),
        None,
    )
    seen = set()
    gains = []
    for r in hits[:5]:
        match = {i for i, e in enumerate(labels) if matches(e, r)}
        gains.append(int(bool(match - seen)))
        seen.update(match)
    ranks = [i for i, g in enumerate(gains, 1) if g]

    def dcg(rs):
        return sum(1 / math.log2(1 + i) for i in rs)

    return {
        "Hit@1": int(1 in ranks),
        "Hit@5": int(bool(ranks)),
        "Recall@5": len(seen) / len(labels),
        "Precision@5": len(ranks) / 5,
        "MRR": 1 / first if first else 0,
        "MRR@5": 1 / ranks[0] if ranks else 0,
        "NDCG@5": dcg(ranks) / dcg(range(1, min(5, len(labels)) + 1))
        if len(labels) == 1
        else None,
    }


def ratio(a, b):
    return a / b if b else None


def faithfulness(rows, review, paper):
    """Aggregate paragraph judgments only for the exact reviewed answers and source."""
    if hashlib.sha256(paper).hexdigest() != review["paper_sha256"]:
        raise ValueError("Review does not match the paper")
    decisions = []
    for row, grade in zip(rows, review["judgments"], strict=True):
        body = row["answer"]
        if (
            grade["id"] != row["id"]
            or grade["answer_sha256"] != hashlib.sha256(body.encode()).hexdigest()
        ):
            raise ValueError("Review does not match the answer")
        labels = grade["supported"]
        if any(type(x) is not bool for x in labels):
            raise ValueError("Expected boolean judgments")
        decisions.extend(labels)
    return ratio(sum(decisions), len(decisions))


def generation_scores(rows):
    refused = [r for r in rows if r["status"] == "insufficient"]
    unknown = [r for r in rows if not r["evidence"]]
    correct = sum(not r["evidence"] for r in refused)
    total = sum(r["claims"] for r in rows)
    return {
        "abstention precision": ratio(correct, len(refused)),
        "abstention recall": ratio(correct, len(unknown)),
        "citation validity": ratio(
            sum(r["valid"] for r in rows), sum(r["references"] for r in rows)
        ),
        "citation coverage": ratio(sum(r["covered"] for r in rows), total),
    }


def digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def benchmark(spec, generate=False, *, papers=False):
    import numpy as np

    from .db import lock, transaction, tuning, uid
    from .retrieve import active, search

    cases = [r for r in spec.records if r.split == spec.split]
    if not cases or len({r.id for r in cases}) != len(cases):
        raise ValueError("Select a nonempty split with unique IDs")
    rows = []
    with lock:
        docs = active([], [])
        if not docs:
            raise ValueError("Index the source documents first")
        meta = dict(
            id=uid(),
            created=datetime.now(UTC).isoformat(),
            dataset=digest([c.model_dump() for c in cases]),
            split=spec.split,
            count=len(cases),
            corpus=digest(sorted((r["filename"], r["hash"]) for r in docs)),
            config=tuning(),
            embedding=cfg.signature,
            reranker=cfg.reranker_model + "@" + cfg.reranker_revision,
            hardware=[platform.platform(), platform.machine(), os.cpu_count()],
            summary={},
            generation=cfg.ollama_model if generate else None,
        )
        for mode in MODES if spec.mode == "all" else [spec.mode]:
            group = []
            for c in cases:
                start = time.perf_counter()
                output = search(
                    c.question,
                    mode,
                    limit=max(5, cfg.vector_top_k, cfg.bm25_top_k, cfg.rerank_top_k),
                    strict=True,
                )
                hits = output["hits"][:5]
                ms = (time.perf_counter() - start) * 1000
                scores = score(c.evidence, output["hits"])
                if papers and scores:
                    scores["Context coverage"] = score(
                        c.evidence, hits[: cfg.final_context_k]
                    )["Recall@5"]
                row = dict(
                    **c.model_dump(),
                    mode=mode,
                    ms=round(ms, 2),
                    scores=scores,
                    passages=[
                        dict(
                            file=r["filename"],
                            line=r["line"],
                            **(
                                dict(page=r["page"], position=r["position"])
                                if papers
                                else {"body": r["body"]}
                            ),
                        )
                        for r in hits
                    ],
                    failed="Incomplete retrieval"
                    if scores.get("Recall@5", 1) < 1
                    else "",
                )
                if generate:
                    import asyncio

                    from .generate import answer

                    audit = []
                    diag = {}
                    started = time.perf_counter()
                    body, links, status, warning, _ = asyncio.run(
                        answer(
                            c.question,
                            hits[: cfg.final_context_k] if papers else hits,
                            "ollama",
                            cfg.ollama_model,
                            {},
                            audit,
                            mode="strict",
                            diagnostics=diag,
                        )
                    )
                    if papers:
                        row.update(
                            generation_ms=round(
                                (time.perf_counter() - started) * 1000, 2
                            ),
                            warning=warning,
                            provider_error=diag.get("exception")
                            if diag.get("failure_stage")
                            in ("model discovery", "generation", "correction")
                            else None,
                            completion_attempts=diag["model_calls"],
                            prompt_tokens=diag["prompt_tokens"],
                            generated_tokens=diag["generated_tokens"],
                            citations={
                                k: [r["filename"], r["page"], r["position"]]
                                for k, r in links.items()
                            }
                            if status in ("answered", "partial")
                            else {},
                        )
                        print(c.id, status, row["generation_ms"], flush=True)
                        if status == "unavailable":
                            row["failed"] = warning or "unavailable"
                    elif (
                        warning
                        and status in ("insufficient", "partial")
                        and warning.startswith("Citation")
                    ):
                        row["failed"] = warning
                    elif warning:
                        raise RuntimeError(warning)
                    row.update(
                        answer=body,
                        status=status,
                        attempts=audit,
                        **{
                            key: sum(a[key] for a in audit)
                            for key in ("claims", "references", "valid", "covered")
                        },
                    )
                    if status != "unavailable" and (status == "insufficient") != (
                        not c.evidence
                    ):
                        row["failed"] = "Abstention error"
                group.append(row)
            rows.extend(group)
            summary = {}
            for key in sorted({k for r in group for k in r["scores"]}):
                values = [
                    r["scores"][key] for r in group if r["scores"].get(key) is not None
                ]
                summary[key] = round(float(np.mean(values)), 5) if values else None
            for percentile in [50, 95]:
                summary[f"p{percentile} ms"] = round(
                    float(np.percentile([r["ms"] for r in group], percentile)), 2
                )
            summary.update(generation_scores(group if generate else []))
            if papers and generate:
                summary.update(
                    provider_errors=sum(bool(r["provider_error"]) for r in group),
                    unavailable=sum(r["status"] == "unavailable" for r in group),
                    correctness=None,
                    completeness=None,
                    claim_faithfulness=None,
                )
                for field in (
                    "completion_attempts",
                    "prompt_tokens",
                    "generated_tokens",
                ):
                    summary[field] = (
                        sum(r[field] for r in group)
                        if all(r[field] is not None for r in group)
                        else None
                    )
                for percentile in (50, 95):
                    summary[f"generation p{percentile} ms"] = round(
                        float(
                            np.percentile(
                                [r["generation_ms"] for r in group], percentile
                            )
                        ),
                        2,
                    )
            meta["summary"][mode] = summary
        with transaction() as run:
            run(
                "insert into runs(id,metadata) values(:i,:m)",
                i=meta["id"],
                m=json.dumps(meta),
            )
            for row in rows:
                run(
                    "insert into results values(:i,:r)", i=meta["id"], r=json.dumps(row)
                )
    return export(meta, rows)


def export(meta, rows):
    buf = io.StringIO()
    writer = csv.writer(buf)
    keys = sorted({k for r in rows for k in r["scores"]})
    writer.writerow(["id", "mode", "question", "ms", "failure", *keys])
    for r in rows:
        writer.writerow(
            [
                (
                    "'" + v
                    if isinstance(v, str) and v.startswith(("=", "+", "-", "@"))
                    else v
                )
                for v in [
                    r["id"],
                    r["mode"],
                    r["question"],
                    r["ms"],
                    r["failed"],
                    *(r["scores"].get(k) for k in keys),
                ]
            ]
        )
    return dict(**meta, results=rows, csv=buf.getvalue())


def previous():
    from .db import query

    return [
        export(
            json.loads(r["metadata"]),
            [
                json.loads(x["data"])
                for x in query("select data from results where run=:i", i=r["id"])
            ],
        )
        for r in query("select * from runs order by rowid desc")
    ]


def verify_sources(cases, source_dir):
    files = {
        p.name: p.read_text().splitlines() for p in source_dir.iterdir() if p.is_file()
    }
    for case in cases:
        if bool(case.evidence) != (case.expected is not None):
            raise ValueError(f"Missing expected answer or reference for {case.id}")
        for e in case.evidence:
            lines = files.get(e.file, [])
            if (
                not e.text
                or not e.line
                or not 1 <= e.line <= len(lines)
                or e.text not in lines[e.line - 1]
            ):
                raise ValueError(
                    f"Invalid reference for {case.id} in {e.file} at {e.line}"
                )


def paper_files(folder, download=False):
    from urllib.request import urlopen

    manifest = json.loads((BASE / "real-papers/manifest.json").read_text())
    for name, entry in manifest.items():
        file = folder / name
        if not file.exists() and download:
            folder.mkdir(exist_ok=True, parents=True)
            with urlopen(entry["url"], timeout=60) as response:
                data = response.read(25_000_001)
            if hashlib.sha256(data).hexdigest() != entry["sha256"]:
                raise ValueError(f"Unexpected PDF bytes for {name}")
            with file.open("xb") as dest:
                dest.write(data)
        if (
            not file.exists()
            or hashlib.sha256(file.read_bytes()).hexdigest() != entry["sha256"]
        ):
            raise ValueError(
                f"Missing or mismatched {file}. Check manifest version and hash."
            )
        yield file


def verify_papers(cases, rows):
    for case in cases:
        if bool(case.evidence) != (case.expected is not None):
            raise ValueError(f"Incomplete label {case.id}")
        for e in case.evidence:
            if (
                not e.file
                or not e.page
                or not e.text
                or not any(matches(e, r) for r in rows)
            ):
                raise ValueError(
                    f"Invalid indexed PDF reference for {case.id} page {e.page}: {e.text}"
                )


def main():
    import sys
    from pathlib import Path

    papers = "--papers" in sys.argv
    if papers and ("--snapshot" in sys.argv or "--check" in sys.argv):
        raise SystemExit("Synthetic baseline flags cannot be used with --papers")
    generating = "--generate" in sys.argv

    with tempfile.TemporaryDirectory() as tmp:
        cfg.database_url = "sqlite:///" + tmp + "/eval.db"
        cfg.document_directory = ROOT / tmp / "docs"
        cfg.chroma_directory = ROOT / tmp / "chroma"
        from .db import init, one, query
        from .library import process, queue

        init()
        files = (
            paper_files(
                Path(os.getenv("PAPER_DIR", ROOT / ".cache/papers")),
                "--download" in sys.argv,
            )
            if papers
            else sorted((BASE / "sources").iterdir())
        )
        for file in files:
            queue(file.name, file.read_bytes())
            process(one("select * from jobs where status='queued'"))
        if query("select * from documents where status!='ready'"):
            raise RuntimeError("Indexing failed. Run make models")
        spec = Benchmark(
            records=[
                Case.model_validate_json(line)
                for line in (
                    BASE
                    / (
                        "real-papers/questions.jsonl"
                        if papers
                        else "datasets/starter.jsonl"
                    )
                )
                .read_text()
                .splitlines()
            ],
            split=os.getenv("SPLIT", "dev"),
            mode=os.getenv("MODE", "rerank" if papers and generating else "all"),
        )
        if papers:
            from .retrieve import corpus

            verify_papers(spec.records, list(corpus([], []).values()))
        else:
            verify_sources(spec.records, BASE / "sources")
        result = benchmark(spec, generating, papers=papers)
        for directory in ["results", "reports"]:
            (BASE / directory).mkdir(exist_ok=True)
        snapshot = "--snapshot" in sys.argv
        folder = BASE / "benchmarks" if snapshot else BASE / "results"
        folder.mkdir(exist_ok=True)
        path = folder / (spec.split if snapshot else "results")
        if papers:
            if spec.split not in ("dev", "heldout"):
                raise ValueError("Unknown split")
            # Keep reviewed records immutable when someone reproduces the run.
            directory = BASE / "results/real-papers"
            directory.mkdir(exist_ok=True)
            path = directory / (("local-" if generating else "retrieval-") + spec.split)
        path.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
        path.with_suffix(".csv").write_text(result["csv"])
        report = (
            "# LUMEN benchmark\n\n"
            + result["created"]
            + " · "
            + spec.split
            + " · "
            + str(result["count"])
            + " questions\n\nNull metrics lack observations. Review claim meaning manually.\n\n"
        )
        for mode, scores in result["summary"].items():
            report += (
                "## "
                + mode
                + "\n\n"
                + "".join(f"- {k} {v}\n" for k, v in scores.items())
                + "\n"
            )
        report += "## Misses\n\n" + "".join(
            f"- {r['mode']} {r['question']} ({r['failed']})\n"
            for r in result["results"]
            if r["failed"]
        )
        (
            path.with_suffix(".md")
            if snapshot or papers
            else BASE / "reports/benchmark_report.md"
        ).write_text(report)
        print(report)
        if "--check" in sys.argv:
            baseline = json.loads((BASE / "baseline.json").read_text())
            for k, v in baseline.items():
                if k != "summary" and result[k] != v:
                    raise SystemExit("Baseline mismatch " + k)
            for mode, metrics in baseline["summary"].items():
                for metric, value in metrics.items():
                    if result["summary"][mode][metric] < value - float(
                        os.getenv("REGRESSION_THRESHOLD", "0.05")
                    ):
                        raise SystemExit(mode + " regression " + metric)


if __name__ == "__main__":
    main()
