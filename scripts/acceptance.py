"""Live end-to-end QA on one public fictional study, never on the workspace library."""

import argparse
import json
import os
import re
import statistics
import tempfile
import time
from pathlib import Path

from fastapi.testclient import TestClient

BASE = Path(__file__).resolve().parents[1] / "evaluation"
FIXTURE = BASE / "acceptance"
PAPER = FIXTURE / "Handbook.md"


def assess(case, item, lines):
    body = item["answer"]
    ids = re.findall(r"\[(S\d+)\]", body)
    prose = re.sub(r"\[S\d+\]", "", body)
    sources = item["sources"]
    valid = {}
    for key in ids:
        r = sources.get(key)
        if not r or r["filename"] != PAPER.name:
            continue
        start = r["line"] - 1
        content = lines[start : start + len(r["body"].splitlines())]
        if content == r["body"].splitlines():
            valid[key] = list(range(start + 1, start + len(content) + 1))
    cited = {n for ns in valid.values() for n in ns}
    missing = [
        pattern for pattern in case["expected"] if not re.search(pattern, prose, re.I)
    ]
    words = len(prose.split())
    passed = (
        bool(ids)
        and len(valid) == len(set(ids))
        and not missing
        and set(case["lines"]) <= cited
        and item["status"] == "answered"
    )
    if case["id"] == 3:
        passed = passed and 180 <= words <= 220
    if not case["lines"]:
        passed = (
            item["status"] == "insufficient"
            and not ids
            and not item["details"]["generation_warning"]
        )
    return dict(
        status=item["status"],
        passed=passed,
        answer=body,
        source_lines=valid,
        words=words,
        missing=missing,
        references=len(ids),
        valid=sum(k in valid for k in ids),
        calls=item["details"]["generation"]["model_calls"],
        warning=item["details"]["generation_warning"],
    )


def run():
    from app.config import cfg
    from app.main import app

    cases = [
        json.loads(s) for s in (FIXTURE / "questions.jsonl").read_text().splitlines()
    ]
    lines = PAPER.read_text().splitlines()
    rows = []
    with TestClient(app) as c:
        api = "/api/v1/"
        if cfg.groq_model not in c.get(api + "models").json()["groq_models"]:
            raise SystemExit(
                "Enable cloud processing and configure a supported Groq model"
            )
        r = c.post(
            api + "documents/upload", files={"files": (PAPER.name, PAPER.read_bytes())}
        )
        r.raise_for_status()
        job = r.json()[0]
        for _ in range(600):
            info = c.get(api + "jobs/" + job["id"]).json()
            if info["status"] == "ready":
                break
            if info["status"] == "failed":
                raise RuntimeError("Ingestion failed")
            time.sleep(0.2)
        else:
            raise TimeoutError("Ingestion deadline")
        previous = None
        for case in cases:
            spec = dict(
                question=case["question"],
                docs=[job["doc"]],
                provider="groq",
                consent=True,
                mode="rerank",
            )
            if case["id"] == 9:
                spec["conversation"] = previous
            start = time.monotonic()
            response = c.post(api + "chat", json=spec)
            seconds = round(time.monotonic() - start, 3)
            response.raise_for_status()
            item = response.json()
            previous = item["conversation"]
            row = dict(**case, seconds=seconds, **assess(case, item, lines))
            rows.append(row)
            print(
                [
                    a.get("errors")
                    for a in item["details"]["generation"].get("attempts", [])
                ],
                flush=True,
            )
            print(
                case["id"],
                row["status"],
                row["passed"],
                seconds,
                row["words"],
                row["warning"],
                flush=True,
            )
    report = dict(
        model=cfg.groq_model,
        median_s=statistics.median(r["seconds"] for r in rows),
        passed=sum(r["passed"] for r in rows),
        references=sum(r["references"] for r in rows),
        valid=sum(r["valid"] for r in rows),
        results=rows,
    )
    destination = BASE / "results"
    destination.mkdir(exist_ok=True)
    (destination / "answers.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    if report["passed"] != len(rows):
        raise SystemExit(
            "Review the failed content checks in evaluation/results/answers.json"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--send-public-fixture", action="store_true", required=True)
    parser.parse_args()
    with tempfile.TemporaryDirectory() as t:
        os.environ.update(
            DATABASE_URL="sqlite:///" + t + "/eval.db",
            DOCUMENT_DIRECTORY=t + "/docs",
            CHROMA_DIRECTORY=t + "/chroma",
        )
        run()
