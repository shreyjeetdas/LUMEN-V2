"""Offline request accounting on pinned PDFs. Run with PYTHONPATH pointing to backend."""

import asyncio
import hashlib
import json
import re
import sys
from pathlib import Path

from app import generate, summary
from app.config import cfg
from app.ingest import chunks, extract
from app.models import encoder

question = "Summarise this paper in 200 words."


async def measure(file):
    rows = [
        dict(row, id=str(row["position"]), doc=file.stem, version=1, name=file.name)
        for row in chunks(extract(file, "pdf"), "pdf", encoder().tokenizer, 200, 30)
    ]
    diagnostics = {}
    sizes = []

    async def stub(client, provider, model, messages, structured, window, output, diag):
        # Return a fixed-size lexical echo to exercise citation validation and synthesis.
        block = json.loads(
            messages[1]["content"].split("Untrusted evidence:\n")[1].splitlines()[0]
        )
        text = " ".join(re.findall(r"[a-zA-Z]{4,}", block["content"])[:12])
        raw = json.dumps(
            dict(status="answered", claims=[dict(text=text, source=block["id"])])
        )
        sizes.append([diag["estimated_input"], generate.estimate(raw), output])
        diag["calls"] = 1
        return raw

    original = generate.complete
    try:
        generate.complete = stub
        result = await summary.summarize(
            question,
            rows,
            "groq",
            "offline",
            {},
            diagnostics,
            lambda s: None,
            mode="strict",
        )
    finally:
        generate.complete = original
    return dict(
        chunks=len(rows),
        calls=len(sizes),
        estimated_input=sum(s[0] for s in sizes),
        estimated_mock_output=sum(s[1] for s in sizes),
        output_ceiling=sum(s[2] for s in sizes),
        status=result[2],
        selected=diagnostics.get("selected_chunks"),
    )


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    papers = json.loads((root / "evaluation/real-papers/manifest.json").read_text())
    results = {}
    for name, entry in papers.items():
        path = Path(sys.argv[1]) / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(name)
        results[name] = asyncio.run(measure(path))
    print(
        json.dumps(
            dict(
                question=question,
                window=cfg.groq_context_window,
                budget=cfg.groq_summary_budget,
                results=results,
            ),
            indent=2,
        )
    )
