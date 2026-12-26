"""Run from backend with PYTHONPATH=. No library access. Only the fixed synthetic sample can be sent."""

import argparse
import asyncio
import json
import re
import statistics
import time

from app.config import cfg
from app.generate import answer
from app.inference import catalog

QUESTIONS = [
    "What is RAG?",
    "What is Retrieval-Augmented Generation?",
    "Explain RAG using a real-world analogy.",
    "Summarise this paper in 200 words.",
    "Explain the methodology of this paper.",
    "What are the major experimental results?",
    "Compare RAG-Sequence and RAG-Token.",
    "What are the limitations of this research?",
    "Explain the mathematical formulation.",
    "What information is missing from this paper?",
]
# Original public test fixture. The experiment and numbers are fictional.
SAMPLE = [
    (
        "Abstract",
        "Retrieval-Augmented Generation (RAG) retrieves relevant passages from an external index before generating an answer. The generator combines the question and evidence to produce text. Like a librarian checking a handbook before responding, the system can consult updated information without changing trained weights.",
    ),
    (
        "Methods",
        "We compare RAG-Sequence and RAG-Token on 100 synthetic questions about a handbook. A dense retriever ranks passages and selects the top three. RAG-Sequence uses one latent passage for the entire answer. RAG-Token can switch the latent passage at each output token. For RAG-Sequence the answer probability is a sum over passages of retrieval probability times the conditional probability of the whole answer. RAG-Token multiplies the per-token sums instead.",
    ),
    (
        "Results and limitations",
        "In this fictional experiment RAG-Sequence answered 72 questions correctly and RAG-Token answered 76 correctly. The baseline without retrieval answered 60 correctly. Both retrieval methods improved accuracy on this test. Limitations include a small synthetic sample, only one handbook and sensitivity to retrieval errors. The paper omits latency, energy consumption and confidence intervals. The results do not establish performance on real questions.",
    ),
]
HITS = [
    dict(name="Public synthetic RAG note", body=b, section=s, page=i, rank=i)
    for i, (s, b) in enumerate(SAMPLE, 1)
]


async def run(provider):
    model = cfg.groq_model if provider == "groq" else cfg.ollama_model
    if provider == "groq" and model not in (await catalog())[0]:
        raise SystemExit("Enable cloud processing and select an available model.")
    rows = []
    for i, q in enumerate(QUESTIONS, 1):
        d = {}
        start = time.monotonic()
        text, links, status, warning, _ = await answer(
            q, HITS, provider, model, {}, mode="conversational", diagnostics=d
        )
        seconds = round(time.monotonic() - start, 3)
        ids = re.findall(r"\[(S\d+)\]", text)
        row = dict(
            index=i,
            provider=provider,
            model=model,
            seconds=seconds,
            status=status,
            timeout="Timeout" in d.get("exception", ""),
            citations=len(ids),
            resolved=sum(k in links for k in ids),
            words=len(text.split()),
            calls=d["model_calls"],
            prompt=d["prompt_tokens"],
            generated=d["generated_tokens"],
            ttft=d["ttft_ms"],
            warning=warning,
            answer=text,
        )
        print(json.dumps(row), flush=True)
        rows.append(row)
    print(
        json.dumps(
            dict(
                complete=sum(r["status"] == "answered" for r in rows),
                partial=sum(r["status"] == "partial" for r in rows),
                timeouts=sum(r["timeout"] for r in rows),
                median_s=statistics.median(r["seconds"] for r in rows),
                **{
                    k: sum(r[k] or 0 for r in rows)
                    for k in ("calls", "prompt", "generated", "resolved", "citations")
                },
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("provider", choices=["ollama", "groq"])
    parser.add_argument("--send-public-sample", action="store_true")
    args = parser.parse_args()
    if args.provider == "groq" and not args.send_public_sample:
        parser.error("Groq requires --send-public-sample")
    asyncio.run(run(args.provider))
