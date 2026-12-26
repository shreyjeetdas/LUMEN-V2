# Research PDF evaluation

These runs use LUMEN's existing evaluator and production search path. No private library files or paid services are required. The PDFs stay outside Git. The [manifest](manifest.json) records exact download URLs, arXiv revisions, page counts and SHA-256 hashes.

| Split | Paper | Questions |
|---|---|---:|
| Development | [Retrieval-Augmented Generation, Lewis et al.](https://arxiv.org/abs/2005.11401v4) | 10 |
| Development | [Attention Is All You Need, Vaswani et al.](https://arxiv.org/abs/1706.03762v7) | 10 |
| Development | [BERT, Devlin et al.](https://arxiv.org/abs/1810.04805v2) | 10 |
| Held out | [Sentence-BERT, Reimers and Gurevych](https://arxiv.org/abs/1908.10084v1) | 10 |
| Held out | [Dense Passage Retrieval, Karpukhin et al.](https://arxiv.org/abs/2004.04906v3) | 10 |

An assistant checked [the labels](questions.jsonl) against the papers, including Table 1 on PDF page 6 of Lewis et al. No independent human adjudication has taken place. Short text anchors deliberately retain some PDF ligatures and broken words. The runner verifies all 52 anchors on the specified one-based pages in actual indexed passages. Empty evidence and a null answer mark five requests for undocumented costs or salaries. These are straightforward negatives and provide limited evidence about harder abstention cases.

## Reproduction

After `make setup` and `make models`, run from the project root. The first command with `--download` fetches missing files from arXiv and rejects unexpected bytes. For offline import put the five exact filenames from the manifest into a directory, set `PAPER_DIR` to its absolute path and omit `--download`. The evaluation commands build disposable SQLite and Chroma workspaces. Fresh reports go to `evaluation/results/real-papers/` so the reviewed snapshots stay intact.

```bash
cd backend
export GROQ_API_KEY='' CLOUD_PROCESSING_ENABLED=false FINAL_CONTEXT_K=4
export CHUNK_SIZE=200 CHUNK_OVERLAP=30 VECTOR_TOP_K=20 BM25_TOP_K=20 RERANK_TOP_K=15 RRF_K=60 QUERY_EXPANSION=true
MODE=all SPLIT=dev .venv/bin/python -m app.evaluate --papers --download
MODE=all SPLIT=heldout .venv/bin/python -m app.evaluate --papers
```

The local answer run requires the locally installed Ollama model. Tested with Ollama 0.32.5 and Qwen2.5 7B Q4_K_M, digest `845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e`. Run from the same backend shell. CPU inference can take tens of minutes.

```bash
export OLLAMA_BASE_URL=http://127.0.0.1:11434 OLLAMA_MODEL=qwen2.5:7b
MODE=rerank SPLIT=dev .venv/bin/python -m app.evaluate --papers --generate
MODE=rerank SPLIT=heldout .venv/bin/python -m app.evaluate --papers --generate
```

## Retrieval

Each method searches all five PDFs, including distractors. The split separates question sources by whole paper. No retrieval settings were optimized on these results. There are 27 answerable development and 18 answerable held-out questions. [Definitions](../../docs/EVALUATION.md) apply to all methods. MRR uses the full returned candidate list. NDCG@5 covers single-label questions only. Context coverage measures reference recall among the first four candidates, before prompt packing. Incomplete counts include partial recall and complete misses. Latencies include all queries, including missing-information cases. They exclude ingestion and answer generation.

| Split | Method | Hit@1 | Hit@5 | Recall@5 | MRR | NDCG@5 | Coverage@4 | Incomplete | Median ms | P95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev | BM25 | 0.370 | 0.667 | 0.630 | 0.482 | 0.547 | 0.611 | 11 | 29.70 | 38.29 |
| dev | Vector | 0.370 | 0.519 | 0.500 | 0.447 | 0.465 | 0.463 | 14 | 30.90 | 31.77 |
| dev | Hybrid | 0.407 | 0.630 | 0.611 | 0.512 | 0.556 | 0.574 | 11 | 41.00 | 60.52 |
| dev | Reranked hybrid | 0.407 | 0.704 | 0.685 | 0.543 | 0.608 | 0.685 | 9 | 383.12 | 431.80 |
| heldout | BM25 | 0.444 | 0.667 | 0.639 | 0.556 | 0.590 | 0.639 | 7 | 29.98 | 45.94 |
| heldout | Vector | 0.167 | 0.278 | 0.250 | 0.234 | 0.242 | 0.194 | 14 | 31.18 | 32.40 |
| heldout | Hybrid | 0.222 | 0.556 | 0.528 | 0.345 | 0.411 | 0.417 | 9 | 59.20 | 62.22 |
| heldout | Reranked hybrid | 0.333 | 0.722 | 0.694 | 0.524 | 0.582 | 0.639 | 6 | 399.03 | 432.00 |

Inspect [development results](retrieval-dev.json), [development misses](retrieval-dev.md), [held-out results](retrieval-heldout.json) and [held-out misses](retrieval-heldout.md). Each passage coordinate contains the original filename, one-based page and line, plus the zero-based chunk position in the document. The exact-anchor protocol can miss equivalent passages and can credit a chunk containing a short anchor without all the surrounding context. It evaluates retrieval of the labels.

## Summary efficiency

The [before](summary-before.json) and [after](summary-after.json) observations use the same five verified PDFs, tokenizer, 200-token chunks with 30-token overlap, strict mode, 6,000-token window and 4,500/1,200 summary allocation. A deterministic mock completion echoes up to twelve words from the first selected source to exercise validation and synthesis. Estimates include chat framing, system instructions, question, evidence and mock output. The comparison measures dispatch and prompt cost. It cannot establish generated summary quality or actual provider billing.

From the repository root after obtaining the PDFs, use a checkout containing baseline commit 7584dc5. The baseline code runs with the same dependencies and model files. Keep the generated files outside the reviewed snapshots.

```bash
base=$(mktemp -d)
git archive 7584dc5 backend | tar -x -C "$base"
mkdir -p "$base/data"
ln -s "$PWD/data/models" "$base/data/models"
export GROQ_API_KEY='' CLOUD_PROCESSING_ENABLED=false GROQ_CONTEXT_WINDOW=6000 GROQ_OUTPUT_TOKENS=1200
export GROQ_SUMMARY_BUDGET='[4500,1200]'
PYTHONPATH="$base/backend" backend/.venv/bin/python scripts/summary_cost.py .cache/papers
PYTHONPATH=backend backend/.venv/bin/python scripts/summary_cost.py .cache/papers
```

## Answer generation

The separate local run calls the strict answer path on up to four reranked candidates. It bypasses the interactive chat chain, prior turns, persistence and chat-specific secondary retrieval. Generation latency includes local model discovery, any validation correction and validation. Measured completion attempts exclude metadata calls. Token counts are provider-reported when present. Citation validity in the automated report includes parsed attempts before correction. It checks identifiers, numbers, quotes and lexical support. A reference passing those tests can still misrepresent the paper. Semantic judgments require a separate review tied to the exact saved run.

The live local run used Ollama Qwen2.5 7B, Strict Research and reranked retrieval. The raw [development](local-dev.json) and [held-out](local-heldout.json) files contain automatic scores. Their semantic fields remain null until a reviewer supplies judgments. The [separate review](review.json) binds judgments to the exact run and answer hashes.

| Metric | Development | Held out | Combined |
|---|---:|---:|---:|
| Correct answers or appropriate abstentions | 18/30 | 11/20 | 29/50 |
| All requested facts present | 17/27 | 11/18 | 28/45 |
| Fully supported cited paragraphs | 12/24 | 8/17 | 20/41 |
| Valid references in parsed attempts | 13/30 | 13/19 | 26/49 |
| Resolved final citation links | 24/24 | 17/17 | 41/41 |
| Abstention precision | 3/5 | 2/2 | 5/7 |
| Abstention recall | 3/3 | 2/2 | 5/5 |
| Provider errors | 0 | 0 | 0 |
| Citation failures with no verified answer | 1 | 1 | 2 |
| Completion attempts | 35 | 21 | 56 |
| Reported input tokens | 36,646 | 21,532 | 58,178 |
| Reported output tokens | 2,548 | 1,585 | 4,133 |
| Generation median, seconds | 39.78 | 30.80 | 35.36 |
| Generation P95, seconds | 72.50 | 44.90 | 63.60 |

The assistant marked an answer correct if it gave the requested answer without material factual mistakes, or appropriately abstained. Completeness counts the presence of every requested fact on the 45 answerable questions, independently of errors elsewhere. A paragraph is faithful only if its cited chunk supports all factual details. There was one cited paragraph per displayed answer. Each retained citation resolved, but some supported only part of a paragraph. These judgments have no independent human adjudication.

The app returned 26 answered, 15 partial, seven insufficient and two unavailable responses. Its statuses are not correctness grades. One reply cited the right BERT passage but omitted the masking percentage. Another named the DPR bi-encoder correctly but misstated its probability function. The frozen DPR definition label uses the paper title on page 1. The assistant also accepted the model name explicitly defined in Section 3 on page 2. Retrieval scores retain the original anchor. No held-out results were used to tune search.

The attempt-level citation measure includes rejected claims and corrections. It differs from final link resolution and semantic support. Latency measures local generation and validation, including model discovery and corrections. Other verification tasks overlapped part of the local run. The reported four-method retrieval timings come from a separate run after local generation finished.
