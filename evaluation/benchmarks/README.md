# LUMEN final review

These are local observations on two separate fixtures. The retrieval benchmark includes ten documents. The answer test uses one original fictional study. The accuracy counts in that study are invented fixture content, separate from the measurements below.

## Retrieval

Sixteen curated [questions and references](../datasets/starter.jsonl) cover exact identifiers, paraphrases, numeric facts, conflicts, tables, multi-source answers, prompt injection and missing evidence. The runner verified every labelled file, line and text against [the source files](../sources/). Both splits have seven answerable questions and one unanswerable question. Only answerable cases contribute to retrieval quality. Latencies include all eight cases in each split.

| Split | Method | Hit Rate@5 | Recall@5 | MRR | Median ms | p95 ms |
|---|---|---:|---:|---:|---:|---:|
| Development | BM25 | .85714 | .85714 | .85714 | 1.10 | 2.87 |
| Development | Vector | 1 | 1 | 1 | 9.61 | 10.98 |
| Development | Hybrid | 1 | 1 | 1 | 10.00 | 17.84 |
| Development | Reranked hybrid | 1 | 1 | 1 | 49.45 | 80.05 |
| Held out | BM25 | 1 | 1 | 1 | 1.12 | 2.25 |
| Held out | Vector | 1 | 1 | 1 | 10.16 | 12.20 |
| Held out | Hybrid | 1 | 1 | 1 | 10.21 | 15.55 |
| Held out | Reranked hybrid | 1 | 1 | 1 | 54.05 | 73.02 |

BM25 missed the paraphrase about refrigerating samples. The reranker added latency with no measured gain on this small corpus. MRR uses the first relevant result in the returned candidate ranking. MRR@5 truncates at five. The [development JSON](dev.json) and [held-out JSON](heldout.json) include run parameters, timings, scores and the first five passages. Generation metrics are null in those two retrieval-only runs.

## Live answer checks

The [test script](../../scripts/acceptance.py) uploaded [Handbook.md](../acceptance/Handbook.md) in an isolated workspace. Nine independent prompts and one source follow-up used the chat API with Groq openai/gpt-oss-120b, Conversational RAG and reranking. The summary used all six sections. The source request reused the previous answer's saved references. [All ten replies](answers.json) include latency, status, reference lines, word counts and missing terms.

| Question | Seconds | Completion POST attempts | Observed response |
|---|---:|---:|---|
| RAG definition | 1.546 | 1 | Defined retrieval and generation |
| Methodology | 1.460 | 1 | Covered question count, reviewers, passages and methods |
| 200-word summary | 3.480 | 2 | 209 words and six source links |
| Mathematical concepts | 1.353 | 1 | Explained cosine similarity and reciprocal rank fusion |
| Experimental results | 1.692 | 1 | Reproduced the three correct-answer counts |
| Limitations | 1.696 | 1 | Identified scope and unmeasured outcomes |
| Compare approaches | 8.445 | 2 | Compared exact matching and semantic retrieval with their results |
| Architecture | 8.426 | 2 | Explained the two components and updating the index |
| Cite the preceding answer | .008 | 0 | Reused the architecture reference at line 3 |
| Missing grant ID | 8.880 | 2 | Abstained without a fabricated identifier or citation |

All ten passed the [expected-content checks](../acceptance/questions.jsonl). The median request duration including retrieval and persistence was 1.694 seconds. Completion attempts include transport retries. The summary needed one validation correction. A source-only request needs no inference. The benchmark accepts a requested 200 words within 10% using whitespace counts excluding citation markers. Earlier runs included a 166-word summary, a failed citation warning on a refusal and a comparison citing only the results section. The recorded run followed corrections to those issues. Offline regression tests replay the returned text against its original passages. Model sampling, provider limits and hardware load can change results.

**Citation validity** was 16/16. Every inline marker resolved to a stored passage with the correct filename, start line and exact text. This measures linkage.

**Faithfulness** was 14/15 cited prose paragraphs (93.3%) in an assistant review of the saved answers against the passages cited in each answer. The unit is a paragraph. All factual details must be supported. The methodology reply added “independently” to the reviewers' work, which the study does not establish. The source listing and abstention contain no substantive study claims and are excluded. [Review decisions](review.json) are bound to the paper and answer hashes. This is a single review, without independent human adjudication. New generations need fresh review.

## Reproduction

From backend with the project dependencies and retrieval models installed, run

```bash
.venv/bin/python -m app.evaluate --check --snapshot
SPLIT=heldout .venv/bin/python -m app.evaluate --snapshot
PYTHONPATH=. CLOUD_PROCESSING_ENABLED=true .venv/bin/python ../scripts/acceptance.py --send-public-fixture
```

The first two commands refresh the retrieval snapshots. The last sends only the bundled public paper and prompts to Groq and writes evaluation/results/answers.json separately from the reviewed snapshot. It needs GROQ_API_KEY in backend/.env. CI runs the retrieval checks and offline tests without provider credentials.

## Local verification

The backend suite passed 96 tests. Ruff, TypeScript, Vite and both retrieval runs passed. The ordinary browser launcher encountered an existing LUMEN process. Chrome passed in a disposable copy using ports 15173 and 18000, including a process restart and a fresh vector query on the persisted index. One Starlette TestClient deprecation warning remains. Hosted GitHub Actions was not run locally.
