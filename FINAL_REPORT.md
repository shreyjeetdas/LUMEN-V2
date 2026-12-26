# LUMEN final reliability review

## 1. Baseline

Started from a clean `7584dc5`. In a disposable Git archive, Ruff, 118 backend tests, TypeScript, the production build and the synthetic development regression passed. The tests took 8.46 s. The historical [96-test review](evaluation/benchmarks/README.md) and its Groq results belong to a previous synthetic run. Neither the historical benchmark directory nor `baseline.json` was changed.

The baseline already had Groq pacing, a countdown, failure categories, separate answer modes, original-source validation, a summary cache and a bounded hierarchy. A rewrite would have duplicated these features.

## 2. Defects observed

- Long documents used the same multi-pass route for a short overview and a comprehensive synthesis. The baseline made five simulated completions for each of five ordinary 200-word requests.
- A request such as “Explain this paper in detail step by step” entered summarisation. The literal noun “summary” could miss that route.
- Retrieval-only chat left all useful text in the source drawer. A provider failure could retain useful candidates without an immediately readable excerpt or an excerpt-specific source follow-up.
- The starter evaluator assumed text files and line references. PDF page identity was missing. Synthetic scores overstated performance on the five-paper task.

## 3. Changes

Short overviews use the whole document when possible. Otherwise deterministic section and position sampling favours the abstract, methods, evaluation, limitations and conclusion. Selection suppresses recognized bibliographies, duplicates and heavily overlapping tails. It makes no model call. Original IDs remain available to the validator. A coverage warning and selected/total passage counts accompany sampled summaries, including cache hits. Longer requests retain the bounded path, with planned calls and token budgets recorded before dispatch. Validation repairs can add a call. Pacing and cancellation remain active.

The existing chat UI now displays a short verbatim source excerpt separately from generated Markdown when there is enough lexical overlap. The evidence remains available if no excerpt matches. The status and actual technical warning survive. A source follow-up resolves the excerpt within the saved scope. The optional `make demo` workspace uses the ten bundled fictional documents with Groq disabled.

The existing evaluator now handles pinned public PDFs, page-aware labels, top-four context coverage, local generator timing, token usage and attempts. New paper runs default to an ignored results directory. The reviewed reports include passage coordinates instead of redistributing PDFs.

## 4. Files

- Runtime changes in `backend/app/{summary,intent,generate,main,evaluate}.py` and `frontend/src/Answer.tsx`.
- Tests in `backend/tests/{test_release,test_live,test_inference,test_groq_budget}.py` and `scripts/browser.py`. Existing hierarchy assertions now run on explicitly comprehensive prompts. New tests exercise ordinary summaries.
- Packaging and demonstration in `Makefile`, `scripts/demo.sh`, `Dockerfile`, `.dockerignore`, `backend/docker_app.py` and `.gitignore`.
- Evidence and instructions in `evaluation/real-papers/`, `scripts/summary_cost.py`, `README.md`, `docs/EVALUATION.md`, `docs/INFERENCE.md` and this report. The original setup, start scripts and CI workflow already cover the native build and regression path.

## 5. Verification

Final verification passed Ruff, 127 backend tests in 9.19 seconds, TypeScript, Vite production build in 3.16 seconds and both synthetic splits. One upstream Starlette TestClient deprecation warning remains. The offline tests include replay of the historical fixture and consistency checks for the local paper review. No environment files, user databases, private documents, model weights or dependency directories appeared in the Git candidate list. A pattern check found no matching credentials in the candidate files. Nothing was committed or pushed.

A fresh checkout installed locked Python and npm packages from local caches. The sandbox initially denied the esbuild subprocess. Repeating the installation with local subprocess execution allowed passed. The pinned retrieval models were available locally. Initial browser testing on alternate ports hit the origin guard. Matching the disposable checkout’s permitted origins to ports 15173 and 18000 fixed the test setup. The application retains the original loopback allowlist.

Chrome exercised all seven pages, including an empty library, import, duplicate detection, chat, excerpt, source drawer, preferences, evaluation and vector retrieval after process restart. A separate provider-free launch indexed ten samples. OR-492 returned the exact 47 kPa statement, a question about cold samples retrieved `lab.txt`, and HTTP 429 returned a quota excerpt. Each made zero completion calls. Tests cover factual answers, comparisons, short and comprehensive summaries, source follow-ups, missing evidence, timeout, citation failure and mocked cooldowns. No live Groq request was made.

The optional container entry point served the built frontend, readiness and a same-origin chat request in an isolated FastAPI test. Docker and its daemon were absent. Image build and container startup remain unverified. Hosted GitHub Actions was not run. The existing workflow checks locked installation, models, tests, build, development regression and held-out retrieval.

## 6. Retrieval results

Synthetic rerun at the stored five-candidate setting gave development Recall@5 of 0.857 for BM25 and 1.000 for vector, hybrid and reranked hybrid. All four achieved 1.000 on seven answerable held-out fixture questions. Missing-information cases were excluded from quality averages.

The [research run](evaluation/real-papers/README.md) covers 74 PDF pages, 450 chunks, 50 questions and 52 verified positive anchors. Development questions cover RAG, Attention and BERT. Held-out questions cover Sentence-BERT and DPR. The entire five-paper corpus was available to each query. There are 27 and 18 positive cases respectively. Five missing-information cases count toward latency only. Each PDF was verified by hash and each label by filename, page and normalized text in an indexed chunk.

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

Coverage@4 is mean labelled recall before prompt formatting. Incomplete counts include cases that recovered only part of the required evidence. NDCG@5 uses single-label cases only. MRR uses the returned candidate ranking beyond five. [Development misses](evaluation/real-papers/retrieval-dev.md) and [held-out misses](evaluation/real-papers/retrieval-heldout.md) are listed individually. Exact anchors penalize alternative correct passages. The table measures search, excluding ingestion, generation and persistence.

## 7. Answer evaluation

The live local run used Ollama Qwen2.5 7B, Strict Research and reranked retrieval. The raw [development](evaluation/real-papers/local-dev.json) and [held-out](evaluation/real-papers/local-heldout.json) files contain automatic scores. Their semantic fields remain null until a reviewer supplies judgments. The [separate review](evaluation/real-papers/review.json) binds judgments to the exact run and answer hashes.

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


Historical Groq observations were 10/10 fixture checks, 16/16 linked citations, 14/15 assistant-supported paragraphs and 1.694 s median end-to-end latency. The current offline suite replays those saved answers. It cannot establish current Groq quality or speed. No external service received the library or evaluation documents.

## 8. Summary efficiency

| Five 200-word prompts | Baseline | Current |
|---|---:|---:|
| Mock completion attempts | 25 | 5 |
| Estimated input tokens | 63,919 | 21,854 |
| Estimated mock output tokens | 1,328 | 270 |
| Allocated output ceiling | 30,000 | 6,000 |
| Original chunks selected | 190 | 71 |

All five requests used one initial call each with the new sampler. The 80% reduction in simulated calls and approximately 66% lower estimated input came with reduced source coverage. Both versions disclosed partial coverage. A deterministic mock returned short lexical echoes to exercise the real prompt, citation and synthesis path. These measurements do not measure live token billing, prose quality or real validation retry frequency. [Reproduction instructions](evaluation/real-papers/README.md#summary-efficiency) include the baseline checkout and both JSON logs.

## 9. Remaining limitations

- One assistant reviewed the questions and answers. No independent human ratings or inter-rater agreement are available. Five missing-information cases are too few for a strong refusal claim.
- PDF reading order, formula extraction, hyphenation and tables can obscure evidence. There is no OCR. Sampling cannot guarantee every finding appears.
- Citation validation checks source IDs and lexical, numeric and quotation support. Logical entailment, scope and unsupported inference still require review.
- CPU reranking and local generation add latency. Quota state is in memory and applies to one process. Live cloud limits were not tested.
- The app is single-user and loopback-only. There is no multi-tenant isolation or public deployment hardening. The Docker build still needs a Docker-capable host.

## 10. Run and demonstrate

Use Linux with Bash, uv, npm, Node 22, make, curl and flock. From the checkout root run

```bash
make setup
make models
make demo
```

Open [the workspace](http://127.0.0.1:5173), select **Retrieval only**, ask “What pressure does OR-492 tolerate?” and open the source badge. Ask “Cite the source of your answer.” Compare “Why are samples kept cold?” across retrieval modes. See the [two-minute guide](README.md#two-minute-demo-without-a-key). Stop with Ctrl+C. Use `./start.sh` for the normal local library. For local generation, install and run Ollama with `qwen2.5:7b`, then run `CLOUD_PROCESSING_ENABLED=false LLM_PROVIDER=ollama ./start.sh` and select the installed model. For optional Groq use the [explicit opt-in path](README.md#groq-document-answers).

```bash
make test
make build
make browser
(cd backend && FINAL_CONTEXT_K=5 .venv/bin/python -m app.evaluate --check)
(cd backend && FINAL_CONTEXT_K=5 SPLIT=heldout .venv/bin/python -m app.evaluate)
```

Stop any running instance before browser testing. See the [paper protocol](evaluation/real-papers/README.md#reproduction) for the download, offline import and local generation commands.

## 11. Portfolio assessment

Ready for a portfolio demonstration of ingestion, hybrid retrieval, transparent evidence, failure handling and reproducible evaluation. Lead with the provider-free demo. On the held-out papers reranking raised Recall@5 from 52.8% for hybrid to 69.4%, with median search latency rising from 59 ms to 399 ms. BM25 gave the strongest first-hit rate at about 30 ms median. The local generator's factual omissions and unsupported elaborations make unsupervised research use inappropriate. The measurements support a transparent engineering demo, without a production reliability claim.
