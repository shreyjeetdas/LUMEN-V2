# LUMEN

**Local Unified Machine Intelligence & Evidence Navigator** is a single-user research workspace for Ubuntu. Technical documents often mix exact identifiers with prose. Searching only by words misses paraphrases. Semantic search can confuse similar part numbers. LUMEN lets you compare both approaches, combine them and inspect the original evidence for an answer.

## Quick start

Use Bash, uv, npm, Node.js, curl, flock and make. Node 22 LTS is recommended. Setup uses a project-local Node 22.24.0 when the installed major version is older, and uv provisions Python 3.11 locally. No CUDA or Docker required.

```bash
cd LUMEN   # from the parent of your checkout
make setup
make models
./start.sh
```

Open [the workspace](http://127.0.0.1:5173) and [the API explorer](http://127.0.0.1:8000/docs). Use Ctrl+C in the original terminal or `make stop` in another terminal. The script checks ports, starts one backend and Vite, probes readiness, lists available models and only terminates its own children. Run `make dev` for the same startup. After installation and model download, local retrieval works offline. The optional API explorer may load Swagger assets from a CDN.

### Two-minute demo without a key

After setup and model download, run `make demo` instead of `./start.sh`. This imports the ten bundled synthetic documents into a separate workspace under `.cache/demo/`. The first import takes time. Subsequent launches reuse that index. Open [LUMEN](http://127.0.0.1:5173) and select **Retrieval only** if your browser remembers a different model. The launcher disables Groq for this session.

1. **0–40 seconds** — In Chat Workspace ask “What pressure does OR-492 tolerate?” Open the badge on the labelled source excerpt and check the 47 kPa statement.
2. **40–80 seconds** — Ask “Cite the source of your answer.” Open the saved reference. Then compare “Why are samples kept cold?” in Retrieval Playground. Look for the sentence about refrigerating specimens in `lab.txt`.
3. **80–120 seconds** — In Evaluation import `evaluation/datasets/starter.jsonl` and run the development split. Show how exact terms, paraphrases and latency change the choice of retrieval method.

Stop with Ctrl+C. For normal use run `./start.sh`. The default workspace stores originals, SQLite metadata, conversations, evidence snapshots and Chroma vectors under `data/`. Keep backups private. Only the two pinned model revisions are downloaded by `make models` into `data/models/`. An initial install needs network access or pre-populated caches.

### Optional Docker demo

The single-container path serves the built React files and API on the same port. Build requires network access for the locked packages and pinned retrieval models. Docker support is experimental. The local Bash path is the verified setup.

```bash
docker build -t lumen-local .
docker run --rm -p 127.0.0.1:8000:8000 -v lumen-workspace:/workspace lumen-local
```

Open [the container UI](http://127.0.0.1:8000) and upload `evaluation/sources/atlas.md`. The named volume keeps documents, SQLite and Chroma across restarts. The image defaults to retrieval only. Use the native launcher for host Ollama. Secrets and local data are excluded from the build context.

### Groq document answers

Keep GROQ_API_KEY in `backend/.env`. Never commit this file. After setup start a cloud-enabled session from the repository root with

```bash
CLOUD_PROCESSING_ENABLED=true LLM_PROVIDER=groq ./start.sh
```

Select an available Groq model and confirm each cloud request. A summary can send the complete selected document. For an isolated example, upload [the fictional study](evaluation/acceptance/Handbook.md), select it and ask “Explain the methodology of this paper.” Then ask “Cite the source of your answer.” For offline work leave cloud processing disabled.

### Try the first question

1. In **Knowledge Library**, choose **Add documents**. Select the ten files from `evaluation/sources/` or drop your own PDF, UTF-8 TXT, Markdown or DOCX files. Wait for ready. Keep evaluation JSONL out of the library.
2. Click a filename to inspect metadata, source text and tokenized chunks. Use **+ Collection**, then tick a collection in document details. The circular arrow retries or reindexes.
3. In **Retrieval Playground** compare “Why are samples kept cold?” and “What does HTTP 429 mean?” across the four methods. Inspect scores, ranks and latency.
4. In **Chat Workspace**, choose Groq, a local model or Retrieval only. Ask “What pressure does OR-492 tolerate?” Choose S1 to inspect the passage. Rename or reopen conversations from the sidebar and export Markdown.
5. In **Evaluation**, import `evaluation/datasets/starter.jsonl`, select a split and run. Compare stored results and download CSV or JSON. **Analytics** uses request measurements from this workspace.

### Chat modes

Choose **Conversational RAG** for cited explanations and labeled educational supplements, **Strict Research** for evidence-only answers, or **General AI** for direct conversation without document retrieval. The browser remembers this choice. Open Sources for the original passages and Diagnostics for scores, validation failures and context usage. See [answer quality and troubleshooting](docs/ANSWER_QUALITY.md).

### Optional local generation

With an existing Ollama installation, run `ollama serve` if the service is stopped. Install a model only if needed.

```bash
ollama list
ollama pull qwen2.5:1.5b
# Or for the larger tested model
ollama pull qwen2.5:7b
```

Refresh services in Settings and choose an installed model. Ollama manages its own storage outside LUMEN. The small model is a lower-memory option and has not been benchmarked here. LUMEN requests CPU generation. If the service is absent, inspect excerpts directly. Groq is preferred when explicitly enabled and available, subject to saved preferences. See [provider setup, deadlines and benchmark results](docs/INFERENCE.md). Confirm each cloud request. The configuration alone never authorizes sending evidence.

## Design

```mermaid
flowchart LR
  UI[React workspace] --> API[FastAPI on loopback]
  API --> SQL[(SQLite)]
  SQL --> Worker[One ingestion worker]
  Worker --> Parse[Extraction and token windows]
  Parse --> SQL
  Parse --> MiniLM[MiniLM on CPU]
  MiniLM --> V[(Chroma cosine)]
  SQL --> BM[BM25]
  V --> Fusion[RRF]
  BM --> Fusion
  Fusion --> Cross[Optional cross-encoder]
  Cross --> Evidence[Bounded evidence]
  Evidence --> Gen[Ollama or confirmed Groq]
  Gen --> Check[Quote and scope checks]
  Check --> SQL
  Evidence --> UI
```

See [architecture](ARCHITECTURE.md), [decisions](DECISIONS.md), [pipeline](docs/RAG_PIPELINE.md) and [storage](docs/DATABASE.md). The pipeline is implemented directly in Python. The backend is single-process. Lazy CPU models, serialized inference and configurable batches limit peak workloads. Settings changes that invalidate the index require explicit per-document reindexing.

| Layer | Tested versions |
|---|---|
| Backend | Python 3.11.18, FastAPI 0.168.4, Uvicorn 0.58.0, Pydantic 2.14.4, SQLAlchemy 2.1.10, SQLite 3.55.0 |
| Extraction | PyMuPDF 2.3, python-docx 1.2.0 |
| Retrieval | torch 2.16.0+cpu, sentence-transformers 5.7.0, NumPy 2.4.6, ChromaDB 1.5.9, rank-bm25 0.2.2 |
| Web | Node 22.24.0, React 19.3.1, TypeScript 5.9.3, Vite 6.4.6, Tailwind 3.4.19, Lucide React 0.468.0, Recharts 3.11.3 |
| Tests | pytest 9.2.0, HTTPX 0.29.0, Playwright 1.66.1 |

Python and frontend lockfiles are in their respective directories. The model download script pins MiniLM revisions. The required model files are local runtime data.

## Configuration

Use `backend/.env.example` as a reference when editing `backend/.env`. Keep any existing secrets intact. All scripts run the backend from backend/. Paths in the example are relative to that directory. Persisted retrieval settings override the corresponding environment defaults at startup. The UI stores theme and generation choice in browser local storage.

| Variables | Meaning |
|---|---|
| APP_NAME, APP_ENV, LOG_LEVEL | Application identity, environment label and logging level |
| DATABASE_URL, DOCUMENT_DIRECTORY, CHROMA_DIRECTORY | SQLite URL and private local directories |
| EMBEDDING_MODEL, RERANKER_MODEL | Model identities. The bundled installer supports only the pinned pair. Custom weights require matching EMBEDDING_REVISION or RERANKER_REVISION and local files under data/models/&lt;revision&gt; |
| LLM_PROVIDER, OLLAMA_BASE_URL, OLLAMA_MODEL | Startup preference, loopback service and local default |
| GROQ_API_KEY, GROQ_MODEL | Optional backend credential and model name |
| CHUNK_SIZE, CHUNK_OVERLAP, BATCH_SIZE | 200 tokens, 30 overlap and 16 inputs per batch |
| VECTOR_TOP_K, BM25_TOP_K, RERANK_TOP_K, FINAL_CONTEXT_K, RRF_K | 20 dense, 20 lexical, 15 fused, 4 final in the example, fusion constant 60 |
| QUERY_EXPANSION, OUTPUT_TOKENS, LOCAL_DIAGNOSTICS | Hybrid expansion enabled, 768 output tokens, local diagnostic logging off |
| MAX_UPLOAD_SIZE_MB, CONTEXT_WINDOW | 25 MiB per file, 4096-token local budget |
| CLOUD_PROCESSING_ENABLED | Defaults to false. Set true to allow Groq discovery and per-request confirmation |
| GROQ_TIMEOUT, OLLAMA_TIMEOUT, SUMMARY_TIMEOUT | 90, 300 and 1800 seconds respectively |
| CONNECT_TIMEOUT, GROQ_READ_TIMEOUT, OLLAMA_READ_TIMEOUT | 5 seconds to connect, 45 and 180 seconds of read inactivity |
| GROQ_CONTEXT_WINDOW, GROQ_OUTPUT_TOKENS | 6000 and 1200 tokens |
| GROQ_TOKENS_PER_MINUTE | 6000 estimated tokens in a rolling minute per backend process |
| GROQ_DEFINITION_BUDGET, GROQ_CONCEPT_BUDGET, GROQ_COMPARISON_BUDGET | JSON input and output limits of [1200,400], [1800,700] and [2500,1000] |
| GROQ_TECHNICAL_BUDGET, GROQ_SUMMARY_BUDGET | [3000,1200] for technical and research questions and [4500,1200] for summaries |

Set the minute budget to match the available Groq quota. Restart the backend after changes. A 429 pauses further Groq requests and displays a retry countdown. Oversized requests require smaller budgets. See [inference and recovery](docs/INFERENCE.md).

## API

The OpenAPI schema lives at `/openapi.json`. API routes use `/api/v1`. Check the X-Request-ID response header when diagnosing errors.

```bash
base=http://127.0.0.1:8000/api/v1
curl -F files=@evaluation/sources/atlas.md "$base/documents/upload"
curl "$base/documents"
curl -H 'Content-Type: application/json' -d '{"question":"OR-492","mode":"rerank"}' "$base/search"
curl -H 'Content-Type: application/json' -d '{"question":"What pressure does OR-492 tolerate?","provider":"ollama"}' "$base/chat"
```

Poll GET /jobs/{id} for queued work. The browser sends one file per request to isolate errors. Direct multipart batches also have an aggregate request cap of MAX_UPLOAD_SIZE_MB + 1 MiB. A later invalid file does not roll back earlier queued files. Search and chat accept docs and collections arrays. Chat defaults to the retrieval provider at the API boundary. With a generator, answer_mode accepts conversational (default), strict or general. GET /models reports availability without credentials. Explore documents, collections, conversations, settings, analytics and evaluation in Swagger.

## Retrieval and measurement

[BM25](docs/BM25.md) scores exact terms. [MiniLM](docs/EMBEDDINGS.md) ranks by cosine similarity. [Reciprocal rank fusion](docs/RRF.md) combines one-based ranks. The [cross-encoder](docs/RERANKING.md) scores query-passage pairs on the shortlist. Scores are ranking signals.

```bash
make test                 # Python lint and tests, TypeScript
make build                # frontend/dist
make browser              # Chrome or Chromium, isolated temporary workspace, free ports
make eval                 # isolated synthetic development benchmark
SPLIT=heldout make eval   # separate split
(cd backend && FINAL_CONTEXT_K=5 .venv/bin/python -m app.evaluate --check)
(cd backend && PYTHONPATH=. .venv/bin/python ../scripts/local_generation.py)
```

The last command expects a running Ollama and configured model. Other tests require only the installed project and retrieval models. The browser suite expects Chrome or Chromium. The CI workflow runs the backend suite, type check, build and regression check without paid services.

### Public research papers

The [real-paper benchmark](evaluation/real-papers/README.md) uses five versioned PDFs, 50 assistant-reviewed questions, 52 positive evidence labels and five missing-information cases. The same five documents are searchable throughout. The held-out questions concern Sentence-BERT and DPR exclusively. No ranking changes were fitted to those questions.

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

In a [separate local generation run](evaluation/real-papers/README.md#answer-generation), Qwen2.5 7B returned 41 cited replies, seven abstentions and two citation failures. The assistant review counted 29/50 correct outcomes and 20/41 fully supported paragraphs. All 41 displayed source links resolved. Median generation latency was 35.36 seconds. Use the evidence drawer to verify claims.

The main trade-off is the cost of running the cross-encoder. A retrieved passage can answer a question while missing a specific labelled passage. A high retrieval score also cannot prove the model used its evidence faithfully. See [the release report](FINAL_REPORT.md) for answer review and measured limitations.

Ordinary short summaries use a section sample when the full document exceeds budget. Five offline 200-word requests used 5 mock completions, down from 25 under the baseline. Estimated input fell from 63,919 to 21,854 tokens. This trades coverage for fewer calls. The estimates come from real PDF prompts with simulated completions. No Groq consumption was measured.

### Historical synthetic fixtures

The [measured report](evaluation/benchmarks/README.md) includes the two retrieval splits, live Groq responses, expected facts, verified source lines and a paragraph-level faithfulness review. That earlier suite passed 96 tests. All ten live prompts passed their content checks, including a 209-word response to the 200-word request and an abstention for a missing fact. All 16 citations resolved. The review found support for 14 of 15 factual paragraphs. Median chat latency was 1.694 seconds on this small public fixture.

| Development method | Hit Rate@5 | Recall@5 | MRR | Median ms |
|---|---:|---:|---:|---:|
| BM25 | .857 | .857 | .857 | 1.10 |
| Vector | 1 | 1 | 1 | 9.61 |
| Hybrid | 1 | 1 | 1 | 10.00 |
| Reranked hybrid | 1 | 1 | 1 | 49.45 |

All four methods retrieved all labelled evidence in the held-out split. Each split has seven answerable cases and one missing-answer case. These fixtures are small enough that the results cannot establish general accuracy. See [evaluation definitions](docs/EVALUATION.md) and [CI workflow](.github/workflows/ci.yml).

## Privacy and limits

Keep both services on loopback. There is no user authentication, tenant separation or application-level encryption. Protect the project directory and backups. Documents, chunks, messages, citations, evaluations and indexes persist locally. Deleting a document does not purge historical evidence from chats or evaluations. Requests log IDs, status and timings by default. Never expose Vite, the API or model servers publicly.

Only use trusted local model installations. Evidence is untrusted. The validator checks source existence, quotation and numeric strings. Misleading context, unsupported reasoning and unit changes remain possible. Review high-impact claims manually. Tables and code may split. OCR is not installed. BM25 rebuilding, corpus scans, model memory and serialized inference constrain library size. Follow-up resolution is heuristic. See [troubleshooting](docs/TROUBLESHOOTING.md).

## Interview notes

- **Why reciprocal rank fusion?** Lexical and cosine scores have different scales. Adding reciprocal rank contributions rewards overlap without treating the scores as comparable probabilities.
- **Why keep both SQLite and Chroma?** SQLite owns document versions and eligibility. Chroma finds neighbours. Publishing an active version after vector writes keeps unfinished imports out of retrieval.
- **What does validation establish?** It checks IDs, exact quotes, units and numeric support. Reading a claim against its source is still necessary to check entailment and scope.
- **What would improve the evaluation?** Have independent reviewers add alternate supporting spans and adjudicate model answers. Measure on more held-out papers and separately test multi-column tables and scanned pages.

## Repository layout

- `backend/app/` contains ingestion, retrieval, validation, generation, summary and evaluation code.
- `backend/tests/` contains local regressions and offline checks of the reviewed responses.
- `frontend/src/` contains the existing React workspace.
- `evaluation/sources/` and `evaluation/datasets/` contain the retrieval fixtures and labels.
- `evaluation/acceptance/` contains the fictional paper and ten questions.
- `evaluation/real-papers/` contains the paper manifest, labels and separate runs.
- `evaluation/benchmarks/` contains reviewable snapshots and the faithfulness judgments.
- `scripts/` contains model setup, browser checks and the opt-in Groq acceptance runner.
- `.github/workflows/ci.yml` runs the checks without cloud credentials.
