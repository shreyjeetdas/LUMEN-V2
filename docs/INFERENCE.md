# Inference and document summaries

## Starting LUMEN

The backend reads `backend/.env` relative to its source directory. Environment variables take precedence. Keep the existing GROQ_API_KEY there. Do not copy the template over the file. The key stays on the backend and is used only for HTTPS requests to api.groq.com. The template contains an empty value. The existing ignore rule for backend/.env matched in a disposable Git repository. Git metadata was unavailable in this checkout, so historical tracking could not be inspected.

From the project root, stop a running LUMEN instance with `make stop` and wait for it to exit. Start one cloud-enabled session with

```bash
CLOUD_PROCESSING_ENABLED=true LLM_PROVIDER=groq GROQ_MODEL=openai/gpt-oss-120b ./start.sh
```

For a permanent preference add just those three settings on separate lines in backend/.env. To run offline use

```bash
CLOUD_PROCESSING_ENABLED=false LLM_PROVIDER=ollama ./start.sh
```

Select an installed model in Settings or Chat. The saved browser choice takes precedence. If a saved service disappears, the browser switches to retrieval only. An explicit cloud selection and confirmation are required before sending evidence. Enabling discovery contacts the Groq model directory with no question or library text. The list intersects [Groq production models](https://console.groq.com/docs/models) supported by this adapter with active models available to the account. Both GPT OSS sizes were available in the live check. The backend checks availability again before generation. Open Settings and refresh services after configuration changes.

The API defaults to retrieval only. Set provider to groq, pass an available model ID and set consent to true for an authorized cloud request. A disabled cloud policy or missing consent returns 403. Once authorized, an unavailable model or provider leaves retrieval results accessible. There is no automatic switch from local generation to cloud. Confirming a summary authorizes its section and synthesis calls. General AI can include three prior general turns. Document follow-ups can include two prior questions from the same version scope.

## Incident reconstruction

The original four stored requests for “What is Retrieval-Augmented Generation?” showed the following durations in seconds. These measure generation calls, excluding retrieval.

| Method | First | Correction | Saved result |
|---|---:|---:|---|
| BM25 | 119.985 | — | Unavailable, deadline |
| Vector | 99.145 | 20.840 | Partial, correction deadline |
| Hybrid | 107.448 | — | Answered |
| Hybrid with reranking | 97.745 | 22.243 | Partial, correction deadline |

One 120-second timer covered Ollama metadata discovery and all attempts. HTTPX also used 120 seconds for transport timeouts. The outer deadline left only the unused remainder for a correction. The exception handler returned the valid portion with the correction timeout as the primary warning. No browser deadline caused these failures. The saved timings do not establish the precise hardware cause of slow generation.

Query expansion, follow-up construction, vector search, cross-encoder ranking, validation and Markdown formatting make no generative calls. Ollama tags and show and the Groq catalog are metadata requests. Ordinary conversational answers use one structured generation with an optional supplement. Before the change, an invalid response could trigger one correction, then one educational fallback, then a shorter direct retry on truncation, up to four logical generations. The revised path skips correction for removable unsupported siblings. One correction remains for invalid answers without usable claims and incomplete comparisons. A valid absence response ends generation. Rejected grounded answers never trigger a second independent general answer. Only Ollama retries direct truncation or a summary length miss over 10%. Selecting retrieval only costs zero generations. The existing generation evaluation continues to use strict local inference.

## Budgets and recovery

| Variable | Default | Meaning |
|---|---:|---|
| GROQ_TIMEOUT | 90 | Seconds for generation including corrections and backoff |
| OLLAMA_TIMEOUT | 300 | Same limit for local generation |
| CONNECT_TIMEOUT | 5 | Generation connection seconds |
| GROQ_READ_TIMEOUT / OLLAMA_READ_TIMEOUT | 45 / 180 | Seconds without network reads |
| SUMMARY_TIMEOUT | 1800 | Total seconds for a summary job across all passes |
| GROQ_CONTEXT_WINDOW / GROQ_OUTPUT_TOKENS | 6000 / 1200 | Cloud token ceilings |
| CONTEXT_WINDOW / OUTPUT_TOKENS | 4096 / 768 | Local token ceilings |

REQUEST_TIMEOUT is accepted for compatibility and ignored. Definitions, concepts, technical questions, research, comparisons and summaries use [configurable budgets](../README.md#configuration). Groq research uses the technical budget. The estimate includes system instructions, history, question, formatted evidence and a chat framing allowance. Whole passages that cannot fit are disclosed. Local memory and reported model context also cap inputs. The estimator is approximate. Each provider has a separate queue with a bounded wait of up to its generation deadline. Retrieval, queue time, cloud discovery and persistence are separate from generation. Summary jobs run as cancellable tasks tied to the request. A disconnect stops pending inference. A running CPU search in a worker thread may still finish.

Groq never replays HTTP errors. A 429 blocks requests across chats until Retry-After or the exhausted quota reset. Missing timing information defaults to a 60-second local cooldown. A request that exceeds the provider size limit needs a smaller budget. The single-process queue checks estimated input plus maximum output against GROQ_TOKENS_PER_MINUTE and remaining provider tokens before sending. Completed calls count reported usage when available and estimated allocations otherwise. Diagnostics show numeric quota data, pacing time and the retry timestamp. Restarts clear local counters. Ollama retains up to two retries on 429 and 503. A read timeout does not replay an expensive generation. A rejected Ollama schema can fall back to JSON mode. Validated text survives optional correction failure.

The browser requests application/x-ndjson on POST /api/v1/chat. General AI streams draft text. Grounded responses stream progress until validation completes. Other API clients receive the usual JSON reply. Diagnostics distinguish completion POST attempts including rejected requests, retries, token counts from provider usage, time to first content from generation start, validation, failure stage and exception class. Missing usage is unknown. The stored message total ends before persistence. Analytics includes persistence. No raw cloud completion or HTTP error body is added to diagnostic logs.

## Summaries

Select a paper or collection. An ambiguous request over several unselected papers asks for scope. Ordered active chunks bypass top-K search. Markdown headings and detected PDF section titles guide grouping. A fitting paper uses a single structured pass. For ordinary summaries up to 300 requested words, the backend selects whole passages from section openings and positions across the paper. It skips recognized bibliographies and repeated content when sampling. The response discloses incomplete coverage and retains original citation identities. Explicit detailed teaching requests use regular retrieval. Comprehensive or longer summaries can produce validated notes with original chunk identities. Synthesis uses those notes and checks final claims against original passages. For multi-pass work Groq uses at most four section groups spread across the document and one synthesis pass. Each pass can correct invalid structured claims once. Sampled summaries disclose partial coverage. Diagnostics include selected and total chunk counts. Ollama stops after eight levels or stalled compression. Incomplete jobs can return cited notes with a limitation. Diagnostics report the planned passes and estimated token allocation before corrections. Pacing checks the next actual request against provider feedback. Complete summaries and successful short samples use a 16-entry in-process cache keyed by document identity, version, chunk IDs, names, question, model, provider and token settings. Restarting clears it. Cache hits still require cloud permission and model discovery for cloud requests.

## Earlier live comparison

See the [final review](../evaluation/benchmarks/README.md) for the subsequent end-to-end evaluation.

Run the same ten prompts against the fixed, original synthetic research note. The benchmark invokes generation on identical evidence without retrieval or the summary cache. It never reads the user's document library. Output is JSON Lines. The fictional experiment is only a test fixture.

```bash
cd backend
PYTHONPATH=. CLOUD_PROCESSING_ENABLED=false .venv/bin/python ../scripts/provider_benchmark.py ollama
PYTHONPATH=. CLOUD_PROCESSING_ENABLED=true .venv/bin/python ../scripts/provider_benchmark.py groq --send-public-sample
```

| Measurement | GPT OSS 120B on Groq | Qwen2.5 7B on Ollama |
|---|---:|---:|
| Answered / partial / general-only | 8 / 1 / 1 | 4 / 5 / 1 |
| Timeout / unavailable | 0 / 0 | 0 / 0 |
| Median seconds | 1.059 | 31.021 |
| Median first content seconds | 1.050 | 6.457 |
| Sum of response seconds | 35.849 | 323.740 |
| Completion POST attempts | 16 | 10 |
| Reported input / output tokens | 8872 / 2251 | 6338 / 1301 |
| Resolved inline IDs | 15 of 15 | 10 of 10 |

| Prompt | Groq status and seconds | Ollama status and seconds |
|---|---|---|
| RAG definition | answered 0.949 | answered 34.475 |
| Full-term definition | answered 1.002 | answered 26.294 |
| Analogy | answered 0.705 | supplementary 36.870 |
| 200-word summary | answered 1.014 | partial 32.537 |
| Methodology | answered 1.001 | partial 46.601 |
| Experimental results | supplementary 4.164 | partial 26.039 |
| Sequence versus token | answered 1.104 | answered 46.403 |
| Limitations | answered 11.195 | partial 29.505 |
| Mathematical formulation | partial 7.332 | answered 23.848 |
| Missing information | answered 7.383 | partial 21.168 |

These are observations from one run per provider during development. Tokenizers, implementations, model sizes, network conditions and CPU load differ. The live suite was run before final summary prompt refinements and the experimental-results fallback guard. The Groq experimental-results reply asked for more context. The Ollama analogy used general knowledge only. The summary outputs contained 165 and 41 whitespace-separated tokens including badges, respectively, below the requested 200 words. The answered flag describes validation status. Neither that flag nor source-ID resolution proves completeness or factual entailment. The local mathematical response was more conceptual than the requested formulation.

Separate Groq tests verified the model directory, a correct arithmetic answer, an actual streamed general reply and summary requests through the API. The initial API summaries were partial. After the prompt changes, a direct summary test on the public fixture completed in one call. Repeating it used zero calls. Four repetitions of the fixture with a 2300-token ceiling exercised seven passes, eight completion POST attempts and three final source links. Repeated material tests the mechanics of synthesis. It does not measure coverage on a full research paper.

## Verification and changed files

The final suite passed 81 tests with one upstream TestClient deprecation warning. The first run exposed a rejected-request analytics regression, then a correction test used a fixture missing the acronym it claimed. Both were fixed. Ruff, TypeScript, Vite, Chrome and process restart passed. Browser model-selection tests used simulated service metadata and dismissed the consent dialog. Live cloud calls used the synthetic note only or non-sensitive direct prompts. All four retrieval methods ran in the isolated test library. Original SQLite database and WAL, uploaded documents, Chroma files and evaluation dataset digests were unchanged. The local SQLite library contained 346 chunks.

- Backend settings and API changes are in backend/.env.example and backend/app/config.py, schemas.py and main.py.
- Provider, prompt and summary logic is in backend/app/inference.py, generate.py, intent.py, prompts.py, retrieve.py and summary.py.
- Browser changes are in frontend/src/api.ts and frontend/src/main.tsx.
- Tests and tools are in backend/tests/test_inference.py, test_providers.py, test_answer_modes.py, scripts/browser.py and scripts/provider_benchmark.py.
- Documentation changes are in README.md and docs/INFERENCE.md, ANSWER_QUALITY.md, TROUBLESHOOTING.md, RAG_PIPELINE.md and ACCEPTANCE.md. The existing backend/.env contents were untouched. Its permissions were tightened to owner-only read and write.
