# Answer modes and diagnosis

See [current provider settings and live results](INFERENCE.md) for the subsequent dual-provider changes.

## Reproducing the original failure

A local replay used the saved lowercase question, its five ordered source snapshots, the original prompt and qwen2.5:7b. The original message recorded the status, timings and fallback reason. It had no raw provider response. The following findings about individual model outputs are from replay.

1. POST /api/v1/chat called retrieve_chat with all four active documents. The short acronym query produced five cross-encoder results from pages 10, 5, 7, 3 and 4. The model's highest raw score was 1.732 on Broader Impact. Descending order was correct. Neither the definition on page 1 nor the explanation on page 2 survived.
2. The old context function subtracted 768 output tokens, 256 wrapping tokens and the UTF-8 byte length of instructions and question from 4,096. It charged one token per evidence byte. Only S1 and S2 fit.
3. The old answer function called Ollama in JSON mode, parsed Answer and called validate. Both replay attempts produced complete JSON, status partial and a known S1 ID. The supporting quote contained spaces where the extracted PDF contained line breaks. The exact substring check failed both times. Even after whitespace normalization, the impact paragraph did not establish the acronym expansion.
4. A broad ValueError handler issued a generic retry. On the second failure the branch named “Citation validation failed twice” concatenated the bodies of all five hits, including the three not sent to Ollama. The saved message was marked excerpts. The frontend displayed the returned string in a preformatted block.

## Current behavior

The model selector chooses where generation runs. The answering policy is separate from both provider and retrieval algorithm. The browser saves the policy under localStorage.answerMode. API clients set answer_mode on POST /api/v1/chat.

| Value | Behavior |
|---|---|
| conversational | Default chat policy. Grounded paragraphs with server-resolved citations. Educational supplements carry a general-knowledge label. A document-specific request with no support abstains. |
| strict | Evidence only. Return supported parts or abstain. The generation benchmark explicitly selects this policy. |
| general | Skip the library, vector search and reranker. Only recent turns from General AI in the same conversation can be included. Requires a generator. |

The existing API provider default remains retrieval. To generate locally send provider=ollama. The browser prefers an available Groq model when explicitly enabled, otherwise local generation, unless a service preference was saved. A retrieval-only response opens through Sources. Legacy raw excerpt messages render with an explanatory notice without altering their stored text.

## Retrieval changes

The original query always enters the first-stage searches. Query normalization handles PDF ligatures and wrapped words. Expansion uses unambiguous parenthesized forms in eligible text whose initials match. There is no RAG answer dictionary. Hybrid search can add lexical and dense lists for a focused query, and a structural list of strong document features. Reciprocal rank fusion retains individual ranks. Hybrid ordering adds the signal weight divided by k + 1 to the fusion score. For reranking, the adjustment is added to the cross-encoder score separately. Higher raw scores remain better. Structural weights are heuristics. Scores are not probabilities.

Open Retrieval Playground and compare with Expand hybrid queries off and on. Inspect Query diagnostics for intent, expansion and timing. Individual passages show component scores and signals. Single-method searches preserve their native ordering.

## Context and citations

The configured context window is capped by the selected Ollama model's reported capacity. On Linux below 2 GiB available memory the cap is 3,072 tokens. Output is limited to the smaller of OUTPUT_TOKENS and one third of the window. The input estimate uses ASCII length, word and punctuation counts and non-ASCII byte costs, with margins for message wrapping. It is an estimate, not the Qwen tokenizer. Diagnostics distinguish near duplicates, lower priority definition results and budget omissions. Ollama prompt and generation token counts record actual usage when available.

Grounded Ollama requests use a JSON schema restricted to the server's supplied evidence IDs. If a provider rejects the schema with 400 or 422 the adapter retries in JSON mode with the same validation. Unstructured replies use Markdown. The generation temperatures are 0 and 0.3 respectively. No custom stop sequences are sent. The local model runs on CPU.

The server accepts canonical IDs and bracket/case variants. It checks quoted text after PDF formatting normalization, resolves quotes back to the stored source, checks numeric strings, common units, acronym expansion and lexical support, and rechecks active scope before saving. A paraphrase does not have to reproduce the passage. A single targeted correction can preserve valid sibling claims. These guards cannot establish logical entailment or catch every unsupported inference. Source badges are references, not a guarantee of truth.

## Debugging privately

Expand Diagnostics below the answer to see the mode, timings, scores, validation errors, retry count and omissions. Set LOCAL_DIAGNOSTICS=true in backend/.env and restart for structured local validation warnings and ephemeral raw Ollama output in the new response's Diagnostics. Raw output may contain private text. It is excluded from the logs and stored message details. Turn diagnostics off after use. No Groq credentials are returned. Cloud consent is still required per request.

Run make test for unit and API checks, make browser for the local Chrome suite and make build for a production bundle. To test a live model in a disposable workspace, see scripts/local_generation.py. Large CPU requests can exceed OLLAMA_TIMEOUT. Select one relevant paper when asking about “this paper”.

## Verification notes

Local testing used an isolated SQLite backup and a separate copy of Chroma. The original four file hashes matched, and the four active versions, 346 chunks, existing messages and citation records were preserved. No upload or reindex was required.

| Check | Observation |
|---|---|
| Original replay | Two parsed JSON replies, both rejected by exact quotation matching. Three omitted passages and the original fallback reproduced. |
| Direct Ollama | The model expanded RAG and described retrieval followed by generation without using the library. |
| General AI | Markdown explanation and chatbot example. No document IDs, no search and no source drawer. |
| Conversational RAG | The definition and mechanism rose to pages 1 and 2. The constrained local reply cited S1 on page 1. |
| Strict Research | Returned a cited explanation using S1 on page 1. No general supplement. |
| Retrieval regression | Existing development baseline check passed, with Recall@5 of 0.85714 for BM25 and 1.0 for each other method. |
| Browser | Chrome exercised mode switching and persistence, retrieval-only evidence, diagnostics and the drawer. A renderer-only fixture checked math, code, tables and an inline source button. The isolated process restart passed. |
| Automated suite | 64 tests passed, including real CPU retrieval, normalization, malformed responses, mixed valid and invalid sentences, conflicting documents, mode boundaries and provider errors. Ruff, TypeScript and Vite passed. |

### Reading the live regression results

These were interactive quality probes using qwen2.5:7b, not a scored benchmark. The ten-question sequence used Conversational RAG with reranking. The summary and limitations requests were scoped to the RAG paper. The last turn reused the example conversation. The sequence ran during development. Subsequent checks replayed returned text and tested specific corrections separately.

- The acronym question and beginner variant both found page 1. One reply embedded an analogy in a cited paragraph. Illustrative tails starting with cues such as “Imagine” now move to the general-knowledge portion.
- The mechanism answer used page 2. The initial fine-tuning comparison described only RAG. A completeness check now requests a correction when a named comparison subject is absent.
- The embedding explanation referenced the Sentence-BERT paper. Reviewers should distinguish teaching examples from the evidence itself.
- The summary drew from two first-page passages. A limitations response extrapolated beyond a passage on retrieval failures. Replaying it through sentence-level checks rejected four sentences. Shared terms remain a limited proxy for support.
- The sequence-versus-token answer compared the two formulations, with citations to pages 3 and 17. The example answer used the paper's Wikipedia retrieval setup.

The test suite uses HTTPX provider fixtures for controlled error cases. No production path substitutes a mock answer. One upstream Starlette HTTPX TestClient deprecation warning remains.

### Targeted reruns

After tightening comparison guidance, the model addressed both retrieval and parameter updates in a single answer, with references to pages 2 and 1. That response took 64.8 seconds on the test host. The original definition rerun took 35.1 seconds, cited page 1 and separated its assistant analogy under **General knowledge**. Qwen reported 725 prompt tokens and 149 generated tokens, finishing normally. The diagnostics recorded that ranks 3–5 were set aside for lower relevance to the definition. No model change or context-window increase was needed.

Timing varies with CPU load. The ten live responses are qualitative observations. Neither the automated suite nor the presence of an evidence badge establishes that every sentence is semantically entailed.

### Example from the definition rerun

The earlier primary response displayed “Citation validation failed twice” and began reproducing Broader Impact. With the revised pipeline, the same local model returned this opening for “What do you mean by RAG?”

> RAG stands for Retrieval-Augmented Generation, which is a method used in AI models to improve their performance by combining pre-trained parametric memory and non-parametric retrieval capabilities. [S1]

The server linked S1 to the first page of the RAG paper. The following assistant analogy appeared under General knowledge without a paper citation. The prompt format, validation and ranking changed. The model and the 4,096-token Ollama context setting stayed the same.

To compare modes locally, choose a local model, open a new chat for each policy and keep the same question. In the two retrieval modes select the same documents and method. For a slow CPU, try two final passages in Settings. This reduces prompt processing but can drop useful sources on multi-document questions. OLLAMA_TIMEOUT in backend/.env controls the total generation time allowed for retries and response handling. Restart after editing backend/.env.

### Follow-up checks and changed files

A later five-passage example request hit the 120-second timeout. A test-only retry using two passages and a 240-second timeout returned the Wikipedia example in 29.2 seconds with S1 on page 1. This earlier run used the original defaults. The live analogy follow-up produced a partial reply with an incorrectly attributed hypothetical. The final change separates “For example, if…” and keeps illustrations without source badges when sibling claims fail. Two fixture tests cover this change. The full live sequence was not repeated after this edit. That earlier test used fixtures for Groq. Current live results appear in the inference report.

- Backend code in backend/app includes config.py, main.py, generate.py, validation.py, prompts.py, intent.py, retrieve.py and evaluate.py. Settings are documented in backend/.env.example.
- Backend tests in backend/tests include test_answer_modes.py and test_providers.py.
- Frontend files include frontend/src/Answer.tsx, frontend/src/main.tsx, frontend/src/style.css, frontend/package.json and frontend/package-lock.json.
- Verification scripts include scripts/browser.py and scripts/local_generation.py.
- Documentation includes README.md, PROGRESS.md, docs/ANSWER_QUALITY.md and docs/RAG_PIPELINE.md.
