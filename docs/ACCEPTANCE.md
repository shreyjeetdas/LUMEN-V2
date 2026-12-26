# Acceptance evidence

Local verification on Ubuntu, 25 December 2026. The browser suite uses a temporary workspace and genuine Chrome. The integration suite runs with locally installed models and disposable storage. Provider error tests use HTTPX MockTransport. The optional cloud service was never called with user content.

| Criterion | Status | Evidence |
|---|---|---|
| Backend starts | VERIFIED | start.sh health and readiness, twice |
| Frontend starts | VERIFIED | Vite in Chrome |
| Dependencies install in isolation | VERIFIED | uv project environment and npm local install |
| Database initializes | VERIFIED | SQLite schema, integrity checks, test application lifespan |
| PDF upload | VERIFIED | Generated text PDF in test_documents |
| TXT upload | VERIFIED | test_live |
| Markdown upload | VERIFIED | Browser atlas.md and test_documents |
| DOCX upload | VERIFIED | Word fixture in test_documents |
| Duplicate handling | VERIFIED | Same bytes under different name, Chrome duplicate error |
| Deletion | VERIFIED | Empty evidence after deleting selected document |
| Reindexing | VERIFIED | Active version advances, invalid replacement preserves previous version |
| Embeddings | VERIFIED | Real MiniLM vector norm and limit tests |
| Vector retrieval | VERIFIED | Real cosine query after restart and labelled evaluation |
| BM25 | VERIFIED | Technical identifiers, corpus and filters |
| Hybrid | VERIFIED | RRF tests and benchmark |
| Reranking | VERIFIED | Real cross-encoder order and strict benchmark |
| Retrieval only | VERIFIED | Browser chat with generation disabled |
| Available generation provider | VERIFIED | Live local qwen2.5:7b answered the pressure question and refused an unrelated question |
| Citation resolution | VERIFIED | Exact quote, invalid ID rejection, source version and highlighted browser drawer |
| Unanswerable questions | VERIFIED | Local refusal and empty-scope test |
| Conversation persistence | VERIFIED | TestClient restart, real second process reads saved conversation |
| Collection isolation | VERIFIED | Excluded documents absent from filtered keyword and hybrid results |
| Analytics measurements | VERIFIED | Five queries from one chat and four searches, Recharts rendered |
| Dataset import | VERIFIED | Chrome JSONL file selection and benchmark |
| Real benchmark | VERIFIED | CLI JSON, CSV, Markdown and regression check |
| Frontend build | VERIFIED | tsc and Vite production output |
| Automated tests | VERIFIED | 19 pytest cases and Playwright |
| Restart preserves index | VERIFIED | Chrome suite restarts both servers and finds 47 kPa via vector search |
| Startup scripts | VERIFIED | setup.sh installation, start.sh twice and clean process exits |
| Documentation matches implementation | VERIFIED | Compared commands, OpenAPI, configuration, UI and generated report |

## Additional scope

| Check | Status | Reason |
|---|---|---|
| Live Groq completion | PASS | [Current public sample tests and limits](INFERENCE.md) |
| Full development generation benchmark | FAILED | Ollama timeout under high memory pressure. No partial metrics reported |
| Hosted GitHub Actions | NOT TESTED | Local workflow commands exercised. No publication requested |
| External Starter Kit compatibility beyond supplied field layout | NOT TESTED | No external fixture supplied |
