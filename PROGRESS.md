# Build log
Environment inspected. Empty workspace with reserved hidden directories, Ryzen 7 8840HS, 22 GiB RAM, 107 GiB free disk, Node 20.18, system Python 3.14, uv available. Sandbox restricts sockets.
1. Python 3.11.18 virtual environment verified, uv lock resolved CPU packages. npm and wheel transfers in progress. Pinned MiniLM snapshot found locally. Ollama lists qwen2.5:7b.
2. SQLite schema executed and quick_check passed in memory. SQLAlchemy integration deferred until package transfers finish.
3. Markdown extraction smoke passed. PDF and DOCX runtime tests scheduled with dependencies. No OCR engine.
4. Offset slicing and overlap test passed with whitespace tokenizer. Real WordPiece verification pending.
5. Lazy CPU embedding module compiled. Full inference pending wheel installation.
6. Vector module compiled. Confirmed installed Chroma source supports query by IDs. Ranking integration pending.
7. Technical token test passed. BM25Plus with zero delta avoids zero IDF on tiny collections. Rebuild from saved terms per selection.
8. RRF overlap and exact reciprocal sum verified.
9. Reranking integration compiled, strict benchmarks propagate failures. Live tests pending.
10. Provider code compiled, npm install succeeded. Ollama discovery reached local service. Live structured output pending.
11. Validator compiled. Matches quotations and numeric strings, cannot establish semantic entailment. Scope recheck required at commit.
12. FastAPI modules compiled. SQLite job recovery, version checks, consent, cancellation and timing implemented. Live HTTP integration pending installation.
13. TypeScript and Vite build passed, initial JS 1.08 MB. Real model upload and four-mode retrieval test passed with socket access (sandbox blocked asyncio wakeup). Browser verification pending.
14. Isolated dev benchmark ran on ten sources and eight questions. BM25 missed one semantic question. Four-mode CSV/JSON/Markdown written. Answer metrics null in retrieval-only runs.
15. OpenAPI generated with 24 paths. Analytics uses persisted timing samples only. Held-out run finished independently.
16. Ruff, TypeScript and 16 pytest cases passed after correcting optional evidence names and offline errors. Qwen 2.5 7B live CPU JSON returned 47 kPa with a validated quote, refused an unrelated question. Groq failures tested via MockTransport only. Installed Node 22.24 LTS locally for transitive engine requirement.
17. Browser suite completed all seven pages, persisted settings, then a second real process reopened the same SQLite/Chroma workspace, retrieved 47 kPa and recovered conversation history. Isolated retrieval CI regression passed. Optional multi-question Ollama benchmark timed out under heavy host memory use. No aggregate answer-quality claims.
18. README, CI, integration example, implementation notes, worked retrieval math, troubleshooting and docs/ACCEPTANCE.md added. Fixed the production bundle warning by splitting chart, math and Markdown libraries. Local setup verified the lock and revision directories. Do not launch heavy generation benchmarks concurrently with another large local model. Only historical snapshots can contain retired evidence. External Starter Kit data and Groq credentials were unavailable.

## Final verification
Ruff passed and the full expanded suite passed 19 tests in 10.32 seconds, with one upstream Starlette warning about TestClient's HTTPX adapter. TypeScript passed. For the last run with limited RAM, BATCH_SIZE=1, MALLOC_ARENA_MAX=2, OPENBLAS_NUM_THREADS=1 and MKL_NUM_THREADS=1 were command-local. Earlier defaults passed the 16-test suite and browser checks. OpenAPI lists 24 paths. Browser tests used isolated temporary workspaces and closed both servers. Run ./start.sh to use the private default workspace.

## Answer quality revision
Reproduced the stale excerpt fallback with the original saved evidence in an isolated copy. Replaced the failed-generation branch with mode-aware responses, added scoped query expansion, constrained local generation, separate claim and quotation checks, optional private diagnostics, and chat-only UI improvements. No schema changes or reindexing. See docs/ANSWER_QUALITY.md. Ruff, 64 tests, TypeScript, Vite, Chrome and retrieval baseline checks passed. Live local generation and retrieval runs were isolated from user data.
