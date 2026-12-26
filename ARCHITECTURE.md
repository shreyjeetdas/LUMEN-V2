# Architecture
React → local FastAPI → SQLite catalogue and job queue → single ingestion worker.
The retrieval layer reads active chunks and Chroma vectors. Generation consumes bounded evidence and returns claims for server validation. Evaluation reuses retrieval without importing questions into the library.

## Execution boundaries

One Uvicorn process owns the catalogue and vector client. The async routes dispatch blocking retrieval to a thread pool. A process-wide reentrant lock serializes publication, corpus reads and model inference. A separate semaphore bounds generation, and cancellable HTTPX calls keep provider waits off the event loop. A durable SQLite queue feeds one worker. Polling progress and health reads can proceed while the worker runs.

## Source of truth

SQLite foreign keys, version metadata and transactional publication establish which chunks are eligible. Chroma persists the dense vectors. BM25 is reconstructed from the selected stored terms. A source snapshot is retained with each chat message so older citations remain inspectable. Changing scope or versions during generation invalidates the pending answer. See [storage](docs/DATABASE.md).

## Reproducibility

The CLI builds an isolated index and records model, corpus and dataset fingerprints. Dashboard runs use the active library. Every benchmark reuses app.retrieve.search in strict mode. The frontend never provides its own scores. Generation and retrieval metrics are distinct. Read [evaluation](docs/EVALUATION.md).
