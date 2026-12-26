# Troubleshooting

| Symptom | Action |
|---|---|
| Setup reports a missing executable | Check uv, node, npm, make, curl and flock. Run make setup from the repository root with network access. Nothing installs globally. |
| Missing or incomplete model | Run make models. Check the two revision directories under data/models. Ensure disk space and access to Hugging Face. Retry the affected document from Knowledge Library. |
| Port unavailable | Stop the earlier LUMEN instance in its own terminal. Check 8000 and 5173 before trying again. Do not kill unrelated software. |
| Model absent from the selector | Check ollama list and GET /api/v1/models. Start the local service or choose Retrieval only. Refresh services in Settings. |
| Startup configuration fails | Compare backend/.env with the example. Use a loopback Ollama URL, positive depths and overlap smaller than the chunk size. |
| Ingestion fails | Inspect the error and job progress. Upload text PDFs, unlocked files or UTF-8 text. OCR scanned documents separately. Corrupt DOCX files and oversized expanded archives are rejected. |
| Reindex required | The embedding signature changed or a vector is missing. Click the circular arrow per document. No incompatible evidence is returned. |
| No hits | Check selected collections and documents, processing status and exact identifier spelling. Try a shorter query or the vector method. |
| Provider timeout or memory pressure | Keep generation off during retrieval tests. Lower BATCH_SIZE and context limits, close unnecessary workloads yourself and select a smaller installed model. Raising OLLAMA_TIMEOUT cannot fix a lack of RAM. |
| Benchmark mismatch | Compare dataset and source hashes, model revisions and settings against baseline.json. Use the default dev split. Never replace the reference as a side effect of a failed check. |
| Database errors | Stop LUMEN and back up data first. Restore a matching SQLite and Chroma snapshot if integrity checks fail. Avoid multiple backend workers. |
| TestClient hangs in a restricted environment | Asyncio needs functioning local sockets. Run the suite on a local terminal with loopback enabled. |
