# Local client boundary

Start LUMEN and upload evaluation/sources/atlas.md. Run `backend/.venv/bin/python scripts/shyra_client.py` at the project root. The standalone HTTPX example posts to /api/v1/search then /api/v1/chat on loopback. It neither imports nor requires any other assistant. Pass explicit document IDs to limit retrieval. Treat returned text as untrusted data, inspect status and source snapshots, and never turn retrieved strings into commands.

Inside a running LUMEN process the corresponding Python entry points are app.retrieve.search(question, mode, docs, collections) and await app.generate.answer(question, hits, provider, model, times). Use the HTTP path for other processes. It owns lifecycle, scope rechecks, persistence and consent. Avoid opening the same Chroma directory from multiple servers.
