"""Standalone localhost example. Start LUMEN and index a document first."""

import httpx


def ask(question, docs=()):
    with httpx.Client(
        base_url="http://127.0.0.1:8000/api/v1/", trust_env=False, timeout=150
    ) as client:
        query = {"question": question, "docs": list(docs), "mode": "hybrid"}
        hits = client.post("search", json=query).raise_for_status().json()["hits"]
        reply = (
            client.post("chat", json={**query, "provider": "ollama"})
            .raise_for_status()
            .json()
        )
        return hits, reply


if __name__ == "__main__":
    hits, reply = ask("What is the pressure limit for OR-492?")
    print(len(hits), reply["status"], reply["answer"])
