import time

from fastapi.testclient import TestClient

from app.main import app


def upload(client, name, data):
    response = client.post("/api/v1/documents/upload", files={"files": (name, data)})
    assert response.status_code == 200, response.text
    item = response.json()[0]
    for _ in range(600):
        job = client.get("/api/v1/jobs/" + item["id"]).json()
        if job["status"] in ("ready", "failed"):
            return job
        time.sleep(0.1)
    raise AssertionError("job timeout")


def test_live():
    with TestClient(app) as c:
        j = upload(
            c, "test.txt", b"The OR-492 controller has a maximum pressure of 47 kPa."
        )
        assert j["status"] == "ready", j
        for mode in ("bm25", "vector", "hybrid", "rerank"):
            r = c.post("/api/v1/search", json={"question": "OR-492", "mode": mode})
            assert (
                r.status_code == 200 and r.json()["hits"] and not r.json()["warning"]
            ), r.text
        c.delete("/api/v1/documents/" + j["doc"])


def wait(c, response):
    assert response.status_code == 200, response.text
    for _ in range(300):
        job = c.get("/api/v1/jobs/" + response.json()["id"]).json()
        if job["status"] in ("ready", "failed"):
            return job["status"]
        time.sleep(0.05)
    raise AssertionError("timeout")


def test_documents():
    import io

    import pymupdf
    import pytest
    from docx import Document

    from app.main import Chat, persist, scope

    base = "/api/v1/"
    with TestClient(app) as c:
        for file in [("a.txt", b""), ("bad.exe", b"abc")]:
            assert (
                c.post(base + "documents/upload", files={"files": file}).status_code
                == 400
            )
        assert upload(c, "bad.pdf", b"notpdf")["status"] == "failed"
        pdf = pymupdf.open()
        page = pdf.new_page()
        assert "OCR" in upload(c, "blank.pdf", pdf.tobytes())["error"]
        page.insert_text((50, 50), "Copper is a conductor.")
        word = Document()
        word.add_paragraph("Apple trees grow in orchards.")
        buf = io.BytesIO()
        word.save(buf)
        data = b"# Places\nParis is in France."
        ids = []
        for name, content in [
            ("manual.pdf", pdf.tobytes()),
            ("fruit.docx", buf.getvalue()),
            ("../places.md", data),
        ]:
            job = upload(c, name, content)
            assert job["status"] == "ready", job
            ids.append(job["doc"])
            assert c.get(base + "documents/" + ids[-1] + "/preview").json()[0]
        assert (
            c.post(
                base + "documents/upload", files={"files": ("copy.txt", data)}
            ).status_code
            == 400
        )
        col = c.post(base + "collections", json={"name": "Places"}).json()["id"]
        c.post(base + "collections/" + col + "/" + ids[-1])
        spec = dict(question="Copper conductor", collections=[col])
        assert (
            c.post(base + "search", json={**spec, "mode": "bm25"}).json()["hits"] == []
        )
        assert (
            c.post(base + "search", json={**spec, "docs": [ids[0]]}).json()["hits"]
            == []
        )
        msg = c.post(base + "chat", json=spec).json()
        assert msg["sources"]["S1"]["doc"] == ids[-1]
        assert (
            c.post(base + "chat", json={**spec, "provider": "groq"}).status_code == 403
        )
        q = Chat(**spec)
        key = scope(q)
        path = base + "documents/" + ids[-1]
        assert wait(c, c.post(path + "/reindex")) == "ready"
        with pytest.raises(ValueError):
            persist(q, key, ("x", {}, "answered", None, 0), {})
        assert (
            wait(
                c,
                c.post(
                    path + "/replace", files={"file": ("new.txt", b"Rome is in Italy.")}
                ),
            )
            == "ready"
        )
        assert (
            wait(c, c.post(path + "/replace", files={"file": ("bad2.pdf", b"notpdf2")}))
            == "failed"
        )
        assert c.get(path).json()["active"] == 3
    with TestClient(app) as c:
        assert "Rome" in c.post(base + "search", json=spec).json()["hits"][0]["body"]
        assert (
            c.get(base + "conversations/" + msg["conversation"]).json()[0]["sources"][
                "S1"
            ]["version"]
            == 1
        )
        c.delete(path)
        assert c.post(base + "chat", json=spec).json()["status"] == "insufficient"
        assert c.get(base + "analytics/overview").json()["summary"]["Failed"] > 0


def test_version_filter_and_dashboard():
    base = "/api/v1/"
    with TestClient(app) as c:
        j = upload(c, "ocean.txt", b"Seawater contains dissolved salt.")
        assert j["status"] == "ready"
        doc = j["doc"]
        assert c.get(base + "documents/" + doc + "/chunks").json()[0]["version"] == 1
        assert c.get(base + "models").status_code == 200
        spec = dict(question="What is in seawater?", docs=[doc])
        before = c.get(base + "settings").json()
        try:
            assert (
                c.patch(base + "settings", json={"chunk_size": 150}).status_code == 200
            )
            assert c.post(base + "search", json=spec).json()["hits"] == []
        finally:
            c.patch(base + "settings", json=before)
        assert c.post(base + "search", json=spec).json()["hits"][0]["doc"] == doc
        payload = {
            "records": [
                dict(
                    id=1,
                    split="dev",
                    question=spec["question"],
                    expected="salt",
                    category="semantic",
                    evidence=[dict(file="ocean.txt", text="salt")],
                )
            ],
            "split": "dev",
            "mode": "all",
        }
        response = c.post(base + "evaluation/run", json=payload)
        assert response.status_code == 200, response.text
        saved = c.get(base + "evaluation/results").json()[0]
        assert saved["summary"]["vector"]["Hit@1"] == 1
        assert "seawater" in saved["csv"]
        c.delete(base + "documents/" + doc)


def test_local_boundary(monkeypatch):
    from pydantic import SecretStr

    from app.config import cfg

    monkeypatch.setattr(cfg, "groq_api_key", SecretStr("test-only-credential"))
    with TestClient(app) as c:
        for path in ["settings", "models", "analytics/overview"]:
            r = c.get("/api/v1/" + path)
            assert r.status_code == 200 and r.headers["x-request-id"]
            assert "test-only-credential" not in r.text
        rejected = c.post(
            "/api/v1/chat",
            headers={"Origin": "https://unrelated.example"},
            json={"question": "test"},
        )
        assert rejected.status_code == 403
        r = c.patch("/api/v1/settings", json={"groq_api_key": "overridden"})
        assert r.status_code == 422
        assert cfg.groq_api_key.get_secret_value() == "test-only-credential"


def test_offline_excerpt_and_source_followup(monkeypatch):
    import httpx

    from app import generate

    with TestClient(app) as client:
        doc = upload(
            client,
            "offline.txt",
            b"The RX-341 controller supports a pressure of 53 kPa.",
        )["doc"]
        question = dict(
            question="What pressure does RX-341 support?",
            docs=[doc],
            answer_mode="strict",
            mode="bm25",
        )

        async def timeout(*args, **kwargs):
            raise httpx.ReadTimeout("simulated")

        monkeypatch.setattr(generate.httpx.AsyncClient, "post", timeout)
        for provider in ("retrieval", "ollama"):
            response = client.post(
                "/api/v1/chat", json=dict(question, provider=provider)
            ).json()
            preview = response["details"]["excerpt"]
            assert preview["text"] in response["sources"][preview["source"]]["body"]
            assert "53 kPa" in preview["text"] and "53 kPa" not in response["answer"]
            if provider == "ollama":
                assert (
                    response["status"] == "unavailable"
                    and response["details"]["generation_warning"]
                    == "Provider timed out"
                )
            else:
                assert response["status"] == "excerpts"
            follow = client.post(
                "/api/v1/chat",
                json=dict(
                    question,
                    question="Cite the source of your answer.",
                    conversation=response["conversation"],
                ),
            ).json()
            assert (
                "offline.txt" in follow["answer"]
                and follow["details"]["generation"]["model_calls"] == 0
            )
        client.delete("/api/v1/documents/" + doc)
