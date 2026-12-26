"""Local Chrome smoke test. Start and stop only the test workspace."""

import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import httpx
from playwright.sync_api import expect, sync_playwright

root = Path(__file__).resolve().parents[1]
os.chdir(root)
url = "http://127.0.0.1:5173"


def ready(proc):
    for _ in range(100):
        if proc.poll() is not None:
            raise RuntimeError("Startup failed, check .cache/browser.log")
        try:
            if httpx.get(url + "/api/v1/readiness", trust_env=False).is_success:
                # An existing server can answer while the test launcher exits.
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    return
                raise RuntimeError(
                    "Test launcher exited. Refusing to use an existing library."
                )
        except httpx.RequestError:
            pass
        time.sleep(0.5)
    raise TimeoutError("startup")


def check(page):
    expect.set_options(timeout=100000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))

    def click(name):
        page.get_by_role("button", name=name, exact=True).first.click()

    def text(value):
        return page.get_by_text(value, exact=True)

    page.goto(url)
    expect(text("System online")).to_be_visible()
    expect(text("No documents yet")).to_be_visible()
    page.screenshot(path=".cache/home.png")
    click("Knowledge Library")
    file = page.locator("input[type=file]").first
    file.set_input_files("evaluation/sources/atlas.md")
    expect(page.get_by_text("chunks · ready")).to_be_visible()
    file.set_input_files("evaluation/sources/atlas.md")
    expect(page.get_by_text("Duplicate document", exact=False)).to_be_visible()
    click("atlas.md")
    expect(text("2 chunks")).to_be_visible()
    click("Close")
    click("Chat Workspace")
    expect(page.get_by_label("Answering mode")).to_have_value("conversational")
    page.get_by_label("Answering mode").select_option("general")
    expect(page.get_by_label("Method", exact=True)).to_have_count(0)
    page.get_by_label("Answering mode").select_option("strict")
    page.get_by_label("Generation model").select_option("retrieval")
    page.get_by_label("Question").fill("OR-492")
    click("Ask")
    expect(page.locator(".answer .prose")).not_to_contain_text("47 kPa")
    expect(page.locator(".answer blockquote")).to_contain_text("Source excerpt")
    expect(page.locator(".answer blockquote")).to_contain_text("47 kPa")
    page.locator(".answer summary").first.click()
    click("S1 · atlas.md")
    expect(page.locator("mark")).to_contain_text("47 kPa")
    click("Close")

    # Renderer-only fixture. Keep this separate from the real API checks above.
    def formatted(route):
        route.fulfill(
            json=dict(
                id="render",
                conversation="example",
                question="Render Markdown",
                status="answered",
                details={"answer_mode": "strict"},
                answer="**Limit** [S1]\n\n|p|q|\n|---|---|\n|1|2|\n\n$y=x$\n\n```python\nprint(47)\n```",
                sources={"S1": dict(name="test.txt", body="47 kPa", line=1, version=1)},
            )
        )

    page.route("**/api/v1/chat", formatted)
    page.get_by_label("Question").fill("Render Markdown")
    click("Ask")
    for selector in [".prose table", ".prose .katex", ".prose .hljs", ".prose strong"]:
        expect(page.locator(selector).first).to_be_visible()
    click("S1")
    expect(page.locator("mark")).to_contain_text("47 kPa")
    click("Close")
    page.unroute("**/api/v1/chat", formatted)
    click("Retrieval Playground")
    page.get_by_label("Question").fill("OR-492")
    click("Compare")
    expect(page.get_by_text("Fused #", exact=False).first).to_be_visible()
    click("Analytics")
    expect(
        page.locator("article").filter(has_text="Total queries").locator("b")
    ).to_have_text("5")
    expect(page.locator(".recharts-surface").first).to_be_visible()
    click("Evaluation")
    page.locator("input[accept='.jsonl']").set_input_files(
        "evaluation/datasets/starter.jsonl"
    )
    click("Run benchmark")
    expect(text("Failed questions")).to_be_visible()
    click("Settings")
    page.get_by_label("rrf k").fill("61")
    click("Save settings")
    expect(page.get_by_role("heading", name="Knowledge Library")).to_be_visible()
    page.reload()
    expect(text("System online")).to_be_visible()
    click("Chat Workspace")
    expect(page.get_by_label("Answering mode")).to_have_value("strict")
    click("Settings")
    expect(page.get_by_label("rrf k")).to_have_value("61")
    # Model metadata only. A dismissed cloud consent dialog must send no request.
    page.route(
        "**/api/v1/models",
        lambda route: route.fulfill(
            json=dict(
                provider="groq",
                groq=True,
                groq_models=["openai/gpt-oss-120b"],
                groq_model="openai/gpt-oss-120b",
                groq_health="Connected",
                ollama=["qwen2.5:7b"],
                default="qwen2.5:7b",
            )
        ),
    )
    page.evaluate("localStorage.removeItem('model')")
    page.reload()
    click("Chat Workspace")
    selector = page.get_by_label("Generation model")
    expect(selector).to_have_value("groq/openai/gpt-oss-120b")
    attempts = []
    page.on(
        "request", lambda r: attempts.append(r) if r.url.endswith("/chat") else None
    )
    page.once("dialog", lambda dialog: dialog.dismiss())
    page.get_by_label("Question").fill("Do not send")
    click("Ask")
    selector.select_option("qwen2.5:7b")
    page.reload()
    click("Chat Workspace")
    expect(selector).to_have_value("qwen2.5:7b")
    assert not attempts
    assert not errors, errors
    print(
        "Seven pages, empty state, upload, duplicate, chunks, chat, drawer, comparison, analytics, evaluation, preferences passed",
        flush=True,
    )


Path(".cache").mkdir(exist_ok=True)
with tempfile.TemporaryDirectory() as tmp, open(".cache/browser.log", "w") as log:
    env = dict(
        os.environ,
        DATABASE_URL="sqlite:///" + tmp + "/test.db",
        DOCUMENT_DIRECTORY=tmp + "/documents",
        CHROMA_DIRECTORY=tmp + "/chroma",
        GROQ_API_KEY="",
    )
    for restart in [False, True]:
        server = subprocess.Popen(["./start.sh"], env=env, stdout=log, stderr=log)
        try:
            ready(server)
            if restart:
                with httpx.Client(trust_env=False, timeout=120) as c:
                    result = c.post(
                        url + "/api/v1/search",
                        json={"question": "OR-492", "mode": "vector"},
                    ).json()
                    assert "47 kPa" in result["hits"][0]["body"]
                    assert len(c.get(url + "/api/v1/conversations").json()) == 1
                    print("Full process restart passed")
            else:
                with sync_playwright() as p:
                    browser = p.chromium.launch(
                        executable_path=shutil.which("google-chrome")
                        or shutil.which("chromium"),
                        headless=True,
                    )
                    page = browser.new_page(viewport={"width": 1440, "height": 960})
                    page.set_default_timeout(100000)
                    try:
                        check(page)
                    except Exception:
                        page.screenshot(path=".cache/failure.png")
                        raise
                    finally:
                        browser.close()
        finally:
            if server.poll() is None:
                server.terminate()
            server.wait(timeout=40)
