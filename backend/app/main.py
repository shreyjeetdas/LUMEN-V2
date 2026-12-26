import asyncio
import contextlib
import json
import logging
import time
from contextlib import asynccontextmanager
from threading import Thread
from typing import Any, Literal

from chromadb.errors import ChromaError
from fastapi import APIRouter, FastAPI, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.exc import IntegrityError
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import generate, inference, library, schemas, summary
from .config import ROOT, Tuning, cfg
from .db import init, lock, one, query, timed, transaction, tuning, uid, update
from .evaluate import Benchmark, benchmark, previous
from .inference import direct_stream
from .intent import classify, reference_text
from .retrieve import active, corpus, search, vectors

logging.basicConfig(level=cfg.log_level, format="%(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)


@asynccontextmanager
async def lifespan(app):
    init()
    library.prune()
    present = set(vectors().get(include=[])["ids"])
    for row in query("select id,doc from chunks"):
        if row["id"] not in present:
            query(
                "update documents set signature='',error='Missing vector. Reindex.' where id=:d",
                d=row["doc"],
            )
    query("update jobs set status='queued' where status='processing'")
    library.stop.clear()
    thread = Thread(target=library.worker, daemon=True)
    thread.start()
    yield
    library.stop.set()
    thread.join()


app = FastAPI(title=cfg.app_name, lifespan=lifespan)
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
)
origins = [
    "http://" + h + ":" + p
    for h in ("localhost", "127.0.0.1")
    for p in ("5173", "8000")
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["GET", "POST", "DELETE", "PATCH"],
    allow_headers=["Content-Type"],
)
api = APIRouter(prefix="/api/v1")
Record = dict[str, Any]


class Name(BaseModel):
    name: str = Field(min_length=1, max_length=180)


class Scope(BaseModel):
    docs: list[str] = []
    collections: list[str] = []


class Question(Scope):
    expand: bool | None = None
    question: str = Field(min_length=1, max_length=3000)
    mode: Literal["bm25", "vector", "hybrid", "rerank"] = "hybrid"


class Chat(Question):
    answer_mode: Literal["conversational", "strict", "general"] = "conversational"
    conversation: str | None = None
    provider: Literal["retrieval", "ollama", "groq"] = "retrieval"
    consent: bool = False
    model: str = Field("", max_length=100)


class SearchResult(BaseModel):
    diagnostics: Record
    hits: list[schemas.Passage]
    timings: dict[str, float]
    warning: str | None


class Reply(BaseModel):
    id: str
    conversation: str
    question: str
    answer: str
    status: str
    sources: dict[str, schemas.Passage]
    details: Record


class Options(Tuning):
    model_config = ConfigDict(extra="forbid")


@app.middleware("http")
async def requests(req: Request, call_next):
    start = time.perf_counter()
    rid = req.state.id = uid()
    try:
        if req.headers.get("origin") and req.headers["origin"] not in origins:
            raise PermissionError()
        if (
            int(req.headers.get("content-length", "0"))
            > (cfg.max_upload_size_mb + 1) * 1024**2
        ):
            raise ValueError("Request too large")
        response = await call_next(req)
    except Exception as e:
        code = (
            404
            if isinstance(e, LookupError)
            else 403
            if isinstance(e, PermissionError)
            else 400
            if isinstance(e, (ValueError, IntegrityError))
            else 500
        )
        detail = (
            str(e)
            if type(e) in (LookupError, ValueError)
            else "Duplicate record"
            if isinstance(e, IntegrityError)
            else "Request failed. Check inputs and local model installation."
        )
        logging.error(json.dumps(dict(request=rid, error=type(e).__name__)))
        response = JSONResponse({"error": detail, "request": rid}, code)
    response.headers["X-Request-ID"] = rid
    logging.info(
        json.dumps(
            dict(
                request=rid,
                status=response.status_code,
                ms=round((time.perf_counter() - start) * 1000, 2),
            )
        )
    )
    return response


@app.exception_handler(RequestValidationError)
async def invalid(req, e):
    return JSONResponse(
        dict(error="Invalid input: " + e.errors()[0]["msg"], request=req.state.id), 422
    )


@api.get("/health")
def health() -> Record:
    return {"ok": True}


@api.get("/readiness")
def readiness() -> Record:
    return {
        "database": one("select 1 as ok")["ok"],
        "embedding": (
            ROOT / "data/models" / cfg.embedding_revision / "model.safetensors"
        ).exists(),
    }


@api.get("/models")
async def models() -> schemas.Models:
    return await generate.models()


@api.get("/settings")
def settings() -> Record:
    return tuning()


@api.patch("/settings")
def save(options: Options) -> Record:
    return update(options.model_dump(exclude_unset=True))


@api.post("/documents/upload")
def upload(files: list[UploadFile]) -> list[schemas.Queued]:
    return [
        library.queue(f.filename, f.file.read(cfg.max_upload_size_mb * 1024**2 + 1))
        for f in files
    ]


@api.post("/documents/{id}/replace")
def replace(id: str, file: UploadFile) -> schemas.Queued:
    return library.queue(
        file.filename, file.file.read(cfg.max_upload_size_mb * 1024**2 + 1), id
    )


@api.get("/documents")
def documents() -> list[schemas.Document]:
    rows = query("select * from documents order by rowid desc")
    for r in rows:
        r["collections"] = [
            x["collection"]
            for x in query("select collection from members where doc=:d", d=r["id"])
        ]
        r["progress"] = one(
            "select progress from jobs where doc=:d order by rowid desc limit 1",
            d=r["id"],
        )["progress"]
        if r["status"] == "ready" and r["signature"] != cfg.signature:
            r["status"] = "reindex required"
    return rows


@api.get("/documents/{id}")
def document(id: str) -> schemas.Document:
    return one("select * from documents where id=:d", d=id)


@api.get("/documents/{id}/chunks")
def passages(id: str) -> list[schemas.Chunk]:
    return query("select * from chunks where doc=:d order by position", d=id)


@api.get("/documents/{id}/preview")
def preview(id: str) -> list[str]:
    r = document(id)
    return library.extract(cfg.document_directory / r["storage"], r["kind"])


@api.delete("/documents/{id}")
def remove(id: str):
    library.delete(id)


@api.post("/documents/{id}/reindex")
def reindex(id: str) -> schemas.Queued:
    return library.queue("", None, id)


@api.patch("/documents/{id}")
def edit(id: str, name: Name):
    query("update documents set name=:name where id=:d", name=name.name, d=id)


@api.get("/jobs/{id}")
def job(id: str) -> schemas.Job:
    return one("select * from jobs where id=:id", id=id)


@api.get("/collections")
def collections() -> list[schemas.Named]:
    return query("select * from collections order by name")


@api.post("/collections")
def create(name: Name) -> schemas.Item:
    id = uid()
    query("insert into collections values(:i,:n)", i=id, n=name.name)
    return dict(id=id)


@api.delete("/collections/{id}")
def drop(id: str):
    with lock:
        query("delete from collections where id=:d", d=id)


@api.post("/collections/{id}/{doc}")
def join(id: str, doc: str):
    with lock:
        query("insert or ignore into members values(:d,:i)", i=id, d=doc)


@api.delete("/collections/{id}/{doc}")
def leave(id: str, doc: str):
    with lock:
        query("delete from members where doc=:d and collection=:i", d=doc, i=id)


@api.get("/conversations")
def conversations() -> list[schemas.Named]:
    return query("select * from conversations order by rowid desc")


@api.post("/conversations")
def new(name: Name) -> schemas.Item:
    id = uid()
    query("insert into conversations(id,name) values(:id,:name)", id=id, name=name.name)
    return dict(id=id)


@api.patch("/conversations/{id}")
def rename(id: str, name: Name):
    query("update conversations set name=:n where id=:i", n=name.name, i=id)


@api.delete("/conversations/{id}")
def forget(id: str):
    query("delete from conversations where id=:i", i=id)


@api.get("/conversations/{id}")
def history(id: str) -> list[Reply]:
    messages = query(
        "select * from messages where conversation=:i order by rowid", i=id
    )
    for m in messages:
        m["sources"] = {
            x["source"]: json.loads(x["data"])
            for x in query("select * from citations where message=:i", i=m["id"])
        }
        m["details"] = json.loads(m["details"])
    return messages


def scope(q):
    if q.answer_mode == "general":
        return "general"
    return json.dumps(
        sorted((r["id"], r["active"]) for r in active(q.docs, q.collections))
    )


def retrieve_chat(q, times, progress=None):
    import re

    if q.answer_mode == "general":
        past = (
            query(
                "select question,answer from messages where conversation=:i and scope='general' order by rowid desc limit 3",
                i=q.conversation,
            )
            if q.conversation
            else []
        )
        history = "\n".join(
            "User: " + r["question"][:160] + "\nAssistant: " + r["answer"][:320]
            for r in reversed(past)
        )
        return (
            "general",
            q.question,
            dict(hits=[], warning=None, history=history, diagnostics={}),
        )
    with lock:
        key = scope(q)
        question = q.question
        if re.fullmatch(
            r"\s*(?:please )?(?:cite|show|give|list) (?:me )?(?:the )?sources?(?: (?:of|for) (?:your|the|that|this|previous) (?:answer|response))?[?.! ]*",
            question,
            re.I,
        ):
            previous = query(
                "select id,status,details from messages where conversation=:c and scope=:s order by rowid desc limit 1",
                c=q.conversation,
                s=key,
            )
            links = {}
            preview = (
                json.loads(previous[0]["details"] or "{}").get("excerpt")
                if previous
                else None
            )
            if previous and (
                preview or previous[0]["status"] in ("answered", "partial")
            ):
                for citation in query(
                    "select source,data from citations where message=:m",
                    m=previous[0]["id"],
                ):
                    if not preview or citation["source"] == preview["source"]:
                        links[citation["source"]] = json.loads(citation["data"])
            return (
                key,
                question,
                dict(
                    hits=list(links.values()),
                    warning=None,
                    diagnostics={},
                    previous_sources=links,
                ),
            )
        if q.provider != "retrieval" and "summary" in classify(question):
            with timed(times, "retrieval"):
                rows = list(corpus(q.docs, q.collections).values())
                if (
                    len({r["doc"] for r in rows}) > 1
                    and not q.docs
                    and not q.collections
                ):
                    raise ValueError("Select the paper or collection to summarize.")
                return (
                    key,
                    question,
                    dict(
                        hits=[dict(r, rank=i) for i, r in enumerate(rows, 1)],
                        warning=None,
                        summary=bool(rows),
                        diagnostics={"document_chunks": len(rows)},
                    ),
                )
        # A demonstrative modifying a named subject doesn't require prior questions.
        followup = r"\b(it|that|again|second|previous|they|those|this|them|its)\b"
        if q.answer_mode == "strict":
            followup = (
                r"\b(it|that|again|second|previous|they|those|this(?!\s+\w)|them|its)\b"
            )
        if q.conversation and re.search(
            followup,
            reference_text(question),
            re.IGNORECASE,
        ):
            past = query(
                "select question from messages where conversation=:i and scope=:s order by rowid desc limit 2",
                i=q.conversation,
                s=key,
            )
            question = (
                " ".join(r["question"][:160] for r in reversed(past)) + " " + question
            )
        try:
            data = search(
                question,
                q.mode,
                q.docs,
                q.collections,
                times=times,
                expand=q.expand,
                progress=progress,
                strict_question=q.question
                if q.answer_mode == "strict" and q.provider != "retrieval"
                else None,
            )
        except (ChromaError, OSError, RuntimeError, ValueError, ImportError) as exc:
            if q.answer_mode != "strict":
                raise
            data = dict(
                hits=[],
                warning="Retrieval failed",
                diagnostics={},
                retrieval_error=type(exc).__name__,
            )
        return key, question, data


def persist(q, key, result, details):
    body, links, status, warning, omitted = result
    with lock, transaction() as run:
        if scope(q) != key:
            raise ValueError("Document selection changed. Ask again.")
        conv = q.conversation or uid()
        if not q.conversation:
            run(
                "insert into conversations(id,name) values(:id,:n)",
                id=conv,
                n=q.question[:64],
            )
        item = dict(
            id=uid(),
            conversation=conv,
            question=q.question,
            answer=body,
            status=status,
            scope=key,
        )
        details.update(generation_warning=warning, omitted=omitted)
        run(
            "insert into messages(id,conversation,question,answer,status,scope,details) values(:id,:conversation,:question,:answer,:status,:scope,:details)",
            **item,
            details=json.dumps(details),
        )
        for source, row in links.items():
            one("select id from chunks where id=:id", id=row["id"])
            run(
                "insert into citations values(:m,:s,:d)",
                m=item["id"],
                s=source,
                d=json.dumps(row),
            )
        return dict(**item, sources=links, details=details)


@asynccontextmanager
async def measurement(req, q, model):
    start = time.perf_counter()
    times = {}
    state = {"status": "failed"}
    try:
        yield times, state
    finally:
        times["total"] = round((time.perf_counter() - start) * 1000, 3)
        await run_in_threadpool(
            query,
            "insert into metrics(id,mode,model,status,timings) values(:i,:m,:l,:s,:t)",
            i=req.state.id,
            m=q.mode,
            l=model,
            s=state["status"],
            t=json.dumps(times),
        )


@api.post("/search")
async def find(q: Question, req: Request) -> SearchResult:
    async with measurement(req, q, "retrieval") as (times, state):
        data = await run_in_threadpool(
            search,
            q.question,
            q.mode,
            q.docs,
            q.collections,
            times=times,
            expand=q.expand,
        )
        state["status"] = "success"
        return data


gates = {name: asyncio.Semaphore(1) for name in ("ollama", "groq")}


@api.post("/chat", response_model=Reply)
async def chat(q: Chat, req: Request):
    if q.provider == "groq" and (not q.consent or not cfg.cloud_processing_enabled):
        async with measurement(req, q, cfg.groq_model):
            raise PermissionError()
    if "application/x-ndjson" not in req.headers.get("accept", ""):
        return await run_chat(q, req)

    async def events():
        queue = asyncio.Queue()

        token = direct_stream.set(
            queue.put_nowait if q.answer_mode == "general" else None
        )
        task = asyncio.create_task(run_chat(q, req, queue.put_nowait))
        direct_stream.reset(token)
        last = time.monotonic()
        try:
            while not task.done() or not queue.empty():
                if queue.empty():
                    await asyncio.wait([task], timeout=0.15)
                while not queue.empty():
                    event = queue.get_nowait()
                    yield (
                        json.dumps(
                            event if isinstance(event, dict) else {"stage": event}
                        )
                        + "\n"
                    )
                    last = time.monotonic()
                if time.monotonic() - last > 5:
                    yield "\n"
                    last = time.monotonic()
            result = Reply.model_validate(await task)
            yield json.dumps({"result": result.model_dump()}) + "\n"
        except Exception as exc:
            message = (
                str(exc)
                if type(exc) is ValueError
                else "Request failed. Check provider settings."
            )
            yield json.dumps({"error": message}) + "\n"
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    return StreamingResponse(
        events(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


async def run_chat(q, req, notify=None):
    start = time.perf_counter()
    progress = notify or (lambda stage: None)
    progress("Understanding question")
    model = {
        "retrieval": "retrieval",
        "groq": q.model if q.model and q.model != "groq" else cfg.groq_model,
        "ollama": q.model or cfg.ollama_model,
    }[q.provider]
    async with measurement(req, q, model) as (times, state):
        loop = asyncio.get_running_loop()
        if q.answer_mode != "general":
            progress("Retrieving documents")
        key, question, data = await run_in_threadpool(
            retrieve_chat,
            q,
            times,
            lambda stage: loop.call_soon_threadsafe(progress, stage),
        )
        times["query_processing"] = round(
            max(0, 1000 * (time.perf_counter() - start) - times.get("retrieval", 0)), 3
        ) + times.get("planning", 0)
        diag = dict(provider=q.provider, model=model, model_calls=0, retries=0)

        async def infer():
            if "retrieval_error" in data:
                diag.update(
                    failure_stage="retrieval", exception=data["retrieval_error"]
                )
                return (
                    "Document retrieval failed. Check the index and retrieval models.",
                    {},
                    "unavailable",
                    "Retrieval failed",
                    0,
                )
            if "previous_sources" in data:
                links = data["previous_sources"]
                if not links:
                    return (
                        "There is no earlier cited answer for this document selection.",
                        {},
                        "insufficient",
                        None,
                        0,
                    )
                lines = []
                for source, row in links.items():
                    location = (
                        f"page {row['page']}" if row["page"] else f"line {row['line']}"
                    )
                    lines.append(f"- {row['filename']} · {location} [{source}]")
                return "\n".join(lines), links, "answered", None, 0
            if q.provider == "groq":
                with timed(times, "catalog"):
                    available, health = await generate.catalog()
                if model not in available:
                    diag.update(
                        failure_stage="model discovery", exception="ModelUnavailable"
                    )
                    if health == "Rate limited":
                        diag.update(
                            exception="RequestLimit", **inference.quota.cooldown()
                        )
                    links = {
                        f"S{i}": r
                        for i, r in enumerate(data["hits"][: cfg.final_context_k], 1)
                    }
                    return (
                        "Groq could not generate an answer. Choose another model or open Sources.",
                        links,
                        "unavailable",
                        health if not available else "Model unavailable",
                        0,
                    )
            if data.get("summary"):
                return await summary.summarize(
                    question,
                    data["hits"],
                    q.provider,
                    model,
                    times,
                    diag,
                    progress,
                    mode=q.answer_mode,
                )
            return await generate.answer(
                question,
                data["hits"],
                q.provider,
                model,
                times,
                mode=q.answer_mode,
                diagnostics=diag,
                history=data.get("history", ""),
                progress=progress,
            )

        async def gated():
            if q.provider == "retrieval" or "previous_sources" in data:
                return await infer()
            if gates[q.provider].locked():
                progress("Waiting for provider")
            gate = gates[q.provider]
            try:
                with timed(times, "queue"):
                    await asyncio.wait_for(
                        gate.acquire(),
                        timeout=cfg.groq_timeout
                        if q.provider == "groq"
                        else cfg.ollama_timeout,
                    )
            except TimeoutError:
                diag.update(failure_stage="queue", exception="TimeoutError")
                return (
                    "Provider is busy.",
                    {
                        f"S{i}": r
                        for i, r in enumerate(data["hits"][: cfg.final_context_k], 1)
                    },
                    "unavailable",
                    "Try again later.",
                    0,
                )
            try:
                return await infer()
            finally:
                gate.release()

        task = asyncio.create_task(gated())
        try:
            while not task.done():
                if not notify and await req.is_disconnected():
                    raise ValueError("Cancelled")
                await asyncio.wait([task], timeout=0.2)
            result = await task
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        if data.get("summary") and result[2] not in ("answered", "partial"):
            text, links, status, warning, omitted = result
            result = (
                text,
                dict(list(links.items())[: cfg.final_context_k]),
                status,
                warning,
                omitted,
            )
        progress("Preparing final answer")
        times["total"] = round((time.perf_counter() - start) * 1000, 3)
        # Opt-in raw output is ephemeral and never written to SQLite or logs.
        raw_outputs = [a.pop("raw_output", None) for a in diag.get("attempts", [])]
        data["diagnostics"]["scores"] = [
            {
                k: r[k]
                for k in (
                    "rank",
                    "cosine",
                    "bm25",
                    "rrf",
                    "rerank",
                    "boost",
                    "adjusted_rerank",
                )
                if k in r
            }
            for r in data["hits"]
            if not data.get("summary")
        ]
        item = await run_in_threadpool(
            persist,
            q,
            key,
            result,
            dict(
                model=model,
                mode=None if q.answer_mode == "general" else q.mode,
                answer_mode=q.answer_mode,
                generation=diag,
                excerpt=generate.excerpt(q.question, result[1])
                if result[2] in ("excerpts", "unavailable") and not data.get("summary")
                else None,
                retrieval=data["diagnostics"],
                warning=data["warning"],
                timings=times,
            ),
        )
        if any(raw_outputs):
            item["details"]["raw_output"] = raw_outputs
        state["status"] = item["status"]
        return item


@api.post("/evaluation/run")
def evaluate(spec: Benchmark) -> schemas.Run:
    return benchmark(spec)


@api.get("/evaluation/results")
def evaluations() -> list[schemas.Run]:
    return previous()


@api.get("/analytics/overview")
@api.get("/analytics/performance")
@api.get("/analytics/retrieval")
def analytics() -> schemas.Analytics:
    from collections import Counter, defaultdict

    import numpy as np

    rows = query("select * from metrics")
    stages = defaultdict(list)
    for r in rows:
        times = json.loads(r["timings"])
        for stage in ["generation", "validation"]:
            parts = [v for k, v in times.items() if k.startswith(stage)]
            if parts:
                times[stage] = sum(parts)
        for key, val in times.items():
            if not key[-1].isdigit():
                stages[key].append(val)
    total = stages["total"]

    def pct(n):
        return round(float(np.percentile(total, n)), 2) if total else None

    status = Counter(r["status"] for r in rows)
    return dict(
        summary={
            "Total queries": len(rows),
            "Successful": len(rows) - status["failed"],
            "Failed": status["failed"],
            "Insufficient": status["insufficient"],
            "Mean ms": round(float(np.mean(total)), 2) if total else None,
            "P50 ms": pct(50),
            "P95 ms": pct(95),
        },
        stages=[
            dict(stage=k, ms=round(float(np.mean(v)), 2))
            for k, v in stages.items()
            if v and k != "total"
        ],
        models=Counter(r["model"] for r in rows),
        modes=Counter(r["mode"] for r in rows),
    )


app.include_router(api)
