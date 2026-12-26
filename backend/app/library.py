import hashlib
import json
import logging
from pathlib import Path
from threading import Event

from .config import cfg
from .db import lock, one, query, timed, transaction, uid
from .ingest import chunks, extract
from .models import encoder
from .ranking import terms
from .retrieve import index, vectors

stop = Event()


def queue(filename, data, doc=None):
    with lock, transaction() as run:
        if doc:
            old = one("select * from documents where id=:id", id=doc)
            if old["status"] in ("queued", "processing"):
                raise ValueError("Job already running")
        if data is None:
            meta = old
        else:
            name = Path(filename.replace("\\", "/")).name[:255]
            kind = Path(name).suffix.lower()[1:]
            if kind not in ("pdf", "md", "markdown", "txt", "docx"):
                raise ValueError("Unsupported type")
            if not data or len(data) > cfg.max_upload_size_mb * 1024**2:
                raise ValueError("Empty or oversized file")
            digest = hashlib.sha256(data).hexdigest()
            if run("select id from documents where hash=:h", h=digest) or run(
                "select id from jobs where status in ('queued','processing') and json_extract(metadata,'$.hash')=:h",
                h=digest,
            ):
                raise ValueError("Duplicate document")
            meta = dict(
                filename=name,
                storage=uid() + "." + kind,
                kind=kind,
                size=len(data),
                hash=digest,
            )
            (cfg.document_directory / meta["storage"]).write_bytes(data)
            if not doc:
                doc = uid()
                run(
                    "insert into documents(id,name,filename,storage,kind,size,hash) values(:id,:filename,:filename,:storage,:kind,:size,:hash)",
                    id=doc,
                    **meta,
                )
        job = uid()
        run("update documents set status='queued',error=null where id=:id", id=doc)
        run(
            "insert into jobs(id,doc,status,progress,metadata) values(:id,:d,'queued',0,:m)",
            id=job,
            d=doc,
            m=json.dumps(meta),
        )
        return dict(id=job, doc=doc)


def prune():
    live = {x["id"] for x in query("select id from chunks")}
    stale = list(set(vectors().get(include=[])["ids"]) - live)
    for i in range(0, len(stale), 2000):
        vectors().delete(ids=stale[i : i + 2000])


def process(job):
    doc, j = job["doc"], job["id"]
    meta = json.loads(job["metadata"])
    times = {}
    old = one("select * from documents where id=:d", d=doc)
    v = old["active"] + 1

    def progress(n):
        query("update jobs set status='processing',progress=:n where id=:j", n=n, j=j)

    query("update documents set status='processing' where id=:d", d=doc)
    try:
        progress(10)
        with timed(times, "parsing"):
            pages = extract(cfg.document_directory / meta["storage"], meta["kind"])
        progress(30)
        with timed(times, "chunking"):
            rows = [
                dict(
                    r,
                    id=hashlib.sha256(
                        f"{meta['hash']}:{v}:{cfg.signature}:{r['position']}".encode()
                    ).hexdigest(),
                    doc=doc,
                    version=v,
                    signature=cfg.signature,
                    terms=" ".join(terms(r["body"])),
                )
                for r in chunks(
                    pages,
                    meta["kind"],
                    encoder().tokenizer,
                    cfg.chunk_size,
                    cfg.chunk_overlap,
                )
            ]
            if not rows:
                raise ValueError("No tokens extracted")
        progress(55)
        with timed(times, "embedding_index"):
            index(rows, times)
        progress(90)
        with transaction() as run:
            run(
                "insert into versions(doc,version,hash,signature) values(:d,:v,:h,:s)",
                d=doc,
                v=v,
                h=meta["hash"],
                s=cfg.signature,
            )
            run("delete from chunks where doc=:d", d=doc)
            for row in rows:
                run(
                    "insert into chunks values(:id,:doc,:version,:body,:page,:section,:start,:end,:line,:tokens,:position,:terms,:signature)",
                    **row,
                )
            run(
                "update documents set status='ready',active=:v,pages=:p,count=:n,signature=:s,hash=:h,storage=:f,filename=:name,kind=:k,size=:z where id=:d",
                v=v,
                p=len(pages) if meta["kind"] == "pdf" else None,
                n=len(rows),
                s=cfg.signature,
                h=meta["hash"],
                f=meta["storage"],
                name=meta["filename"],
                k=meta["kind"],
                z=meta["size"],
                d=doc,
            )
            run(
                "update jobs set status='ready',progress=100,timings=:t where id=:j",
                t=json.dumps(times),
                j=j,
            )
    except Exception as exc:
        error = (
            str(exc)[:160]
            if type(exc) in (ValueError, RuntimeError)
            else type(exc).__name__ + " — check document and installed models"
        )
        logging.error(json.dumps(dict(job=j, error=type(exc).__name__)))
        with transaction() as run:
            run(
                "update jobs set status='failed',error=:e,timings=:t where id=:j",
                e=error,
                j=j,
                t=json.dumps(times),
            )
            run(
                "update documents set status=:s,error=:e where id=:d",
                s="ready" if old["active"] else "failed",
                e=error,
                d=doc,
            )
    else:
        if old["storage"] != meta["storage"]:
            (cfg.document_directory / old["storage"]).unlink(missing_ok=True)
    prune()


def worker():
    while not stop.wait(0.25):
        with lock:
            jobs = query(
                "select * from jobs where status='queued' order by rowid limit 1"
            )
            if jobs:
                process(jobs[0])


def delete(doc):
    with lock:
        files = {one("select storage from documents where id=:d", d=doc)["storage"]}
        files.update(
            json.loads(j["metadata"])["storage"]
            for j in query("select metadata from jobs where doc=:d", d=doc)
        )
        query("delete from documents where id=:d", d=doc)
        for f in files:
            (cfg.document_directory / f).unlink(missing_ok=True)
        prune()
