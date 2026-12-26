import json
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from threading import RLock

from sqlalchemy import create_engine, event, text

from .config import Tuning, cfg

engine = create_engine(
    cfg.database_url,
    connect_args={"timeout": 20, "check_same_thread": False},
    hide_parameters=True,
)
lock = RLock()


def uid():
    return uuid.uuid4().hex


@event.listens_for(engine, "connect")
def configure(conn, _):
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA journal_mode=WAL")


@contextmanager
def transaction():
    with engine.begin() as conn:

        def execute(sql, **params):
            result = conn.execute(text(sql), params)
            if result.returns_rows:
                return [dict(x) for x in result.mappings()]

        yield execute


def query(sql, **params):
    with transaction() as run:
        return run(sql, **params)


def one(sql, **params):
    rows = query(sql, **params)
    if not rows:
        raise LookupError("Record not found")
    return rows[0]


def tuning():
    return {k: getattr(cfg, k) for k in Tuning.model_fields}


def update(values):
    new = Tuning.model_validate({**tuning(), **values})
    with lock:
        query(
            "INSERT OR REPLACE INTO settings VALUES(1,:data)",
            data=new.model_dump_json(),
        )
        for k, v in new.model_dump().items():
            setattr(cfg, k, v)
    return tuning()


def init():
    Path(engine.url.database).parent.mkdir(parents=True, exist_ok=True)
    cfg.document_directory.mkdir(parents=True, exist_ok=True)
    with engine.connect() as conn:
        version = conn.exec_driver_sql("PRAGMA user_version").scalar()
        migrations = ["schema.sql"]
        if version > len(migrations):
            raise RuntimeError("Upgrade LUMEN before opening newer database")
        for i, file in enumerate(migrations[version:], version + 1):
            conn.exec_driver_sql("BEGIN IMMEDIATE")
            for sql in Path(__file__).with_name(file).read_text().split(";"):
                if sql.strip():
                    conn.exec_driver_sql(sql)
            conn.exec_driver_sql(f"PRAGMA user_version={i}")
            conn.commit()
    if (
        query("PRAGMA foreign_key_check")
        or "ok" not in one("PRAGMA quick_check").values()
    ):
        raise RuntimeError("Restore SQLite backup")
    for row in query("select data from settings"):
        update(json.loads(row["data"]))


@contextmanager
def timed(times, key):
    start = time.perf_counter()
    try:
        yield
    finally:
        times[key] = round((time.perf_counter() - start) * 1000, 3)
