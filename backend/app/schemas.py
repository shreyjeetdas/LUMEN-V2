"""Stable API fields. Extra score and provenance fields remain available."""

from pydantic import BaseModel, ConfigDict


class Item(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str


class Named(Item):
    name: str


class Document(Named):
    filename: str
    storage: str
    kind: str
    size: int
    hash: str
    created: str
    status: str
    pages: int | None
    count: int
    active: int
    error: str | None
    signature: str | None


class Queued(Item):
    doc: str


class Job(Queued):
    status: str
    progress: int
    error: str | None
    timings: str | None


class Chunk(Queued):
    version: int
    body: str
    page: int | None
    section: str
    start: int
    end: int
    line: int
    tokens: int
    position: int
    signature: str


class Passage(Chunk):
    rank: int
    name: str
    filename: str


class Models(BaseModel):
    ollama: list[str]
    groq: bool
    groq_models: list[str]
    groq_health: str
    groq_model: str
    default: str
    provider: str


class Analytics(BaseModel):
    summary: dict[str, int | float | None]
    stages: list[dict[str, str | float]]
    models: dict[str, int]
    modes: dict[str, int]


class Run(Item):
    count: int
    dataset: str
    split: str
    created: str
    summary: dict[str, dict[str, float | None]]
    results: list[dict]
    csv: str
