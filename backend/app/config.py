import os
from pathlib import Path
from typing import Literal

from pydantic import Field, PositiveInt, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]
os.environ.update(
    ANONYMIZED_TELEMETRY="False",
    HF_HUB_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
    RAYON_NUM_THREADS="2",
    OMP_NUM_THREADS="4",
    HF_HOME=str(ROOT / ".cache/hf"),
)


class Tuning(BaseSettings):
    chunk_size: int = Field(200, ge=8, le=254)
    chunk_overlap: int = Field(30, ge=0)
    vector_top_k: int = Field(20, ge=1, le=100)
    bm25_top_k: int = Field(20, ge=1, le=100)
    rerank_top_k: int = Field(15, ge=1, le=100)
    final_context_k: int = Field(5, ge=1, le=20)
    rrf_k: int = Field(60, ge=1)

    @model_validator(mode="after")
    def check(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("Overlap must be smaller than chunk size")
        return self


class Config(Tuning):
    model_config = SettingsConfigDict(
        env_file=ROOT / "backend/.env", hide_input_in_errors=True
    )
    app_name: str = "LUMEN"
    app_env: str = "local"
    database_url: str = Field(
        "sqlite:///../data/database/lumen.db", pattern=r"^sqlite:///"
    )
    document_directory: Path = ROOT / "data/documents"
    chroma_directory: Path = ROOT / "data/chroma"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    embedding_revision: str = Field(
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", pattern=r"^[a-f0-9]{40}$"
    )
    reranker_revision: str = Field(
        "233902d25c440f23af6f7d6e94d2946bac0bee0a", pattern=r"^[a-f0-9]{40}$"
    )
    llm_provider: Literal["ollama", "groq", "retrieval"] = "groq"
    ollama_base_url: str = Field(
        "http://127.0.0.1:11434", pattern=r"^http://(localhost|127\.0\.0\.1):[0-9]+$"
    )
    ollama_model: str = "qwen2.5:7b"
    groq_api_key: SecretStr = SecretStr("")
    groq_model: str = "openai/gpt-oss-120b"
    cloud_processing_enabled: bool = False
    groq_timeout: float = Field(90, gt=0)
    ollama_timeout: float = Field(300, gt=0)
    connect_timeout: float = Field(5, gt=0)
    groq_read_timeout: float = Field(45, gt=0)
    ollama_read_timeout: float = Field(180, gt=0)
    summary_timeout: float = Field(1800, gt=0)
    groq_context_window: int = Field(6000, ge=2048, le=131072)
    groq_output_tokens: int = Field(1200, ge=128, le=16384)
    groq_definition_budget: tuple[PositiveInt, PositiveInt] = (1200, 400)
    groq_concept_budget: tuple[PositiveInt, PositiveInt] = (1800, 700)
    groq_comparison_budget: tuple[PositiveInt, PositiveInt] = (2500, 1000)
    groq_technical_budget: tuple[PositiveInt, PositiveInt] = (3000, 1200)
    groq_summary_budget: tuple[PositiveInt, PositiveInt] = (4500, 1200)
    groq_tokens_per_minute: PositiveInt = 6000
    max_upload_size_mb: int = Field(25, ge=1, le=200)
    # Accept legacy dotenv files without applying their former shared deadline.
    request_timeout: int | None = Field(None, gt=0, exclude=True)
    log_level: Literal["INFO", "DEBUG", "WARNING", "ERROR"] = "INFO"
    batch_size: int = Field(16, ge=1, le=128)
    query_expansion: bool = True
    local_diagnostics: bool = False
    output_tokens: int = Field(768, ge=128, le=4096)
    context_window: int = Field(4096, ge=2048, le=32768)

    @property
    def signature(self):
        return f"{self.embedding_model}@{self.embedding_revision}:{self.chunk_size}:{self.chunk_overlap}"


cfg = Config()
