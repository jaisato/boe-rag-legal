from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "BOE RAG Legal"
    app_env: str = "development"
    log_level: str = "INFO"
    host: str = "0.0.0.0"
    port: int = 8000
    data_dir: Path = Path("data")
    config_dir: Path = Path("configs")
    api_key: str = ""
    admin_api_key: str = ""
    cors_origins: str = "http://localhost:8000,http://127.0.0.1:8000"

    boe_base_url: str = "https://www.boe.es"
    boe_user_agent: str = "boe-rag-legal/1.0 (+https://example.invalid/contacto)"
    boe_request_timeout: float = 45.0
    boe_request_interval_seconds: float = 0.35
    boe_max_retries: int = 4
    boe_verify_tls: bool = True
    boe_sumario_cache_ttl_seconds: float = 3600.0
    boe_catalog_cache_ttl_seconds: float = 900.0
    boe_consolidated_cache_ttl_seconds: float = 21600.0

    embedding_provider: Literal["sentence_transformers", "hash"] = "sentence_transformers"
    embedding_model: str = "BAAI/bge-m3"
    embedding_dimension: int = 1024
    embedding_device: str = "auto"
    embedding_batch_size: int = 16
    embedding_normalize: bool = True
    model_cache_dir: Path = Path("data/models")

    vector_backend: Literal["qdrant", "pgvector", "memory"] = "qdrant"
    collection_name: str = "boe_legal_chunks"
    vector_batch_size: int = 128

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_prefer_grpc: bool = False
    qdrant_timeout: float = 45.0

    postgres_dsn: str = "postgresql://boe:boe@localhost:5432/boe_rag"
    postgres_min_pool_size: int = 1
    postgres_max_pool_size: int = 10
    pgvector_hnsw_m: int = 16
    pgvector_hnsw_ef_construction: int = 128

    chunk_size_words: int = 420
    chunk_overlap_words: int = 70
    min_chunk_words: int = 35
    retrieval_top_k: int = 8
    retrieval_candidate_k: int = 30
    lexical_rerank_weight: float = 0.25
    reranker_model: str = ""
    reranker_device: str = "auto"

    llm_provider: Literal["none", "ollama", "openai_compatible"] = "none"
    llm_model: str = "qwen3:8b"
    llm_base_url: str = "http://localhost:11434"
    llm_api_key: str = ""
    llm_timeout: float = 180.0
    llm_temperature: float = 0.1
    llm_max_context_chars: int = 24000
    # Si el LLM falla (caído, timeout, 5xx, respuesta vacía o mal formada) se
    # responde con el extracto literal en vez de un 500. False = propagar el error.
    llm_fallback_extractive: bool = True

    ocr_backend: Literal["auto", "off", "tesseract", "paddle"] = "auto"
    ocr_languages: str = "spa+eng"
    ocr_min_text_chars_per_page: int = 80
    ocr_dpi: int = 220
    paddle_lang: str = "es"

    enable_metrics: bool = True
    max_ingestion_workers: int = 2
    max_ingest_range_days: int = 31

    @field_validator("data_dir", "config_dir", "model_cache_dir", mode="before")
    @classmethod
    def expand_path(cls, value: object) -> Path:
        return Path(str(value)).expanduser()

    @field_validator("chunk_overlap_words")
    @classmethod
    def valid_overlap(cls, value: int) -> int:
        if value < 0:
            raise ValueError("chunk_overlap_words must be non-negative")
        return value

    @model_validator(mode="after")
    def valid_chunking(self) -> Settings:
        if self.chunk_size_words <= 0:
            raise ValueError("chunk_size_words must be positive")
        if self.chunk_overlap_words >= self.chunk_size_words:
            raise ValueError("chunk_overlap_words must be smaller than chunk_size_words")
        if self.min_chunk_words <= 0:
            raise ValueError("min_chunk_words must be positive")
        return self

    @field_validator("lexical_rerank_weight")
    @classmethod
    def valid_weight(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("lexical_rerank_weight must be between 0 and 1")
        return value

    @property
    def cors_origin_list(self) -> list[str]:
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def state_dir(self) -> Path:
        return self.data_dir / "state"

    @property
    def dataset_dir(self) -> Path:
        return self.data_dir / "datasets"

    @property
    def evaluation_dir(self) -> Path:
        return self.data_dir / "evaluation"

    @property
    def inbox_dir(self) -> Path:
        return self.data_dir / "inbox"

    def ensure_directories(self) -> None:
        for path in (
            self.data_dir,
            self.raw_dir,
            self.processed_dir,
            self.state_dir,
            self.dataset_dir,
            self.evaluation_dir,
            self.inbox_dir,
            self.model_cache_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
