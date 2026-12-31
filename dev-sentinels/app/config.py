"""
Application configuration management using Pydantic Settings.
Reads environment variables from system env and optional .env file.
"""

from pathlib import Path
from functools import lru_cache
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"


class Settings(BaseSettings):
    """
    Application Settings schema with strict typing and defaults.
    """

    model_config = SettingsConfigDict(
        env_file=str(ENV_PATH), env_file_encoding="utf-8", extra="ignore"
    )

    # GitHub Configurations
    GITHUB_TOKEN: str = Field(
        default="", description="GitHub Personal Access Token or App Token with repo PR permissions"
    )
    GITHUB_WEBHOOK_SECRET: str = Field(
        default="", description="Secret token configured in GitHub Webhooks"
    )

    # Google Gemini Configurations
    GEMINI_API_KEY: str = Field(..., description="API key for Google Gemini access")
    GEMINI_MODEL: str = Field(
        default="gemini-3.5-flash-lite", description="LLM model name for LangChain analysis agents"
    )
    GEMINI_FALLBACK_MODEL: str = Field(
        default="gemini-3.5-flash", description="Fallback Gemini model"
    )
    LLM_MAX_RETRIES: int = Field(
        default=3, ge=1, le=6, description="Maximum attempts per Gemini model"
    )
    REVIEW_MODE: Literal["multi_agent", "single_call"] = Field(
        default="multi_agent",
        description="Review workflow mode",
    )

    # Server Configurations
    APP_HOST: str = Field(default="0.0.0.0", description="Host address for FastAPI server")
    APP_PORT: int = Field(default=8000, description="Port for FastAPI server")
    DEBUG: bool = Field(default=False, description="Debug mode flag")

    # Repository-Aware RAG Configurations
    REPO_CONTEXT_ENABLED: bool = Field(
        default=True,
        description="Enable repository-aware RAG context retrieval during code reviews",
    )
    RAG_TOP_K: int = Field(
        default=8,
        ge=1,
        le=50,
        description="Maximum number of repository code chunks retrieved per review",
    )
    RAG_MAX_CONTEXT_CHARS: int = Field(
        default=12000,
        ge=500,
        le=100000,
        description="Maximum character budget for formatted repository context",
    )
    RAG_MAX_FILE_BYTES: int = Field(
        default=200000,
        ge=1024,
        le=5000000,
        description="Maximum size in bytes for any single indexed repository file",
    )
    RAG_MAX_FILES: int = Field(
        default=500,
        ge=1,
        le=5000,
        description="Maximum number of files loaded from a repository",
    )
    RAG_MAX_TOTAL_BYTES: int = Field(
        default=2000000,
        ge=10000,
        le=50000000,
        description="Maximum total bytes loaded from a repository",
    )
    RAG_CACHE_SIZE: int = Field(
        default=16,
        ge=0,
        le=256,
        description="Maximum number of clean commit repository indexes cached in memory (0 disables caching)",
    )
    RAG_RETRIEVAL_MODE: Literal["bm25", "hybrid"] = Field(
        default="bm25",
        description="Retrieval mode: BM25 only or BM25 + Gemini semantic search",
    )
    RAG_EMBEDDING_MODEL: str = Field(
        default="gemini-embedding-001",
        description="Gemini embedding model (for example gemini-embedding-001 or text-embedding-004)",
    )
    RAG_EMBEDDING_TIMEOUT: float = Field(
        default=8.0,
        gt=0,
        le=60,
        description="Maximum seconds to wait for each Gemini embedding request",
    )
    RAG_ALLOW_PRIVATE_REPOS: bool = Field(
        default=False,
        description="Explicit authorization required to send private repository context to external AI services",
    )


@lru_cache()
def get_settings() -> Settings:
    """
    Returns a cached instance of Settings to avoid repeated disk reads.
    """
    return Settings()
