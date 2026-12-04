"""
Core data models for the Dev-Sentinels Repository-Aware RAG Engine.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class LoadedFile:
    """Represents a validated, non-sensitive source file loaded from a repository."""

    path: str
    content: str
    language: str
    size_bytes: int
    is_dirty: bool = False


@dataclass(frozen=True)
class CodeChunk:
    """Represents a logical unit of code (function, class, module, or line block)."""

    chunk_id: str
    file_path: str
    start_line: int
    end_line: int
    content: str
    language: str
    symbol_name: Optional[str] = None
    symbol_type: str = "block"
    imports: tuple[str, ...] = ()
    calls: tuple[str, ...] = ()
    is_test: bool = False


@dataclass(frozen=True)
class RetrievalQuery:
    """Structured search query derived from a pull request or local diff."""

    raw_diff: str
    changed_files: tuple[str, ...] = ()
    changed_symbols: tuple[str, ...] = ()
    imported_modules: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()


@dataclass(frozen=True)
class RetrievalResult:
    """A ranked code chunk returned by a retriever along with match rationale."""

    chunk: CodeChunk
    score: float
    match_reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class BuiltContext:
    """Final sanitized, budget-bounded repository context ready for LLM prompts."""

    formatted_context: str
    included_chunks: list[RetrievalResult] = field(default_factory=list)
    total_chars: int = 0
    estimated_tokens: int = 0
    truncated: bool = False
    redacted_secrets_count: int = 0
    injection_warnings: int = 0
