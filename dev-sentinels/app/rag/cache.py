"""
Commit-Aware Bounded Repository Index Cache for Dev-Sentinels.

Provides thread-safe, repository-isolated LRU caching keyed by
(resolved_repo_root, head_sha, config_fingerprint). Automatically bypasses
caching for dirty working trees or repositories without a HEAD commit.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from array import array
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from app.rag.chunker import CodeChunker
from app.rag.loader import RepositoryLoader
from app.rag.models import CodeChunk, LoadedFile
from app.rag.retriever import BM25Retriever, BaseRetriever

logger = logging.getLogger(__name__)

_MAX_CACHED_EMBEDDINGS = 512


@dataclass(frozen=True)
class CachedRepoIndex:
    """Immutable cached index snapshot for a clean repository commit."""

    repo_root: str
    head_sha: str
    config_fingerprint: str
    files: tuple[LoadedFile, ...]
    chunks: tuple[CodeChunk, ...]
    retriever: BaseRetriever


def build_config_fingerprint(
    loader: RepositoryLoader,
    chunker: CodeChunker,
    extra: Optional[dict[str, object]] = None,
) -> str:
    """Computes a deterministic fingerprint of indexing & chunking settings."""
    payload = {
        "max_file_bytes": loader.max_file_bytes,
        "max_files": loader.max_files,
        "max_total_bytes": loader.max_total_bytes,
        "allow_non_git": loader.allow_non_git,
        "snapshot_mode": loader.snapshot_mode,
        "max_chunk_lines": chunker.max_chunk_lines,
        "extra": extra or {},
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


class RepositoryIndexCache:
    """
    Thread-safe, bounded in-memory LRU cache for repository indexes.

    - Keys are isolated by `(repo_root, head_sha, config_fingerprint)`.
    - Dirty working trees or un-committed repos (`head_sha is None`) bypass
      the cache completely so uncommitted edits are always reflected.
    """

    def __init__(self, max_entries: int = 16) -> None:
        if max_entries < 0:
            raise ValueError("max_entries must be >= 0")
        self.max_entries = max_entries
        self._lock = threading.RLock()
        self._entries: OrderedDict[tuple[str, str, str], CachedRepoIndex] = OrderedDict()
        self._embedding_entries: OrderedDict[tuple[str, str], array] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.bypasses = 0

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._embedding_entries.clear()
            self.hits = 0
            self.misses = 0
            self.bypasses = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def get_chunk_embeddings(
        self,
        model: str,
        texts: Sequence[str],
        embed_texts: Callable[[Sequence[str]], Sequence[Sequence[float]]],
    ) -> list[Sequence[float]]:
        """Returns cached chunk vectors and embeds only cache misses."""
        keys = [(model, hashlib.sha256(text.encode("utf-8")).hexdigest()) for text in texts]
        if self.max_entries == 0:
            return list(embed_texts(texts))

        with self._lock:
            vectors = {
                key: self._embedding_entries[key]
                for key in set(keys)
                if key in self._embedding_entries
            }
            for key in vectors:
                self._embedding_entries.move_to_end(key)

        missing: dict[tuple[str, str], str] = {}
        for key, text in zip(keys, texts):
            if key not in vectors:
                missing.setdefault(key, text)

        if missing:
            embedded = embed_texts(list(missing.values()))
            if len(embedded) != len(missing):
                raise ValueError("Embedding client returned an unexpected number of vectors")
            new_vectors = {key: array("f", vector) for key, vector in zip(missing, embedded)}
            with self._lock:
                for key, vector in new_vectors.items():
                    self._embedding_entries[key] = vector
                    self._embedding_entries.move_to_end(key)
                    vectors[key] = vector
                while len(self._embedding_entries) > _MAX_CACHED_EMBEDDINGS:
                    self._embedding_entries.popitem(last=False)

        return [vectors[key] for key in keys]

    def get_or_build(
        self,
        loader: RepositoryLoader,
        chunker: CodeChunker,
        retriever_factory: Callable[[], BaseRetriever] = BM25Retriever,
        *,
        extra_config: Optional[dict[str, object]] = None,
    ) -> CachedRepoIndex:
        """
        Returns a cached index for clean committed repositories, or builds a
        fresh index (bypassing cache if the working tree is dirty or max_entries == 0).
        """
        repo_root = str(loader.root_path)
        config_fp = build_config_fingerprint(loader, chunker, extra=extra_config)

        head_sha: Optional[str] = None
        is_dirty = True
        try:
            head_sha = loader.get_head_sha()
            is_dirty = loader.has_dirty_working_tree()
        except Exception as exc:
            logger.warning(
                "Failed to inspect git state for cache; bypassing cache (%s)", type(exc).__name__
            )
            head_sha = None
            is_dirty = True

        can_cache = self.max_entries > 0 and head_sha is not None and not is_dirty

        if can_cache:
            key = (repo_root, head_sha, config_fp)
            with self._lock:
                cached = self._entries.get(key)
                if cached is not None:
                    self._entries.move_to_end(key)
                    self.hits += 1
                    return cached
                self.misses += 1
        else:
            with self._lock:
                self.bypasses += 1

        # Build index outside lock to avoid blocking other repositories
        files = tuple(loader.load_files())
        chunks = tuple(chunker.chunk_files(list(files)))
        retriever = retriever_factory()
        retriever.index(chunks)

        index_obj = CachedRepoIndex(
            repo_root=repo_root,
            head_sha=head_sha or "dirty",
            config_fingerprint=config_fp,
            files=files,
            chunks=chunks,
            retriever=retriever,
        )

        if can_cache:
            key = (repo_root, head_sha, config_fp)
            with self._lock:
                self._entries[key] = index_obj
                self._entries.move_to_end(key)
                while len(self._entries) > self.max_entries:
                    self._entries.popitem(last=False)

        return index_obj
