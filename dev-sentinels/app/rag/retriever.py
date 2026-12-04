"""
Lightweight BM25 Retrieval Engine and Diff Query Extractor for Dev-Sentinels.

Provides a pure-Python BM25 implementation with modular BaseRetriever
abstractions so semantic embeddings / FAISS can be added in the future
without changing downstream consumers.
"""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from collections import Counter
from pathlib import PurePosixPath
from typing import Sequence

from app.rag.models import CodeChunk, RetrievalQuery, RetrievalResult

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,}")
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_HUNK_HEADER_RE = re.compile(r"^@@ .*? @@\s*(.*)$")
_PY_DEF_RE = re.compile(r"^[+-]\s*(?:async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")
_JS_DEF_RE = re.compile(
    r"^[+-]\s*(?:export\s+)?(?:async\s+)?(?:function|class)\s+([A-Za-z_][A-Za-z0-9_]*)"
)
_IMPORT_LINE_RE = re.compile(
    r"^[+-]?\s*(?:import\s+([A-Za-z0-9_.]+)|from\s+([A-Za-z0-9_.]+)\s+import\b|"
    r"import\s+.*?from\s+['\"]([^'\"]+)['\"]|"
    r".*?require\(\s*['\"]([^'\"]+)['\"]\s*\))"
)

_STOP_WORDS: frozenset[str] = frozenset(
    {
        "self",
        "cls",
        "none",
        "true",
        "false",
        "return",
        "import",
        "from",
        "def",
        "class",
        "async",
        "await",
        "const",
        "let",
        "var",
        "function",
        "if",
        "else",
        "elif",
        "for",
        "while",
        "try",
        "except",
        "with",
        "as",
        "in",
        "is",
        "not",
        "and",
        "or",
        "str",
        "int",
        "bool",
        "dict",
        "list",
        "tuple",
        "set",
        "any",
        "optional",
    }
)


def tokenize_code(text: str) -> list[str]:
    """
    Tokenizes source code and identifiers by splitting snake_case and camelCase
    while retaining original identifier tokens.
    """
    tokens: list[str] = []
    for raw in _IDENT_RE.findall(text):
        lower = raw.lower()
        if lower not in _STOP_WORDS:
            tokens.append(lower)
        # Split camelCase and snake_case into subtokens
        for part in _CAMEL_SPLIT_RE.sub(" ", raw).replace("_", " ").split():
            part_lower = part.lower()
            if len(part_lower) > 1 and part_lower not in _STOP_WORDS and part_lower != lower:
                tokens.append(part_lower)
    return tokens


class DiffQueryExtractor:
    """Extracts structured retrieval signals from a unified diff."""

    @staticmethod
    def extract(diff_text: str) -> RetrievalQuery:
        changed_files: list[str] = []
        changed_symbols: list[str] = []
        imported_modules: list[str] = []
        diff_code_lines: list[str] = []

        for line in diff_text.splitlines():
            if line.startswith("diff --git "):
                parts = line.split(" ")
                if len(parts) >= 4:
                    b_path = parts[-1].removeprefix("b/").strip('"')
                    if b_path and b_path != "/dev/null" and b_path not in changed_files:
                        changed_files.append(b_path)
            elif line.startswith("+++ "):
                path = line[4:].split("\t", 1)[0].strip('"').removeprefix("b/")
                if path and path != "/dev/null" and path not in changed_files:
                    changed_files.append(path)
            elif line.startswith("@@ "):
                hunk_match = _HUNK_HEADER_RE.match(line)
                if hunk_match and hunk_match.group(1):
                    for sym in _IDENT_RE.findall(hunk_match.group(1)):
                        if sym not in _STOP_WORDS and sym not in changed_symbols:
                            changed_symbols.append(sym)
            elif line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
                diff_code_lines.append(line[1:])
                for pattern in (_PY_DEF_RE, _JS_DEF_RE):
                    m = pattern.match(line)
                    if m and m.group(1) not in changed_symbols:
                        changed_symbols.append(m.group(1))
                imp = _IMPORT_LINE_RE.match(line)
                if imp:
                    for grp in imp.groups():
                        if grp and grp not in imported_modules:
                            imported_modules.append(grp)

        # Also extract file stems as helpful keywords
        file_stems = [PurePosixPath(p).stem for p in changed_files]
        keyword_source = " ".join([*changed_symbols, *file_stems, *diff_code_lines])
        keywords = list(dict.fromkeys(tokenize_code(keyword_source)))

        return RetrievalQuery(
            raw_diff=diff_text,
            changed_files=tuple(changed_files),
            changed_symbols=tuple(changed_symbols),
            imported_modules=tuple(imported_modules),
            keywords=tuple(keywords[:80]),
        )


class BaseRetriever(ABC):
    """Abstract interface for code chunk retrievers (BM25, dense/FAISS, hybrid)."""

    @abstractmethod
    def index(self, chunks: Sequence[CodeChunk]) -> None:
        """Indexes a sequence of CodeChunk objects for retrieval."""

    @abstractmethod
    def retrieve(self, query: RetrievalQuery, *, top_k: int = 8) -> list[RetrievalResult]:
        """Retrieves the top-K most relevant CodeChunk objects for the query."""


class BM25Retriever(BaseRetriever):
    """
    Pure-Python BM25 retriever with structural boosts for changed symbols,
    callers, imported modules, and associated tests.
    """

    def __init__(self, *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: list[CodeChunk] = []
        self._doc_freqs: Counter[str] = Counter()
        self._doc_term_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._avg_doc_len: float = 0.0

    def index(self, chunks: Sequence[CodeChunk]) -> None:
        self._chunks = list(chunks)
        self._doc_freqs = Counter()
        self._doc_term_freqs = []
        self._doc_lengths = []

        if not self._chunks:
            self._avg_doc_len = 0.0
            return

        total_len = 0
        for chunk in self._chunks:
            doc_text = " ".join(
                [
                    chunk.file_path,
                    chunk.symbol_name or "",
                    " ".join(chunk.imports),
                    " ".join(chunk.calls),
                    chunk.content,
                ]
            )
            tokens = tokenize_code(doc_text)
            tf = Counter(tokens)
            self._doc_term_freqs.append(tf)
            doc_len = len(tokens)
            self._doc_lengths.append(doc_len)
            total_len += doc_len
            for term in tf:
                self._doc_freqs[term] += 1

        self._avg_doc_len = total_len / len(self._chunks) if self._chunks else 0.0

    def _bm25_score(self, doc_idx: int, query_terms: Sequence[str]) -> float:
        n_docs = len(self._chunks)
        if n_docs == 0 or self._avg_doc_len == 0:
            return 0.0

        tf = self._doc_term_freqs[doc_idx]
        doc_len = self._doc_lengths[doc_idx]
        score = 0.0

        for term in query_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            df = self._doc_freqs.get(term, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = freq + self.k1 * (1.0 - self.b + self.b * (doc_len / self._avg_doc_len))
            score += idf * ((freq * (self.k1 + 1.0)) / denom)

        return score

    def retrieve(self, query: RetrievalQuery, *, top_k: int = 8) -> list[RetrievalResult]:
        if not self._chunks or top_k <= 0:
            return []

        query_terms = list(dict.fromkeys(query.keywords))
        changed_files_set = set(query.changed_files)
        changed_stems = {PurePosixPath(p).stem.lower() for p in query.changed_files}
        changed_symbols_lower = {s.lower() for s in query.changed_symbols}
        imported_lower = {m.lower() for m in query.imported_modules}

        scored: list[RetrievalResult] = []
        seen_ids: set[str] = set()

        for idx, chunk in enumerate(self._chunks):
            if chunk.chunk_id in seen_ids:
                continue
            seen_ids.add(chunk.chunk_id)

            base_score = self._bm25_score(idx, query_terms)
            reasons: list[str] = []
            if base_score > 0:
                reasons.append("bm25_match")

            boost = 0.0

            # Boost callers of changed symbols
            chunk_calls_lower = {c.lower() for c in chunk.calls}
            caller_hits = changed_symbols_lower & chunk_calls_lower
            if caller_hits:
                boost += 3.0 * len(caller_hits)
                reasons.append(f"calls:{','.join(sorted(caller_hits))}")

            # Boost exact symbol definitions matching changed symbols
            if chunk.symbol_name:
                sym_leaf = chunk.symbol_name.split(".")[-1].lower()
                if sym_leaf in changed_symbols_lower:
                    boost += 2.5
                    reasons.append(f"symbol:{chunk.symbol_name}")

            # Boost chunks importing modules touched in the diff or matching changed file stems
            chunk_imports_lower = {imp.lower() for imp in chunk.imports}
            if imported_lower & chunk_imports_lower:
                boost += 1.5
                reasons.append("shared_import")
            elif any(stem and any(stem in imp for imp in chunk_imports_lower) for stem in changed_stems):
                boost += 2.0
                reasons.append("imports_changed_module")

            # Boost associated tests
            if chunk.is_test and (caller_hits or any(stem in chunk.content.lower() for stem in changed_stems if stem)):
                boost += 2.0
                reasons.append("related_test")

            # Slightly prioritize cross-file context over the exact same file unless symbol/caller matches
            if chunk.file_path not in changed_files_set and (base_score > 0 or boost > 0):
                boost += 0.5
                reasons.append("cross_file")

            total_score = base_score + boost
            if total_score > 0 and reasons:
                scored.append(
                    RetrievalResult(
                        chunk=chunk,
                        score=round(total_score, 4),
                        match_reasons=tuple(reasons),
                    )
                )

        scored.sort(key=lambda r: (-r.score, r.chunk.file_path, r.chunk.start_line))
        return scored[:top_k]
