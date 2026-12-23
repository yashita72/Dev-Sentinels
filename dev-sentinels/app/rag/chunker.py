"""
Intelligent Code Chunking for Dev-Sentinels.

Uses Python's `ast` module for function-, method-, and class-level chunking
without executing any code, and provides a clean line-based fallback for
unsupported languages and malformed source files.
"""

from __future__ import annotations

import ast
import re
from pathlib import PurePosixPath
from typing import Optional

from app.rag.models import CodeChunk, LoadedFile

_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_IMPORT_RE = re.compile(
    r"^\s*(?:import\s+([A-Za-z0-9_.,\s]+)|from\s+([A-Za-z0-9_.]+)\s+import\b|"
    r"import\s+.*?from\s+['\"]([^'\"]+)['\"]|"
    r"(?:const|let|var)\s+.*?require\(\s*['\"]([^'\"]+)['\"]\s*\))",
    re.MULTILINE,
)

_NON_CALL_KEYWORDS = frozenset(
    {"if", "elif", "for", "while", "with", "return", "yield", "assert", "print", "catch", "switch"}
)


def is_test_file(file_path: str) -> bool:
    """Returns True if the file path follows common test file conventions."""
    posix = PurePosixPath(file_path)
    parts_lower = [p.lower() for p in posix.parts]
    name_lower = posix.name.lower()
    if any(part in {"test", "tests", "__tests__", "spec", "specs"} for part in parts_lower[:-1]):
        return True
    return name_lower.startswith("test_") or name_lower.endswith(
        ("_test.py", ".test.js", ".test.ts", ".spec.js", ".spec.ts", "_test.go")
    )


def _extract_regex_imports(text: str) -> tuple[str, ...]:
    imports: list[str] = []
    for match in _IMPORT_RE.finditer(text):
        for group in match.groups():
            if group:
                for item in group.split(","):
                    cleaned = item.strip().split(" as ")[0].strip()
                    if cleaned and cleaned not in imports:
                        imports.append(cleaned)
    return tuple(imports)


def _extract_regex_calls(text: str) -> tuple[str, ...]:
    calls: list[str] = []
    for match in _CALL_RE.finditer(text):
        name = match.group(1)
        if name not in _NON_CALL_KEYWORDS and name not in calls:
            calls.append(name)
    return tuple(calls)


def _ast_calls(node: ast.AST) -> tuple[str, ...]:
    calls: list[str] = []
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            func = child.func
            name: Optional[str] = None
            if isinstance(func, ast.Name):
                name = func.id
            elif isinstance(func, ast.Attribute):
                name = func.attr
            if name and name not in calls:
                calls.append(name)
    return tuple(calls)


def _ast_imports(tree: ast.Module) -> tuple[str, ...]:
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in imports:
                    imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module not in imports:
                imports.append(node.module)
    return tuple(imports)


class CodeChunker:
    """
    Splits LoadedFile objects into non-overlapping CodeChunk objects while
    preserving exact file paths, 1-based line numbers, and symbol metadata.
    """

    def __init__(self, *, max_chunk_lines: int = 60) -> None:
        if max_chunk_lines < 10:
            raise ValueError("max_chunk_lines must be at least 10")
        self.max_chunk_lines = max_chunk_lines

    def chunk_file(self, loaded_file: LoadedFile) -> list[CodeChunk]:
        """Chunks a single file using AST when supported, or line-based fallback."""
        if loaded_file.language == "python":
            ast_chunks = self._chunk_python_ast(loaded_file)
            if ast_chunks is not None:
                return ast_chunks
        return self._chunk_by_lines(loaded_file)

    def chunk_files(self, files: list[LoadedFile]) -> list[CodeChunk]:
        """Chunks multiple loaded files into a flat list of CodeChunk objects."""
        chunks: list[CodeChunk] = []
        for loaded_file in files:
            chunks.extend(self.chunk_file(loaded_file))
        return chunks

    def _chunk_python_ast(self, loaded_file: LoadedFile) -> Optional[list[CodeChunk]]:
        try:
            tree = ast.parse(loaded_file.content)
        except SyntaxError:
            # Malformed Python falls back cleanly to line-based chunking.
            return None

        lines = loaded_file.content.splitlines()
        if not lines:
            return []

        file_imports = _ast_imports(tree)
        test_flag = is_test_file(loaded_file.path)
        chunks: list[CodeChunk] = []
        covered_ranges: list[tuple[int, int]] = []

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                start = getattr(node, "lineno", 1)
                if node.decorator_list:
                    start = min(start, *(getattr(d, "lineno", start) for d in node.decorator_list))
                end = getattr(node, "end_lineno", start)
                snippet = "\n".join(lines[start - 1 : end])
                chunks.append(
                    CodeChunk(
                        chunk_id=f"{loaded_file.path}:{start}-{end}",
                        file_path=loaded_file.path,
                        start_line=start,
                        end_line=end,
                        content=snippet,
                        language="python",
                        symbol_name=node.name,
                        symbol_type="function",
                        imports=file_imports,
                        calls=_ast_calls(node),
                        is_test=test_flag,
                    )
                )
                covered_ranges.append((start, end))

            elif isinstance(node, ast.ClassDef):
                start = getattr(node, "lineno", 1)
                if node.decorator_list:
                    start = min(start, *(getattr(d, "lineno", start) for d in node.decorator_list))
                end = getattr(node, "end_lineno", start)

                if (end - start + 1) <= self.max_chunk_lines:
                    snippet = "\n".join(lines[start - 1 : end])
                    chunks.append(
                        CodeChunk(
                            chunk_id=f"{loaded_file.path}:{start}-{end}",
                            file_path=loaded_file.path,
                            start_line=start,
                            end_line=end,
                            content=snippet,
                            language="python",
                            symbol_name=node.name,
                            symbol_type="class",
                            imports=file_imports,
                            calls=_ast_calls(node),
                            is_test=test_flag,
                        )
                    )
                else:
                    # Large class: emit non-overlapping class header + individual method chunks
                    method_nodes = [
                        child
                        for child in node.body
                        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                    ]
                    if method_nodes:
                        first_method_start = min(
                            min(
                                [getattr(m, "lineno", end)]
                                + [getattr(d, "lineno", end) for d in m.decorator_list]
                            )
                            for m in method_nodes
                        )
                        header_end = max(start, first_method_start - 1)
                        header_snippet = "\n".join(lines[start - 1 : header_end])
                        if header_snippet.strip():
                            chunks.append(
                                CodeChunk(
                                    chunk_id=f"{loaded_file.path}:{start}-{header_end}",
                                    file_path=loaded_file.path,
                                    start_line=start,
                                    end_line=header_end,
                                    content=header_snippet,
                                    language="python",
                                    symbol_name=node.name,
                                    symbol_type="class",
                                    imports=file_imports,
                                    calls=(),
                                    is_test=test_flag,
                                )
                            )
                        for method in method_nodes:
                            m_start = getattr(method, "lineno", start)
                            if method.decorator_list:
                                m_start = min(
                                    m_start,
                                    *(getattr(d, "lineno", m_start) for d in method.decorator_list),
                                )
                            m_end = getattr(method, "end_lineno", m_start)
                            m_snippet = "\n".join(lines[m_start - 1 : m_end])
                            chunks.append(
                                CodeChunk(
                                    chunk_id=f"{loaded_file.path}:{m_start}-{m_end}",
                                    file_path=loaded_file.path,
                                    start_line=m_start,
                                    end_line=m_end,
                                    content=m_snippet,
                                    language="python",
                                    symbol_name=f"{node.name}.{method.name}",
                                    symbol_type="method",
                                    imports=file_imports,
                                    calls=_ast_calls(method),
                                    is_test=test_flag,
                                )
                            )
                    else:
                        # Large class without methods: split by lines
                        chunks.extend(
                            self._chunk_line_slice(
                                loaded_file,
                                lines,
                                start,
                                end,
                                symbol_name=node.name,
                                symbol_type="class",
                            )
                        )
                covered_ranges.append((start, end))

        # Emit module-level code (imports, constants, etc.) not covered by functions/classes
        covered_lines = set()
        for c_start, c_end in covered_ranges:
            covered_lines.update(range(c_start, c_end + 1))

        module_lines: list[tuple[int, str]] = [
            (idx + 1, line)
            for idx, line in enumerate(lines)
            if (idx + 1) not in covered_lines and line.strip()
        ]
        if module_lines:
            m_start = module_lines[0][0]
            m_end = module_lines[-1][0]
            m_content = "\n".join(text for _ln, text in module_lines)
            chunks.append(
                CodeChunk(
                    chunk_id=f"{loaded_file.path}:{m_start}-{m_end}#module",
                    file_path=loaded_file.path,
                    start_line=m_start,
                    end_line=m_end,
                    content=m_content,
                    language="python",
                    symbol_name=PurePosixPath(loaded_file.path).stem,
                    symbol_type="module",
                    imports=file_imports,
                    calls=_extract_regex_calls(m_content),
                    is_test=test_flag,
                )
            )

        chunks.sort(key=lambda c: (c.start_line, c.end_line))
        return chunks

    def _chunk_line_slice(
        self,
        loaded_file: LoadedFile,
        lines: list[str],
        start_line: int,
        end_line: int,
        *,
        symbol_name: Optional[str] = None,
        symbol_type: str = "block",
    ) -> list[CodeChunk]:
        chunks: list[CodeChunk] = []
        test_flag = is_test_file(loaded_file.path)
        file_imports = _extract_regex_imports(loaded_file.content)

        cursor = start_line
        while cursor <= end_line:
            window_end = min(cursor + self.max_chunk_lines - 1, end_line)
            snippet = "\n".join(lines[cursor - 1 : window_end])
            if snippet.strip():
                chunks.append(
                    CodeChunk(
                        chunk_id=f"{loaded_file.path}:{cursor}-{window_end}",
                        file_path=loaded_file.path,
                        start_line=cursor,
                        end_line=window_end,
                        content=snippet,
                        language=loaded_file.language,
                        symbol_name=symbol_name,
                        symbol_type=symbol_type,
                        imports=file_imports,
                        calls=_extract_regex_calls(snippet),
                        is_test=test_flag,
                    )
                )
            cursor = window_end + 1
        return chunks

    def _chunk_by_lines(self, loaded_file: LoadedFile) -> list[CodeChunk]:
        lines = loaded_file.content.splitlines()
        if not lines:
            return []
        return self._chunk_line_slice(loaded_file, lines, 1, len(lines))
