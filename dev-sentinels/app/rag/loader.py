"""
Repository Loader for Dev-Sentinels.

Safely collects tracked (and optionally modified) source files from a repository
while excluding credentials, binaries, dependencies, generated artifacts, and
preventing symlink escapes or path traversal. Never executes repository code.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path, PurePosixPath
from typing import Optional

from app.rag.models import LoadedFile

logger = logging.getLogger(__name__)

EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "env",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "dist",
        "build",
        "target",
        "out",
        ".next",
        ".nuxt",
        "coverage",
        ".tox",
        ".eggs",
    }
)

EXCLUDED_FILES: frozenset[str] = frozenset(
    {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "poetry.lock",
        "pipfile.lock",
        "cargo.lock",
        "composer.lock",
        "gemfile.lock",
        ".npmrc",
        ".pypirc",
        ".netrc",
        "credentials.json",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
    }
)

SENSITIVE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pem",
        ".key",
        ".p12",
        ".pfx",
        ".crt",
        ".cer",
        ".jks",
        ".keystore",
    }
)

BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".bmp",
        ".ico",
        ".webp",
        ".svg",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".7z",
        ".rar",
        ".exe",
        ".dll",
        ".so",
        ".dylib",
        ".whl",
        ".pyc",
        ".pyo",
        ".class",
        ".jar",
        ".war",
        ".db",
        ".sqlite",
        ".sqlite3",
        ".bin",
        ".dat",
        ".woff",
        ".woff2",
        ".ttf",
        ".eot",
        ".mp3",
        ".mp4",
        ".wav",
    }
)

LANGUAGE_BY_EXTENSION: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".rb": "ruby",
    ".php": "php",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cc": "cpp",
    ".cs": "csharp",
    ".swift": "swift",
    ".sql": "sql",
    ".sh": "shell",
    ".bash": "shell",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".toml": "toml",
    ".md": "markdown",
    ".html": "html",
    ".css": "css",
}


def detect_language(path: str) -> str:
    """Detects a canonical language name from a file path."""
    suffix = PurePosixPath(path).suffix.lower()
    return LANGUAGE_BY_EXTENSION.get(suffix, "text")


def is_sensitive_or_excluded_path(rel_posix_path: str) -> bool:
    """
    Returns True if the relative POSIX path points to a sensitive file,
    dependency directory, lockfile, minified asset, or binary extension.
    """
    posix = PurePosixPath(rel_posix_path)
    parts_lower = [part.lower() for part in posix.parts]

    if any(part in EXCLUDED_DIRS for part in parts_lower[:-1]):
        return True

    filename = posix.name.lower()
    if not filename:
        return True

    # Exclude .env and .env.* except explicit template files
    if filename == ".env" or (
        filename.startswith(".env.")
        and filename not in {".env.example", ".env.template", ".env.sample"}
    ):
        return True

    if filename in EXCLUDED_FILES:
        return True

    if filename.startswith(("service-account", "firebase-adminsdk")) and filename.endswith(".json"):
        return True

    if filename.endswith((".min.js", ".min.css", ".map")):
        return True

    suffix = posix.suffix.lower()
    if suffix in SENSITIVE_EXTENSIONS or suffix in BINARY_EXTENSIONS:
        return True

    return False


class RepositoryLoader:
    """
    Loads source files from a local repository safely and deterministically.
    """

    def __init__(
        self,
        root_path: Path | str,
        *,
        max_file_bytes: int = 200_000,
        max_files: int = 500,
        max_total_bytes: int = 2_000_000,
        allow_non_git: bool = False,
        snapshot_mode: bool = False,
    ) -> None:
        self.root_path = Path(root_path).resolve(strict=True)
        if not self.root_path.is_dir():
            raise ValueError(f"Repository root is not a directory: {self.root_path}")
        self.max_file_bytes = max_file_bytes
        self.max_files = max_files
        self.max_total_bytes = max_total_bytes
        self.allow_non_git = allow_non_git
        self.snapshot_mode = snapshot_mode

    def _run_git(self, args: list[str]) -> Optional[bytes]:
        try:
            proc = subprocess.run(
                ["git", "-C", str(self.root_path), *args],
                check=True,
                capture_output=True,
                timeout=10,
            )
            return proc.stdout
        except (OSError, subprocess.SubprocessError):
            return None

    def get_head_sha(self) -> Optional[str]:
        """Returns the current HEAD commit SHA, or None if unavailable."""
        out = self._run_git(["rev-parse", "HEAD"])
        if out is None:
            return None
        sha = out.decode("utf-8", errors="replace").strip()
        return sha or None

    def has_dirty_working_tree(self) -> bool:
        """Returns True if the Git working tree has uncommitted changes."""
        out = self._run_git(["status", "--porcelain", "-z"])
        if out is None:
            return False
        return len(out) > 0

    def _get_dirty_paths(self) -> set[str]:
        out = self._run_git(["status", "--porcelain", "-z"])
        if not out:
            return set()
        dirty: set[str] = set()
        entries = out.split(b"\x00")
        idx = 0
        while idx < len(entries):
            entry = entries[idx]
            if len(entry) >= 4:
                status_xy = entry[:2].decode("utf-8", errors="replace")
                rel = entry[3:].decode("utf-8", errors="replace").replace("\\", "/")
                dirty.add(rel)
                if "R" in status_xy or "C" in status_xy:
                    idx += 1  # skip original path in rename/copy record
            idx += 1
        return dirty

    def _discover_candidate_paths(self) -> list[str]:
        """
        Uses `git ls-files` when inside a Git repository, falling back to a
        non-symlink directory walk otherwise.
        """
        ls_out = self._run_git(["ls-files", "-z"])
        if ls_out is not None:
            paths = [
                raw.decode("utf-8", errors="replace").replace("\\", "/")
                for raw in ls_out.split(b"\x00")
                if raw
            ]
            return sorted(set(paths))

        if not self.allow_non_git and not self.snapshot_mode:
            raise ValueError(
                f"Directory is not a Git repository (non-Git scanning disabled): {self.root_path}"
            )

        collected: list[str] = []
        for path in self.root_path.rglob("*"):
            if path.is_symlink():
                continue
            try:
                rel = path.relative_to(self.root_path).as_posix()
            except ValueError:
                continue
            if any(part.lower() in EXCLUDED_DIRS for part in PurePosixPath(rel).parts):
                continue
            if path.is_file():
                collected.append(rel)
        return sorted(collected)

    def _resolve_safe_file(self, rel_posix_path: str) -> Optional[Path]:
        """
        Resolves a relative path inside `self.root_path` while blocking
        symlinks and path traversal escapes.
        """
        if not rel_posix_path or rel_posix_path.startswith("/") or "\\" in rel_posix_path:
            # Normalize windows separators just in case, but reject absolute paths
            rel_posix_path = rel_posix_path.replace("\\", "/")
            if rel_posix_path.startswith("/"):
                return None

        candidate = self.root_path / PurePosixPath(rel_posix_path)
        # Reject symlinks anywhere along the relative path
        current = self.root_path
        for part in PurePosixPath(rel_posix_path).parts:
            if part in ("", ".", ".."):
                return None
            current = current / part
            if current.is_symlink():
                logger.warning("Skipping symlink path in repository: %s", rel_posix_path)
                return None

        try:
            resolved = candidate.resolve(strict=True)
        except OSError:
            return None

        if not resolved.is_relative_to(self.root_path):
            logger.warning("Blocked path traversal outside repository root: %s", rel_posix_path)
            return None

        if not resolved.is_file():
            return None

        return resolved

    def load_files(self) -> list[LoadedFile]:
        """
        Loads eligible source files from the repository up to configured limits.
        """
        dirty_paths = self._get_dirty_paths()
        candidates = self._discover_candidate_paths()
        loaded: list[LoadedFile] = []
        total_bytes = 0

        for rel_path in candidates:
            if len(loaded) >= self.max_files:
                logger.info(
                    "Reached max_files limit (%d); stopping repository load.", self.max_files
                )
                break

            if is_sensitive_or_excluded_path(rel_path):
                continue

            safe_path = self._resolve_safe_file(rel_path)
            if safe_path is None:
                continue

            try:
                size_bytes = safe_path.stat().st_size
            except OSError:
                continue

            if size_bytes == 0 or size_bytes > self.max_file_bytes:
                continue

            if total_bytes + size_bytes > self.max_total_bytes:
                logger.info(
                    "Reached max_total_bytes limit (%d); stopping repository load.",
                    self.max_total_bytes,
                )
                break

            try:
                raw_bytes = safe_path.read_bytes()
            except OSError:
                continue

            # Skip binary files containing null bytes
            if b"\x00" in raw_bytes:
                continue

            content = raw_bytes.decode("utf-8", errors="replace")
            if not content.strip():
                continue

            total_bytes += size_bytes
            loaded.append(
                LoadedFile(
                    path=rel_path,
                    content=content,
                    language=detect_language(rel_path),
                    size_bytes=size_bytes,
                    is_dirty=rel_path in dirty_paths,
                )
            )

        return loaded
