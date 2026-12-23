"""Run a DevSentinels pull request review locally."""

import argparse
import asyncio
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath
from typing import Optional

from app.config import get_settings
from app.services.diff_filter import filter_review_diff


def _resolve_git_root(path: Path) -> Optional[Path]:
    """Resolves the Git repository root for `path`, or None if not a Git repository."""
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        return None
    if not resolved.is_dir():
        return None
    try:
        proc = subprocess.run(
            ["git", "-C", str(resolved), "rev-parse", "--show-toplevel"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        root_str = proc.stdout.strip()
        return Path(root_str).resolve(strict=True) if root_str else None
    except (OSError, subprocess.SubprocessError):
        return None


def _read_diff(diff_file: str | None, repo_root: Optional[Path] = None) -> str:
    if diff_file:
        return filter_review_diff(Path(diff_file).read_text(encoding="utf-8"))
    cmd = ["git"]
    if repo_root is not None:
        cmd.extend(["-C", str(repo_root)])
    cmd.append("diff")
    result = subprocess.run(
        cmd,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return filter_review_diff(result.stdout)


def _resolve_effective_repo_context_flag(
    enable_flag: bool,
    disable_flag: bool,
) -> Optional[bool]:
    """
    Precedence:
      1. --no-repo-context -> False
      2. --enable-repo-context -> True
      3. Otherwise -> None (falls back to Settings.REPO_CONTEXT_ENABLED)
    """
    if disable_flag:
        return False
    if enable_flag:
        return True
    return None


def _extract_diff_candidate_paths(diff_text: str) -> list[str]:
    """
    Collects file paths referenced in `diff_text`, including deleted files
    from plain unified `--- <path>` / `+++ /dev/null` headers.
    """
    from app.rag.retriever import DiffQueryExtractor

    paths = list(DiffQueryExtractor.extract(diff_text).changed_files)
    lines = diff_text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            new_path = lines[i + 1][4:].split("\t", 1)[0].strip('"')
            if new_path == "/dev/null":
                old_path = line[4:].split("\t", 1)[0].strip('"').removeprefix("a/")
                if old_path and old_path != "/dev/null" and old_path not in paths:
                    paths.append(old_path)
    return paths


_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def _is_safe_rel_path(rel: str, resolved_root: Path) -> bool:
    """Rejects absolute paths, Windows drive paths, null bytes, and traversal."""
    if (
        not rel
        or rel.startswith("/")
        or "\\" in rel
        or "\x00" in rel
        or _WINDOWS_DRIVE_RE.match(rel)
    ):
        return False
    parts = PurePosixPath(rel).parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        return False
    try:
        candidate = (resolved_root / PurePosixPath(rel)).resolve()
    except OSError:
        return False
    return candidate.is_relative_to(resolved_root)


def _path_in_git_index_or_history(repo_root: Path, rel: str) -> bool:
    """Returns True if `rel` is tracked in the Git index or exists in Git history."""
    try:
        idx_proc = subprocess.run(
            [
                "git",
                "--literal-pathspecs",
                "-C",
                str(repo_root),
                "ls-files",
                "--error-unmatch",
                "--",
                rel,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
        )
        if idx_proc.returncode == 0:
            return True
    except (OSError, subprocess.SubprocessError):
        return False

    try:
        log_proc = subprocess.run(
            [
                "git",
                "--literal-pathspecs",
                "-C",
                str(repo_root),
                "log",
                "-n",
                "1",
                "--format=%H",
                "--",
                rel,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
        )
        return log_proc.returncode == 0 and bool(log_proc.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return False


def _diff_matches_repo_root(diff_text: str, repo_root: Path) -> bool:
    """
    Best-effort check that at least one changed or deleted file in `diff_text`
    exists under `repo_root` or in its Git index/history.
    """
    resolved_root = repo_root.resolve()
    candidates = _extract_diff_candidate_paths(diff_text)
    if not candidates:
        return False

    for rel in candidates:
        if not _is_safe_rel_path(rel, resolved_root):
            continue
        if (resolved_root / PurePosixPath(rel)).exists():
            return True
        if _path_in_git_index_or_history(resolved_root, rel):
            return True
    return False


async def _review(
    diff_text: str,
    *,
    repo_path: Optional[str] = None,
    enable_repo_context: Optional[bool] = None,
) -> str:
    from app.agents.graph import PRReviewState, review_graph

    repo_name = Path(repo_path).name if repo_path else Path.cwd().name
    state: PRReviewState = {
        "repo_name": repo_name,
        "pr_number": 0,
        "pr_title": "Local diff review",
        "pr_author": "local",
        "diff_text": diff_text,
        "bug_review": None,
        "security_review": None,
        "refactoring_review": None,
        "final_summary": None,
        "error": None,
        "repo_path": repo_path,
        "enable_repo_context": enable_repo_context,
    }
    result = await review_graph.ainvoke(state)
    return result["final_summary"] or "⚠️ **Review failed.** No summary was generated."


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Review a local git diff with DevSentinels.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    review_parser = subparsers.add_parser(
        "review", help="Review a diff file or the current git diff."
    )
    review_parser.add_argument(
        "--diff-file", help="Path to a unified diff file; defaults to `git diff`."
    )
    review_parser.add_argument(
        "--repo-path",
        help="Path to the target Git repository root for repository-aware context and git diff.",
    )
    ctx_group = review_parser.add_mutually_exclusive_group()
    ctx_group.add_argument(
        "--enable-repo-context",
        action="store_true",
        help="Enable repository-aware RAG context retrieval for this review.",
    )
    ctx_group.add_argument(
        "--no-repo-context",
        action="store_true",
        help="Disable repository-aware RAG context retrieval for this review.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    cli_override = _resolve_effective_repo_context_flag(
        args.enable_repo_context,
        args.no_repo_context,
    )
    if cli_override is not None:
        repo_context_enabled = cli_override
    else:
        try:
            repo_context_enabled = get_settings().REPO_CONTEXT_ENABLED
        except Exception:
            repo_context_enabled = False

    resolved_repo_root: Optional[Path] = None
    if args.repo_path:
        resolved_repo_root = _resolve_git_root(Path(args.repo_path))
        if resolved_repo_root is None:
            parser.error(f"Invalid --repo-path (not a Git repository): {args.repo_path}")

    try:
        diff_text = _read_diff(args.diff_file, repo_root=resolved_repo_root)
    except (OSError, subprocess.CalledProcessError) as exc:
        parser.error(f"Could not read diff: {exc}")
    if not diff_text.strip():
        parser.error("The diff is empty. Provide --diff-file or create local changes.")

    if repo_context_enabled and resolved_repo_root is None:
        cwd_root = _resolve_git_root(Path.cwd())
        if cwd_root is None:
            parser.error(
                "Repository-aware review is enabled, but the current directory is not a Git repository. "
                "Pass --repo-path PATH or --no-repo-context."
            )
        if args.diff_file and not _diff_matches_repo_root(diff_text, cwd_root):
            parser.error(
                "Could not reliably associate --diff-file with the current Git repository. "
                "Pass --repo-path PATH explicitly or use --no-repo-context."
            )
        resolved_repo_root = cwd_root

    try:
        print(
            asyncio.run(
                _review(
                    diff_text,
                    repo_path=str(resolved_repo_root) if resolved_repo_root else None,
                    enable_repo_context=cli_override,
                )
            )
        )
    except KeyboardInterrupt:
        print("Review cancelled.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
