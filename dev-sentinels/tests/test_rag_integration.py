import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ.setdefault("GEMINI_API_KEY", "test-api-key")

from app import cli
from app.agents import graph


def _settings(mode="multi_agent", repo_context_enabled=False):
    return SimpleNamespace(
        GEMINI_MODEL="gemini-primary",
        GEMINI_FALLBACK_MODEL="gemini-fallback",
        LLM_MAX_RETRIES=2,
        REVIEW_MODE=mode,
        REPO_CONTEXT_ENABLED=repo_context_enabled,
        RAG_TOP_K=6,
        RAG_MAX_CONTEXT_CHARS=6000,
        RAG_MAX_FILE_BYTES=200000,
        RAG_MAX_FILES=200,
        RAG_MAX_TOTAL_BYTES=2000000,
        RAG_CACHE_SIZE=8,
    )


def _create_sample_repo(repo_dir: Path) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo_dir, check=True)
    (repo_dir / "pricing.py").write_text(
        "def calculate_discount(price: float, rate: float) -> float:\n    return price * (1.0 - rate)\n",
        encoding="utf-8",
    )
    (repo_dir / "checkout.py").write_text(
        "from pricing import calculate_discount\n\ndef checkout(total: float) -> float:\n    return calculate_discount(total, 0.1)\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "-A"], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo_dir, check=True)

    # Modify signature in working tree
    (repo_dir / "pricing.py").write_text(
        "def calculate_discount(price: float, rate: float, vip: bool) -> float:\n    return price * (1.0 - rate)\n",
        encoding="utf-8",
    )
    diff = subprocess.check_output(
        ["git", "-C", str(repo_dir), "diff"], text=True, encoding="utf-8"
    )
    return diff


@pytest.mark.asyncio
async def test_multi_agent_retrieves_context_once_and_shares_across_agents(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    diff = _create_sample_repo(repo)
    monkeypatch.setattr(
        graph, "get_settings", lambda: _settings("multi_agent", repo_context_enabled=True)
    )

    retrieval_calls = 0
    original_builder = graph._build_repository_context_sync

    def spy_builder(repo_path, diff_text, **kwargs):
        nonlocal retrieval_calls
        retrieval_calls += 1
        return original_builder(repo_path, diff_text, **kwargs)

    monkeypatch.setattr(graph, "_build_repository_context_sync", spy_builder)

    prompts_seen = []

    async def fake_invoke(_sys, user_prompt, *, structured_output=False):
        prompts_seen.append(user_prompt)
        return "No issues found."

    monkeypatch.setattr(graph, "_invoke_with_retry_and_fallback", fake_invoke)

    result = await graph.build_review_graph("multi_agent").ainvoke(
        {
            "repo_name": "repo",
            "pr_number": 0,
            "pr_title": "Local diff review",
            "pr_author": "local",
            "diff_text": diff,
            "bug_review": None,
            "security_review": None,
            "refactoring_review": None,
            "final_summary": None,
            "error": None,
            "repo_path": str(repo),
        }
    )

    assert retrieval_calls == 1
    assert len(prompts_seen) == 3
    for p in prompts_seen:
        assert "<retrieved_repository_context" in p
        assert "checkout.py" in p
        assert "<dependency_analysis" in p
    assert result["final_summary"].startswith("<!-- devsentinels-review -->")


@pytest.mark.asyncio
async def test_single_call_mode_receives_repo_context(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    diff = _create_sample_repo(repo)
    monkeypatch.setattr(
        graph, "get_settings", lambda: _settings("single_call", repo_context_enabled=True)
    )

    prompts_seen = []

    async def fake_invoke(_sys, user_prompt, *, structured_output=False):
        assert structured_output is True
        prompts_seen.append(user_prompt)
        return graph.StructuredPRReview(
            bug_review="Caller in checkout.py:4 omits vip.",
            security_review="No issues found.",
            refactoring_review="No issues found.",
        )

    monkeypatch.setattr(graph, "_invoke_with_retry_and_fallback", fake_invoke)

    result = await graph.build_review_graph("single_call").ainvoke(
        {
            "repo_name": "repo",
            "pr_number": 0,
            "pr_title": "Local diff review",
            "pr_author": "local",
            "diff_text": diff,
            "bug_review": None,
            "security_review": None,
            "refactoring_review": None,
            "final_summary": None,
            "error": None,
            "repo_path": str(repo),
        }
    )

    assert len(prompts_seen) == 1
    assert "<retrieved_repository_context" in prompts_seen[0]
    assert "### Bug & Logic\n\nCaller in checkout.py:4 omits vip." in result["final_summary"]


@pytest.mark.asyncio
async def test_disabled_rag_and_retrieval_failure_fallback(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    diff = _create_sample_repo(repo)
    monkeypatch.setattr(
        graph, "get_settings", lambda: _settings("multi_agent", repo_context_enabled=False)
    )

    prompts_seen = []

    async def fake_invoke(_sys, user_prompt, *, structured_output=False):
        prompts_seen.append(user_prompt)
        return "No issues found."

    monkeypatch.setattr(graph, "_invoke_with_retry_and_fallback", fake_invoke)

    # 1. Disabled by default
    await graph.build_review_graph("multi_agent").ainvoke(
        {
            "repo_name": "repo",
            "pr_number": 0,
            "pr_title": "Local diff review",
            "pr_author": "local",
            "diff_text": diff,
            "bug_review": None,
            "security_review": None,
            "refactoring_review": None,
            "final_summary": None,
            "error": None,
            "repo_path": str(repo),
        }
    )
    assert all("<retrieved_repository_context" not in p for p in prompts_seen)

    # 2. Enabled via state override, but retrieval raises -> graceful diff-only fallback
    prompts_seen.clear()
    monkeypatch.setattr(
        graph,
        "_build_repository_context_sync",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    result = await graph.build_review_graph("multi_agent").ainvoke(
        {
            "repo_name": "repo",
            "pr_number": 0,
            "pr_title": "Local diff review",
            "pr_author": "local",
            "diff_text": diff,
            "bug_review": None,
            "security_review": None,
            "refactoring_review": None,
            "final_summary": None,
            "error": None,
            "repo_path": str(repo),
            "enable_repo_context": True,
        }
    )
    assert all("<retrieved_repository_context" not in p for p in prompts_seen)
    assert "| Bug & Logic | Pass |" in result["final_summary"]


def test_cli_flag_precedence_and_validation(tmp_path, monkeypatch, capsys):
    repo = tmp_path / "repo"
    _create_sample_repo(repo)
    non_repo = tmp_path / "plain_dir"
    non_repo.mkdir()

    captured_calls = []

    async def fake_review(diff_text, *, repo_path=None, enable_repo_context=None):
        captured_calls.append((diff_text, repo_path, enable_repo_context))
        return "OK"

    monkeypatch.setattr(cli, "_review", fake_review)
    monkeypatch.setattr(cli, "get_settings", lambda: _settings(repo_context_enabled=True))

    # Conflicting flags rejected
    monkeypatch.setattr(
        sys, "argv", ["app.cli", "review", "--enable-repo-context", "--no-repo-context"]
    )
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2

    # Invalid --repo-path rejected
    monkeypatch.setattr(sys, "argv", ["app.cli", "review", "--repo-path", str(non_repo)])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2

    # --no-repo-context overrides env REPO_CONTEXT_ENABLED=True
    monkeypatch.setattr(
        sys, "argv", ["app.cli", "review", "--repo-path", str(repo), "--no-repo-context"]
    )
    assert cli.main() == 0
    assert captured_calls[-1][2] is False
    capsys.readouterr()

    # --diff-file unrelated to cwd git repo requires explicit --repo-path when context enabled
    unrelated_diff = tmp_path / "other.diff"
    unrelated_diff.write_text(
        "diff --git a/unknown/missing.py b/unknown/missing.py\n"
        "--- a/unknown/missing.py\n+++ b/unknown/missing.py\n@@ -1 +1 @@\n-a\n+b\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(repo)
    monkeypatch.setattr(
        sys,
        "argv",
        ["app.cli", "review", "--diff-file", str(unrelated_diff), "--enable-repo-context"],
    )
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2


def test_cli_diff_matches_repo_root_for_deletion_only_and_mixed_diffs(tmp_path, monkeypatch):
    repo = tmp_path / "repo_del"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True)

    (repo / "keep.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "gone_dir").mkdir()
    (repo / "gone_dir" / "obsolete.py").write_text("def old():\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=repo, check=True)

    # Delete file AND its parent directory, then commit the deletion
    subprocess.run(["git", "rm", "-q", "gone_dir/obsolete.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "remove obsolete"], cwd=repo, check=True)
    assert not (repo / "gone_dir").exists()

    deletion_diff = subprocess.check_output(
        ["git", "-C", str(repo), "diff", "HEAD~1", "HEAD"],
        text=True,
        encoding="utf-8",
    )
    assert cli._diff_matches_repo_root(deletion_diff, repo) is True

    # Plain unified deletion-only diff (no `diff --git` header)
    plain_deletion_diff = (
        "--- gone_dir/obsolete.py\n+++ /dev/null\n@@ -1,2 +0,0 @@\n-def old():\n-    return 1\n"
    )
    assert cli._diff_matches_repo_root(plain_deletion_diff, repo) is True

    # Mixed modified + deleted diff
    mixed_diff = (
        "diff --git a/keep.py b/keep.py\n"
        "--- a/keep.py\n+++ b/keep.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n" + deletion_diff
    )
    assert cli._diff_matches_repo_root(mixed_diff, repo) is True

    # Windows drive paths, wildcard globs (literal pathspec), and traversal must be rejected
    for unsafe in ("C:/Windows/System32/cmd.exe", "C:\\temp\\a.py", "../outside.py", "*.py"):
        bad_diff = f"--- {unsafe}\n+++ /dev/null\n@@ -1 +0,0 @@\n-secret\n"
        assert cli._diff_matches_repo_root(bad_diff, repo) is False

    unrelated_repo = tmp_path / "other_repo"
    unrelated_repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=unrelated_repo, check=True)
    assert cli._diff_matches_repo_root(deletion_diff, unrelated_repo) is False

    # End-to-end CLI invocation with --diff-file + --enable-repo-context on deletion-only diff
    diff_file = tmp_path / "del.diff"
    diff_file.write_text(deletion_diff, encoding="utf-8")

    captured = []

    async def fake_review(diff_text, *, repo_path=None, enable_repo_context=None):
        captured.append((diff_text, repo_path, enable_repo_context))
        return "OK"

    monkeypatch.setattr(cli, "_review", fake_review)
    monkeypatch.setattr(cli, "get_settings", lambda: _settings(repo_context_enabled=False))
    monkeypatch.chdir(repo)
    monkeypatch.setattr(
        sys,
        "argv",
        ["app.cli", "review", "--diff-file", str(diff_file), "--enable-repo-context"],
    )
    assert cli.main() == 0
    assert Path(captured[-1][1]).resolve() == repo.resolve()
    assert captured[-1][2] is True
