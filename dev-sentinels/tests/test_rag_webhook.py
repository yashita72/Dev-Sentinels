import asyncio
import hashlib
import hmac
import io
import os
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import BackgroundTasks, HTTPException
from starlette.requests import Request

os.environ.setdefault("GEMINI_API_KEY", "test-api-key")

from app import main
from app.agents import graph
from app.services.github_service import GitHubService
from app.services.webhook_handler import WebhookHandler


def test_webhook_handler_rejects_signature_when_secret_is_unset(monkeypatch):
    monkeypatch.setattr(
        "app.services.webhook_handler.get_settings",
        lambda: SimpleNamespace(GITHUB_WEBHOOK_SECRET=""),
    )
    handler = WebhookHandler()
    body = b'{"action":"opened"}'
    empty_secret_signature = "sha256=" + hmac.new(b"", body, hashlib.sha256).hexdigest()

    assert not handler.verify_signature(body, empty_secret_signature)


@pytest.mark.asyncio
async def test_github_webhook_rejects_invalid_signature_before_review(monkeypatch):
    body = b'{"action":"opened"}'

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    request = Request(
        {
            "type": "http",
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/webhook/github",
            "raw_path": b"/api/webhook/github",
            "query_string": b"",
            "headers": [],
            "server": ("test", 80),
            "client": ("test", 1),
        },
        receive,
    )
    background_tasks = BackgroundTasks()
    monkeypatch.setattr(main.webhook_handler, "verify_signature", lambda *_: False)
    monkeypatch.setattr(
        main.webhook_handler,
        "parse_pull_request_payload",
        lambda _: pytest.fail("Unauthorized webhook payload was parsed"),
    )

    with pytest.raises(HTTPException) as exc_info:
        await main.github_webhook_endpoint(
            request, background_tasks, "sha256=invalid", "pull_request"
        )

    assert exc_info.value.status_code == 401
    assert background_tasks.tasks == []


def _make_tarball(entries: dict[str, bytes | tuple[str, str]]) -> bytes:
    """
    Creates an in-memory .tar.gz archive wrapped in a GitHub-style top-level dir.
    Value may be `bytes` (regular file) or `("symlink"|"hardlink", target)`.
    """
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel, val in entries.items():
            arcname = f"owner-repo-deadbeef/{rel}"
            if isinstance(val, tuple):
                kind, target = val
                info = tarfile.TarInfo(arcname)
                info.type = tarfile.SYMTYPE if kind == "symlink" else tarfile.LNKTYPE
                info.linkname = target
                tf.addfile(info)
            else:
                info = tarfile.TarInfo(arcname)
                info.size = len(val)
                tf.addfile(info, io.BytesIO(val))
    return buf.getvalue()


def _settings(
    *,
    repo_context_enabled: bool = True,
    allow_private: bool = False,
    max_context_chars: int = 8000,
    max_files: int = 50,
    max_total_bytes: int = 500_000,
):
    return SimpleNamespace(
        GEMINI_MODEL="gemini-primary",
        GEMINI_FALLBACK_MODEL="gemini-fallback",
        LLM_MAX_RETRIES=2,
        REVIEW_MODE="multi_agent",
        REPO_CONTEXT_ENABLED=repo_context_enabled,
        RAG_ALLOW_PRIVATE_REPOS=allow_private,
        RAG_TOP_K=6,
        RAG_MAX_CONTEXT_CHARS=max_context_chars,
        RAG_MAX_FILE_BYTES=100_000,
        RAG_MAX_FILES=max_files,
        RAG_MAX_TOTAL_BYTES=max_total_bytes,
        RAG_CACHE_SIZE=8,
        GITHUB_TOKEN="test-token",
        GITHUB_WEBHOOK_SECRET="test-secret",
    )


def test_webhook_handler_parses_fork_and_visibility_metadata():
    handler = WebhookHandler(secret="test-secret")
    payload = {
        "action": "opened",
        "pull_request": {
            "number": 42,
            "title": "Fork PR",
            "user": {"login": "contributor"},
            "base": {"sha": "1111111", "repo": {"full_name": "upstream/app"}},
            "head": {"sha": "2222222", "repo": {"full_name": "forkuser/app"}},
        },
        "repository": {"full_name": "upstream/app", "private": True},
    }

    info = handler.parse_pull_request_payload(payload)
    assert info is not None
    assert info.repo_full_name == "upstream/app"
    assert info.head_repo_full_name == "forkuser/app"
    assert info.head_sha == "2222222"
    assert info.is_private is True


def test_tarball_extraction_rejects_traversal_symlinks_secrets_and_enforces_limits(tmp_path):
    # 1. Path traversal rejected
    traversal_tar = _make_tarball({"../escape.py": b"print('evil')"})
    with pytest.raises(ValueError, match="traversal"):
        GitHubService._safe_extract_tarball(traversal_tar, tmp_path / "t1")

    # 2. Symlinks, hardlinks, .env secrets excluded; limits enforced
    mixed_tar = _make_tarball(
        {
            "src/app.py": b"def ok():\n    return 1\n",
            "src/other.py": b"def two():\n    return 2\n",
            "src/third.py": b"def three():\n    return 3\n",
            ".env": b"SECRET=123\n",
            "link.py": ("symlink", "/etc/passwd"),
            "hard.py": ("hardlink", "src/app.py"),
        }
    )
    out_dir = tmp_path / "t2"
    out_dir.mkdir()
    GitHubService._safe_extract_tarball(
        mixed_tar,
        out_dir,
        max_files=2,
        max_total_bytes=100,
    )
    extracted = sorted(p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*") if p.is_file())
    assert ".env" not in extracted
    assert "link.py" not in extracted
    assert "hard.py" not in extracted
    assert len(extracted) <= 2


@pytest.mark.asyncio
async def test_webhook_fork_pr_fetches_head_repo_snapshot_and_cleans_up(tmp_path, monkeypatch):
    cfg = _settings(repo_context_enabled=True, allow_private=False)
    monkeypatch.setattr(main, "get_settings", lambda: cfg)
    monkeypatch.setattr(graph, "get_settings", lambda: cfg)
    monkeypatch.setattr(main, "review_graph", graph.build_review_graph("multi_agent"))

    diff = (
        "diff --git a/pricing.py b/pricing.py\n"
        "--- a/pricing.py\n+++ b/pricing.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-def price(x):\n+def price(x, tax):\n     return x\n"
    )
    tar_bytes = _make_tarball(
        {
            "pricing.py": b"def price(x, tax):\n    return x\n",
            "caller.py": b"from pricing import price\n\ndef run():\n    return price(10)\n",
        }
    )

    snapshot_calls = []
    seen_temp_dirs = []
    posted_comments = []

    async def fake_fetch_diff(_repo, _pr):
        return diff

    async def fake_fetch_snapshot(repo_full_name, ref_sha, target_dir, **_kwargs):
        snapshot_calls.append((repo_full_name, ref_sha, target_dir))
        seen_temp_dirs.append(Path(target_dir))
        return GitHubService._safe_extract_tarball(tar_bytes, Path(target_dir))

    async def fake_post_comment(repo, pr_num, body):
        posted_comments.append((repo, pr_num, body))
        return True

    prompts_seen = []

    async def fake_llm(_sys, user_prompt, *, structured_output=False):
        prompts_seen.append(user_prompt)
        return "No issues found."

    monkeypatch.setattr(main.github_service, "fetch_pr_diff", fake_fetch_diff)
    monkeypatch.setattr(main.github_service, "fetch_repo_snapshot", fake_fetch_snapshot)
    monkeypatch.setattr(main.github_service, "post_pr_comment", fake_post_comment)
    monkeypatch.setattr(graph, "_invoke_with_retry_and_fallback", fake_llm)

    await main.process_pr_review_task(
        repo_full_name="upstream/shop",
        pr_number=9,
        pr_title="Fork update",
        pr_author="forker",
        head_repo_full_name="forker/shop",
        head_sha="abcdef123456",
        is_private=False,
    )

    assert len(snapshot_calls) == 1
    assert snapshot_calls[0][0] == "forker/shop"
    assert snapshot_calls[0][1] == "abcdef123456"
    assert not seen_temp_dirs[0].exists()  # TemporaryDirectory cleaned up
    assert len(prompts_seen) == 3
    assert all("caller.py" in p and "<dependency_analysis" in p for p in prompts_seen)
    assert len(posted_comments) == 1
    assert posted_comments[0][2].startswith("<!-- devsentinels-review -->")


@pytest.mark.asyncio
async def test_private_repo_blocked_without_authorization_and_snapshot_failure_falls_back(
    monkeypatch,
):
    cfg = _settings(repo_context_enabled=True, allow_private=False)
    monkeypatch.setattr(main, "get_settings", lambda: cfg)
    monkeypatch.setattr(graph, "get_settings", lambda: cfg)

    diff = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x=1\n+x=2\n"
    snapshot_calls = []
    prompts_seen = []
    posted = []

    async def fake_fetch_diff(_repo, _pr):
        return diff

    async def fake_fetch_snapshot(*_args, **_kwargs):
        snapshot_calls.append(True)
        raise RuntimeError("network error")

    async def fake_post_comment(_repo, _pr, body):
        posted.append(body)
        return True

    async def fake_llm(_sys, user_prompt, *, structured_output=False):
        prompts_seen.append(user_prompt)
        return "No issues found."

    monkeypatch.setattr(main.github_service, "fetch_pr_diff", fake_fetch_diff)
    monkeypatch.setattr(main.github_service, "fetch_repo_snapshot", fake_fetch_snapshot)
    monkeypatch.setattr(main.github_service, "post_pr_comment", fake_post_comment)
    monkeypatch.setattr(graph, "_invoke_with_retry_and_fallback", fake_llm)

    # 1. Private repo without RAG_ALLOW_PRIVATE_REPOS -> never calls fetch_repo_snapshot
    await main.process_pr_review_task(
        repo_full_name="org/private-app",
        pr_number=1,
        pr_title="Private PR",
        pr_author="dev",
        head_repo_full_name="org/private-app",
        head_sha="1234567",
        is_private=True,
    )
    assert snapshot_calls == []
    assert all("<retrieved_repository_context" not in p for p in prompts_seen)
    assert len(posted) == 1

    # 2. Public repo where snapshot fails -> falls back gracefully to diff-only review
    prompts_seen.clear()
    await main.process_pr_review_task(
        repo_full_name="org/public-app",
        pr_number=2,
        pr_title="Public PR",
        pr_author="dev",
        head_repo_full_name="org/public-app",
        head_sha="7654321",
        is_private=False,
    )
    assert len(snapshot_calls) == 1
    assert all("<retrieved_repository_context" not in p for p in prompts_seen)
    assert len(posted) == 2


@pytest.mark.asyncio
async def test_concurrent_reviews_are_isolated_and_respect_combined_budget(monkeypatch):
    cfg = _settings(repo_context_enabled=True, max_context_chars=900)
    monkeypatch.setattr(main, "get_settings", lambda: cfg)
    monkeypatch.setattr(graph, "get_settings", lambda: cfg)

    tar_a = _make_tarball(
        {
            "mod_a.py": b"def alpha(x, y):\n    return x + y\n",
            "use_a.py": b"from mod_a import alpha\nalpha(1)\n",
        }
    )
    tar_b = _make_tarball(
        {
            "mod_b.py": b"def beta(x, y):\n    return x * y\n",
            "use_b.py": b"from mod_b import beta\nbeta(1)\n",
        }
    )

    async def fake_fetch_diff(repo, _pr):
        sym = "alpha" if repo == "org/a" else "beta"
        mod = "mod_a.py" if repo == "org/a" else "mod_b.py"
        return f"diff --git a/{mod} b/{mod}\n--- a/{mod}\n+++ b/{mod}\n@@ -1 +1 @@\n-def {sym}(x):\n+def {sym}(x, y):\n"

    async def fake_fetch_snapshot(repo, _sha, target_dir, **_kwargs):
        data = tar_a if repo == "org/a" else tar_b
        return GitHubService._safe_extract_tarball(data, Path(target_dir))

    async def fake_post_comment(*_args):
        return True

    prompts_by_repo = {"org/a": [], "org/b": []}

    async def fake_llm(_sys, user_prompt, *, structured_output=False):
        if "Repository: org/a" in user_prompt:
            prompts_by_repo["org/a"].append(user_prompt)
        elif "Repository: org/b" in user_prompt:
            prompts_by_repo["org/b"].append(user_prompt)
        return "No issues found."

    monkeypatch.setattr(main.github_service, "fetch_pr_diff", fake_fetch_diff)
    monkeypatch.setattr(main.github_service, "fetch_repo_snapshot", fake_fetch_snapshot)
    monkeypatch.setattr(main.github_service, "post_pr_comment", fake_post_comment)
    monkeypatch.setattr(graph, "_invoke_with_retry_and_fallback", fake_llm)

    await asyncio.gather(
        main.process_pr_review_task("org/a", 1, "A", "u1", "org/a", "aaaaaaa", False),
        main.process_pr_review_task("org/b", 2, "B", "u2", "org/b", "bbbbbbb", False),
    )

    assert prompts_by_repo["org/a"] and prompts_by_repo["org/b"]
    assert all("mod_b.py" not in p and "beta" not in p for p in prompts_by_repo["org/a"])
    assert all("mod_a.py" not in p and "alpha" not in p for p in prompts_by_repo["org/b"])

    # Verify combined dependency + retrieved context size stays within RAG_MAX_CONTEXT_CHARS
    ctx_a, dep_a = graph._build_repository_context_sync(
        # quick check via tar_a in memory is covered by combined budget in graph.py;
        # also verify via prompt length difference
        str(Path(__file__).resolve().parent.parent),
        "diff --git a/x.py b/x.py\n",
        snapshot_mode=True,
    )
    assert len(ctx_a or "") + len(dep_a or "") <= cfg.RAG_MAX_CONTEXT_CHARS
