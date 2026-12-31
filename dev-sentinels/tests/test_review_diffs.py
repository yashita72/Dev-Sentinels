import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app import cli
from app.services import github_service


def patch(path):
    return (
        f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-before\n+after\n"
    )


source = patch("src/keep this.js") + patch("src/distribution/file.js")
generated = "".join(
    patch(path)
    for path in (
        "package-lock.json",
        "web/yarn.lock",
        "web/pnpm-lock.yaml",
        "api/poetry.lock",
        "assets/vendor.min.js",
        "dist/index.js",
        "web/dist/bundle.css",
    )
)
mixed = generated + source


@pytest.mark.asyncio
async def test_github_review_keeps_only_source(monkeypatch):
    client = AsyncMock()
    client.__aenter__.return_value = client
    client.get.return_value = SimpleNamespace(status_code=200, text=mixed)
    monkeypatch.setattr(github_service.httpx, "AsyncClient", lambda **kwargs: client)
    monkeypatch.setattr(
        github_service, "get_settings", lambda: SimpleNamespace(GITHUB_TOKEN="test")
    )
    assert await github_service.GitHubService().fetch_pr_diff("owner/repo", 1) == source


def test_cli_reads_mixed_diff_file(tmp_path):
    diff_file = tmp_path / "review.diff"
    diff_file.write_text(mixed, encoding="utf-8")
    assert cli._read_diff(str(diff_file)) == source
    diff_file.write_text(generated, encoding="utf-8")
    assert cli._read_diff(str(diff_file)) == ""


def test_cli_reads_working_tree(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q"], check=True)
    for name in ("yarn.lock", "main.py"):
        (tmp_path / name).write_text("before\n", encoding="utf-8")
    subprocess.run(["git", "add", "--", "yarn.lock", "main.py"], check=True)
    for name in ("yarn.lock", "main.py"):
        (tmp_path / name).write_text("after\n", encoding="utf-8")
    expected = subprocess.check_output(["git", "diff", "--", "main.py"], text=True)
    assert cli._read_diff(None) == expected


def test_plain_unified_diff_preserves_header_like_hunk_lines(tmp_path):
    keep = "--- src/file.py\n+++ src/file.py\n@@ -1 +1 @@\n--- sample\n+++ dist/example\n"
    removed = "--- dist/old.js\n+++ /dev/null\n@@ -1 +0,0 @@\n-compiled\n"
    path = tmp_path / "review.diff"
    path.write_text(keep + removed, encoding="utf-8")
    assert cli._read_diff(str(path)) == keep
