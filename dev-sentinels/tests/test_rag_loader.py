import subprocess
from pathlib import Path

import pytest

from app.rag.loader import RepositoryLoader, is_sensitive_or_excluded_path


def _init_git_repo(repo_dir: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo_dir, check=True)


def test_loader_excludes_sensitive_and_generated_files(tmp_path):
    _init_git_repo(tmp_path)
    files = {
        "src/app.py": "def run():\n    return 1\n",
        ".env": "GEMINI_API_KEY=secret\n",
        ".env.production": "DB_PASS=secret\n",
        ".env.example": "GEMINI_API_KEY=\n",
        "secrets/server.pem": "-----BEGIN PRIVATE KEY-----\nabc\n",
        "credentials.json": '{"type": "service_account"}\n',
        "package-lock.json": '{"lockfileVersion": 3}\n',
        "node_modules/pkg/index.js": "module.exports = 1;\n",
        "dist/bundle.min.js": "console.log(1);\n",
    }
    for rel, content in files.items():
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    (tmp_path / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")

    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=tmp_path, check=True)

    loaded = RepositoryLoader(tmp_path).load_files()
    loaded_paths = {f.path for f in loaded}

    assert loaded_paths == {"src/app.py", ".env.example"}
    assert is_sensitive_or_excluded_path(".env")
    assert is_sensitive_or_excluded_path("certs/key.key")
    assert not is_sensitive_or_excluded_path("src/app.py")


def test_loader_handles_empty_repository(tmp_path):
    _init_git_repo(tmp_path)
    loaded = RepositoryLoader(tmp_path).load_files()
    assert loaded == []
    assert RepositoryLoader(tmp_path).get_head_sha() is None


def test_loader_detects_uncommitted_working_tree_changes(tmp_path):
    _init_git_repo(tmp_path)
    app_file = tmp_path / "main.py"
    app_file.write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
    subprocess.run(["git", "add", "main.py"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=tmp_path, check=True)

    loader = RepositoryLoader(tmp_path)
    assert not loader.has_dirty_working_tree()

    app_file.write_text("def greet(name):\n    return f'hi {name}'\n", encoding="utf-8")
    assert loader.has_dirty_working_tree()

    loaded = loader.load_files()
    assert len(loaded) == 1
    assert loaded[0].is_dirty is True
    assert "def greet(name):" in loaded[0].content


def test_loader_blocks_path_traversal_and_symlinks(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("TOP_SECRET", encoding="utf-8")

    inside = repo / "safe.py"
    inside.write_text("x = 1\n", encoding="utf-8")

    loader = RepositoryLoader(repo, allow_non_git=True)
    assert loader._resolve_safe_file("../outside_secret.txt") is None
    assert loader._resolve_safe_file("/etc/passwd") is None
    assert loader._resolve_safe_file("safe.py") == inside.resolve()

    # Verify symlink rejection deterministically even on Windows without symlink privileges
    original_is_symlink = Path.is_symlink

    def fake_is_symlink(self: Path) -> bool:
        if self.name == "safe.py":
            return True
        return original_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", fake_is_symlink)
    assert loader._resolve_safe_file("safe.py") is None
