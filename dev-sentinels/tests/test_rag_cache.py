import subprocess
from pathlib import Path

from app.rag.cache import RepositoryIndexCache
from app.rag.chunker import CodeChunker
from app.rag.loader import RepositoryLoader
from app.rag.retriever import BM25Retriever


def _create_committed_repo(repo_dir: Path, filename: str, content: str) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo_dir, check=True)
    (repo_dir / filename).write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", filename], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo_dir, check=True)


def test_cache_hits_misses_and_invalidation_on_commit_or_config(tmp_path):
    repo = tmp_path / "repo_a"
    _create_committed_repo(repo, "app.py", "def f():\n    return 1\n")

    cache = RepositoryIndexCache(max_entries=4)
    loader = RepositoryLoader(repo)
    chunker = CodeChunker(max_chunk_lines=50)

    idx1 = cache.get_or_build(loader, chunker, BM25Retriever)
    assert cache.misses == 1
    assert cache.hits == 0

    idx2 = cache.get_or_build(loader, chunker, BM25Retriever)
    assert cache.hits == 1
    assert idx1 is idx2

    # Config change invalidates cache key
    idx3 = cache.get_or_build(loader, CodeChunker(max_chunk_lines=20), BM25Retriever)
    assert cache.misses == 2
    assert idx3 is not idx1

    # New commit invalidates cache key
    (repo / "app.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "second"], cwd=repo, check=True)
    idx4 = cache.get_or_build(loader, chunker, BM25Retriever)
    assert cache.misses == 3
    assert "return 2" in idx4.files[0].content


def test_cache_bypasses_dirty_working_tree(tmp_path):
    repo = tmp_path / "repo_dirty"
    _create_committed_repo(repo, "app.py", "def f():\n    return 1\n")

    cache = RepositoryIndexCache(max_entries=4)
    loader = RepositoryLoader(repo)
    chunker = CodeChunker()

    # Dirty the working tree
    (repo / "app.py").write_text("def f():\n    return 99\n", encoding="utf-8")
    idx1 = cache.get_or_build(loader, chunker, BM25Retriever)
    idx2 = cache.get_or_build(loader, chunker, BM25Retriever)

    assert cache.bypasses == 2
    assert cache.hits == 0
    assert len(cache) == 0
    assert "return 99" in idx1.files[0].content
    assert idx1 is not idx2


def test_cache_eviction_and_repository_isolation(tmp_path):
    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    repo_c = tmp_path / "repo_c"
    _create_committed_repo(repo_a, "a.py", "def a():\n    return 'a'\n")
    _create_committed_repo(repo_b, "b.py", "def b():\n    return 'b'\n")
    _create_committed_repo(repo_c, "c.py", "def c():\n    return 'c'\n")

    cache = RepositoryIndexCache(max_entries=2)
    chunker = CodeChunker()

    idx_a = cache.get_or_build(RepositoryLoader(repo_a), chunker, BM25Retriever)
    idx_b = cache.get_or_build(RepositoryLoader(repo_b), chunker, BM25Retriever)
    assert len(cache) == 2
    assert idx_a.files[0].path == "a.py"
    assert idx_b.files[0].path == "b.py"

    # Adding repo_c evicts repo_a (LRU)
    cache.get_or_build(RepositoryLoader(repo_c), chunker, BM25Retriever)
    assert len(cache) == 2

    # repo_a must be a miss now
    cache.get_or_build(RepositoryLoader(repo_a), chunker, BM25Retriever)
    assert cache.misses == 4
