"""
Reproducible Evaluation Suite for Dev-Sentinels Repository-Aware RAG.

Compares the diff-only pipeline against the repository-aware pipeline on
labelled synthetic Git repositories. Measures deterministic retrieval recall,
dependency finding precision/recall/F1/FPR, latency, prompt size, and LLM call
counts. Does NOT run live Gemini calls; live LLM accuracy is marked unverified.

Run from `dev-sentinels/`:
    python -m tests.eval_rag
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("GEMINI_API_KEY", "eval-mock-key")

from app.agents import graph
from app.rag.chunker import CodeChunker
from app.rag.dependencies import DependencyAnalyzer
from app.rag.loader import RepositoryLoader
from app.rag.retriever import BM25Retriever, DiffQueryExtractor


@dataclass(frozen=True)
class EvalCase:
    name: str
    files: dict[str, str]
    modified_files: dict[str, str]
    expected_retrieved_files: tuple[str, ...]
    expect_breaking_finding: bool
    expected_finding_kind: str | None = None


EVAL_CASES: tuple[EvalCase, ...] = (
    EvalCase(
        name="incompatible_signature_change",
        files={
            "app/pricing.py": "def calc(price: float, rate: float) -> float:\n    return price * (1 - rate)\n",
            "app/checkout.py": "from app.pricing import calc\n\ndef pay(p: float) -> float:\n    return calc(p, 0.1)\n",
            "tests/test_pricing.py": "from app.pricing import calc\n\ndef test_calc():\n    assert calc(10, 0.2) == 8\n",
        },
        modified_files={
            "app/pricing.py": "def calc(price: float, rate: float, vip: bool) -> float:\n    return price * (1 - rate)\n",
        },
        expected_retrieved_files=("app/checkout.py", "tests/test_pricing.py"),
        expect_breaking_finding=True,
        expected_finding_kind="signature_mismatch",
    ),
    EvalCase(
        name="renamed_symbol",
        files={
            "app/auth.py": "def verify_token(tok: str) -> bool:\n    return bool(tok)\n",
            "app/api.py": "from app.auth import verify_token\n\ndef handle(t: str) -> bool:\n    return verify_token(t)\n",
        },
        modified_files={
            "app/auth.py": "def validate_jwt(tok: str) -> bool:\n    return bool(tok)\n",
        },
        expected_retrieved_files=("app/api.py",),
        expect_breaking_finding=True,
        expected_finding_kind="renamed_or_removed_reference",
    ),
    EvalCase(
        name="cross_file_import_change",
        files={
            "app/store.py": "def load_user(uid: int) -> dict:\n    return {'id': uid}\n",
            "app/profile.py": "from app.store import load_user\n\ndef get_name(uid: int) -> str:\n    return str(load_user(uid))\n",
        },
        modified_files={
            "app/store.py": "def load_user(uid: int, include_meta: bool) -> dict:\n    return {'id': uid}\n",
        },
        expected_retrieved_files=("app/profile.py",),
        expect_breaking_finding=True,
        expected_finding_kind="signature_mismatch",
    ),
    EvalCase(
        name="ambiguous_reference",
        files={
            "app/a.py": "def run_job(x: int) -> int:\n    return x\n",
            "app/b.py": "def run_job(x: int) -> int:\n    return x * 2\n",
            "app/worker.py": "def start():\n    return run_job(1)\n",
        },
        modified_files={
            "app/a.py": "def run_job(x: int, y: int) -> int:\n    return x + y\n",
        },
        expected_retrieved_files=("app/worker.py",),
        expect_breaking_finding=False,  # ambiguous_reference is heuristic, not confirmed breaking
        expected_finding_kind=None,
    ),
    EvalCase(
        name="backward_compatible_default_arg",
        files={
            "app/pricing.py": "def calc(price: float, rate: float) -> float:\n    return price * (1 - rate)\n",
            "app/checkout.py": "from app.pricing import calc\n\ndef pay(p: float) -> float:\n    return calc(p, 0.1)\n",
        },
        modified_files={
            "app/pricing.py": "def calc(price: float, rate: float, vip: bool = False) -> float:\n    return price * (1 - rate)\n",
        },
        expected_retrieved_files=("app/checkout.py",),
        expect_breaking_finding=False,
    ),
    EvalCase(
        name="unrelated_modification",
        files={
            "app/logger.py": "def log_msg(msg: str) -> None:\n    print(msg)\n",
            "app/math_ops.py": "def add(a: int, b: int) -> int:\n    return a + b\n",
        },
        modified_files={
            "app/logger.py": "def log_msg(msg: str) -> None:\n    # formatted\n    print(f'[LOG] {msg}')\n",
        },
        expected_retrieved_files=(),
        expect_breaking_finding=False,
    ),
    EvalCase(
        name="clean_pr_no_defects",
        files={
            "app/config_loader.py": "def get_timeout() -> int:\n    return 30\n",
            "app/client.py": "from app.config_loader import get_timeout\n\ndef fetch() -> int:\n    return get_timeout()\n",
        },
        modified_files={
            "app/config_loader.py": 'def get_timeout() -> int:\n    """Return default timeout in seconds."""\n    return 30\n',
        },
        expected_retrieved_files=("app/client.py",),
        expect_breaking_finding=False,
    ),
)


def _setup_repo(root: Path, case: EvalCase) -> str:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "eval@example.com"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "Eval"], cwd=root, check=True)
    for rel, content in case.files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=root, check=True)
    for rel, content in case.modified_files.items():
        (root / rel).write_text(content, encoding="utf-8")
    return subprocess.check_output(["git", "-C", str(root), "diff"], text=True, encoding="utf-8")


async def run_evaluation() -> dict[str, float | int | str]:
    total_expected_retrieval = 0
    total_hit_retrieval = 0
    tp = fp = fn = tn = 0
    retrieval_latencies_ms: list[float] = []
    diff_only_latencies_ms: list[float] = []
    rag_latencies_ms: list[float] = []
    diff_only_prompt_chars: list[int] = []
    rag_prompt_chars: list[int] = []
    diff_only_llm_calls = 0
    rag_llm_calls = 0

    for case in EVAL_CASES:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            diff = _setup_repo(repo, case)

            # 1. Deterministic retrieval + dependency analysis metrics
            t_ret0 = time.perf_counter()
            files = RepositoryLoader(repo).load_files()
            chunks = CodeChunker().chunk_files(files)
            retriever = BM25Retriever()
            retriever.index(chunks)
            results = retriever.retrieve(DiffQueryExtractor.extract(diff), top_k=8)
            dep_report = DependencyAnalyzer().analyze(files, chunks, diff)
            retrieval_latencies_ms.append((time.perf_counter() - t_ret0) * 1000.0)

            retrieved_paths = {r.chunk.file_path for r in results}
            for exp_path in case.expected_retrieved_files:
                total_expected_retrieval += 1
                if exp_path in retrieved_paths:
                    total_hit_retrieval += 1

            breaking_findings = [
                f
                for f in dep_report.findings
                if f.kind in ("signature_mismatch", "renamed_or_removed_reference")
            ]
            predicted_breaking = bool(breaking_findings)
            if case.expect_breaking_finding and predicted_breaking:
                tp += 1
            elif not case.expect_breaking_finding and predicted_breaking:
                fp += 1
            elif case.expect_breaking_finding and not predicted_breaking:
                fn += 1
            else:
                tn += 1

            # 2. End-to-end graph comparison (mocked Gemini)
            settings = SimpleNamespace(
                GEMINI_MODEL="gemini-primary",
                GEMINI_FALLBACK_MODEL="gemini-fallback",
                LLM_MAX_RETRIES=1,
                REVIEW_MODE="multi_agent",
                REPO_CONTEXT_ENABLED=True,
                RAG_TOP_K=8,
                RAG_MAX_CONTEXT_CHARS=12000,
                RAG_MAX_FILE_BYTES=200000,
                RAG_MAX_FILES=500,
                RAG_MAX_TOTAL_BYTES=2000000,
                RAG_CACHE_SIZE=0,
            )

            base_state = {
                "repo_name": case.name,
                "pr_number": 0,
                "pr_title": case.name,
                "pr_author": "eval",
                "diff_text": diff,
                "bug_review": None,
                "security_review": None,
                "refactoring_review": None,
                "final_summary": None,
                "error": None,
                "repo_path": str(repo),
            }

            async def fake_llm(_sys, user_prompt, *, structured_output=False):
                return "No issues found."

            with patch.object(graph, "get_settings", return_value=settings):
                # Diff-only
                d_prompts = []

                async def spy_diff_llm(_sys, user_prompt, *, structured_output=False):
                    d_prompts.append(len(user_prompt))
                    return "No issues found."

                t0 = time.perf_counter()
                with patch.object(
                    graph, "_invoke_with_retry_and_fallback", side_effect=spy_diff_llm
                ):
                    await graph.build_review_graph("multi_agent").ainvoke(
                        {**base_state, "enable_repo_context": False}
                    )
                diff_only_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                diff_only_llm_calls += len(d_prompts)
                diff_only_prompt_chars.append(d_prompts[0])

                # Repo-aware
                r_prompts = []

                async def spy_rag_llm(_sys, user_prompt, *, structured_output=False):
                    r_prompts.append(len(user_prompt))
                    return "No issues found."

                t1 = time.perf_counter()
                with patch.object(
                    graph, "_invoke_with_retry_and_fallback", side_effect=spy_rag_llm
                ):
                    await graph.build_review_graph("multi_agent").ainvoke(
                        {**base_state, "enable_repo_context": True}
                    )
                rag_latencies_ms.append((time.perf_counter() - t1) * 1000.0)
                rag_llm_calls += len(r_prompts)
                rag_prompt_chars.append(r_prompts[0])

    retrieval_recall = (
        (total_hit_retrieval / total_expected_retrieval) if total_expected_retrieval else 1.0
    )
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    return {
        "cases": len(EVAL_CASES),
        "retrieval_recall": round(retrieval_recall, 4),
        "dep_precision": round(precision, 4),
        "dep_recall": round(recall, 4),
        "dep_f1": round(f1, 4),
        "dep_fpr": round(fpr, 4),
        "avg_retrieval_ms": round(sum(retrieval_latencies_ms) / len(retrieval_latencies_ms), 2),
        "avg_diff_only_ms": round(sum(diff_only_latencies_ms) / len(diff_only_latencies_ms), 2),
        "avg_rag_ms": round(sum(rag_latencies_ms) / len(rag_latencies_ms), 2),
        "avg_diff_only_chars": round(sum(diff_only_prompt_chars) / len(diff_only_prompt_chars), 1),
        "avg_rag_chars": round(sum(rag_prompt_chars) / len(rag_prompt_chars), 1),
        "diff_only_llm_calls": diff_only_llm_calls,
        "rag_llm_calls": rag_llm_calls,
        "live_llm_accuracy": "unverified (mocked Gemini calls)",
    }


if __name__ == "__main__":
    summary = asyncio.run(run_evaluation())
    for k, v in summary.items():
        print(f"{k}: {v}")
