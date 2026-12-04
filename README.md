# Dev-Sentinels

[![CI](https://github.com/yashita72/Dev-Sentinels/actions/workflows/ci.yml/badge.svg)](https://github.com/yashita72/Dev-Sentinels/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-workflow-1C3C3C.svg)](https://www.langchain.com/langgraph)
[![MIT License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Dev-Sentinels is an open-source AI code review tool for GitHub pull requests and local changes. It uses FastAPI to accept signed GitHub webhooks or a local CLI diff, then runs a LangGraph workflow with bug, security, and refactoring reviewers powered by Gemini. The resulting review is formatted as Markdown and can be posted as a comment on the pull request.

## Architecture

```mermaid
flowchart LR
    Input[GitHub Webhook / Local CLI] --> API[FastAPI / CLI]
    API --> RAG[Optional RAG Context Node<br/>BM25 + AST + Dependencies]
    RAG --> Workflow[LangGraph Sentinel Workflow]
    Workflow --> Bug[Bug Review]
    Workflow --> Security[Security Review]
    Workflow --> Refactor[Refactoring Review]
    Bug --> Gemini[Gemini 3.5]
    Security --> Gemini
    Refactor --> Gemini
    Gemini --> Comment[GitHub PR Comment / Stdout]
```

> **Backward compatibility:** Repository-aware context retrieval is **disabled by default** (`REPO_CONTEXT_ENABLED=false`). Existing diff-only CLI and webhook workflows continue to work unchanged, and any retrieval failure falls back gracefully to diff-only review.

## Example review

```markdown
## Dev-Sentinels Review

### Bugs
- **[High]** Handle an empty response before indexing the first result.
  - This path raises an `IndexError` when the service returns no results.

### Security
- No security issues found.

### Refactoring
- Consider extracting the repeated validation into a helper.
```

## Quickstart

Both modes run from `dev-sentinels/`. Python 3.11+ is recommended.

```bash
git clone https://github.com/yashita72/Dev-Sentinels.git
cd Dev-Sentinels/dev-sentinels
python -m venv .venv
```

Activate the virtual environment and install dependencies:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS/Linux
source .venv/bin/activate
```

```bash
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set `GEMINI_API_KEY`. The local CLI does not
need GitHub credentials.

### Local CLI Mode

GitHub and local reviews skip dependency lockfiles (npm, Yarn, pnpm and Poetry), minified JavaScript and files in `dist/` directories.

Review the current working tree's diff:

```bash
python -m app.cli review
```

Or provide a unified diff:

```bash
python -m app.cli review --diff-file path/to/change.diff
```

To enable optional **repository-aware RAG context** (Python AST chunking, BM25 retrieval of callers/tests, and best-effort dependency analysis):

```bash
python -m app.cli review --enable-repo-context
python -m app.cli review --repo-path /path/to/repo --diff-file path/to/change.diff --enable-repo-context
```

### Webhook Server Mode

For GitHub integration, also set `GITHUB_TOKEN` and `GITHUB_WEBHOOK_SECRET` in
`.env`, then start the server:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Configure a GitHub **pull_request** webhook to send requests to
`https://<your-host>/api/webhook/github`. The service processes `opened`,
`synchronize`, and `reopened` actions. The health endpoint is available at
`http://localhost:8000/health`.

### Tests & Evaluation

From `dev-sentinels/`, run:

```bash
python -m pytest
python -m tests.eval_rag
```

On the 7-case synthetic evaluation suite (`tests/eval_rag.py`, with mocked Gemini responses):
- **Retrieval recall**: `1.0` | **Dependency precision / recall / F1**: `1.0 / 1.0 / 1.0` (0.0 FPR)
- **Average retrieval latency**: `~130 ms` | **LLM calls**: unchanged (`21` vs `21` in `multi_agent` mode)
- **Live Gemini accuracy**: unverified in automated evaluation (mocked LLM calls).

### Known Limitations & Privacy

- Python AST chunking and signature-mismatch detection apply to Python; other languages use line-based chunking and lexical BM25 retrieval.
- Dynamic Python patterns (`*args`/`**kwargs`, reflection, inheritance overrides) are not statically resolved.
- For GitHub webhooks, private repository snapshot retrieval is blocked unless `RAG_ALLOW_PRIVATE_REPOS=true` is explicitly set (existing diff-only PR review still runs normally). Secrets matching common patterns are redacted before external LLM calls.

## Roadmap & Contributing

See the [contribution guide](CONTRIBUTING.md) for development setup and pull
request guidance. Help shape the roadmap by [opening an issue](https://github.com/yashita72/Dev-Sentinels/issues)
or contributing an improvement.

## License

Dev-Sentinels is distributed under the [MIT License](LICENSE).
