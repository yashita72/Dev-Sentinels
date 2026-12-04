# DevSentinels

DevSentinels is an automated pull request review service built with FastAPI,
LangGraph, and Gemini. It analyzes pull request diffs for bugs, security issues,
and refactoring opportunities, then formats the findings as Markdown for GitHub.

## Features

- HMAC-SHA256 verification for GitHub webhook requests
- LangGraph review workflow with bug, security, and refactoring perspectives
- Optional structured single-call review to reduce request volume
- Retry with exponential backoff and automatic Gemini model fallback
- Local CLI for reviewing diff files or uncommitted changes
- Markdown summaries that can be posted to GitHub PRs

## Setup

Use Python 3.10 or newer. Create and activate a virtual environment, then install
the application and test dependencies:

```bash
python -m venv .venv
```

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

Configure environment variables directly or in a local `.env` file:

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `GEMINI_API_KEY` | Yes | — | Google Gemini API key |
| `GEMINI_MODEL` | No | `gemini-3.5-flash-lite` | Primary Gemini model |
| `GEMINI_FALLBACK_MODEL` | No | `gemini-3.5-flash` | Model tried after primary model failures |
| `LLM_MAX_RETRIES` | No | `3` | Attempts per model, from 1 to 6 |
| `REVIEW_MODE` | No | `multi_agent` | `multi_agent` or `single_call` |
| `GITHUB_TOKEN` | For GitHub integration | — | Token with permission to read PRs and post comments |
| `GITHUB_WEBHOOK_SECRET` | For webhook server | — | Secret used to verify GitHub webhook signatures |
| `APP_HOST` | No | `0.0.0.0` | API bind address |
| `APP_PORT` | No | `8000` | API port |
| `DEBUG` | No | `false` | Debug mode |
| `REPO_CONTEXT_ENABLED` | No | `false` | Enable optional repository-aware RAG context retrieval |
| `RAG_TOP_K` | No | `8` | Max retrieved code chunks per review (`1-50`) |
| `RAG_MAX_CONTEXT_CHARS` | No | `12000` | Combined character budget for dependency & retrieved context |
| `RAG_MAX_FILE_BYTES` | No | `200000` | Max bytes per indexed repository file |
| `RAG_MAX_FILES` | No | `500` | Max indexed files per repository |
| `RAG_MAX_TOTAL_BYTES` | No | `2000000` | Max total indexed bytes per repository |
| `RAG_CACHE_SIZE` | No | `16` | In-memory LRU cache entries for clean commits (`0` disables) |
| `RAG_RETRIEVAL_MODE` | No | `bm25` | `bm25` or `hybrid` (BM25 + Gemini semantic retrieval) |
| `RAG_EMBEDDING_MODEL` | No | `gemini-embedding-001` | Gemini embedding model, such as `text-embedding-004` |
| `RAG_EMBEDDING_TIMEOUT` | No | `8` | Maximum seconds for each embedding API request |
| `RAG_ALLOW_PRIVATE_REPOS` | No | `false` | Explicit authorization to send private repo snapshots to Gemini |

`multi_agent` runs three specialized model calls. `single_call` requests a
structured response containing all three review sections in one model call.
Hybrid retrieval is opt-in. If Gemini embeddings fail or time out, retrieval
falls back to BM25; chunk vectors are reused through the repository LRU cache.

## Local CLI review

From this directory, review a unified diff file:

```bash
python -m app.cli review --diff-file path/to/change.diff
```

Or review changes returned by `git diff` in the current repository:

```bash
python -m app.cli review
```

To enable repository-aware context retrieval (BM25 + Python AST chunking + best-effort dependency analysis):

```bash
python -m app.cli review --enable-repo-context
python -m app.cli review --repo-path /path/to/repo --diff-file path/to/change.diff --enable-repo-context
python -m app.cli review --no-repo-context
```

Both CLI modes require `GEMINI_API_KEY`, but do not require GitHub credentials,
a webhook server, or ngrok.

## Run the API

For GitHub webhook processing, configure the GitHub variables and start the API:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Configure a GitHub **pull_request** webhook to send events to
`https://<your-host>/api/webhook/github`. For local webhook testing, expose the
server using a tunnel such as ngrok. Health check: `http://localhost:8000/health`.

## Tests & Evaluation

Run the tests and synthetic evaluation suite from this directory:

```bash
python -m pytest
python -m tests.eval_rag
```

All RAG features are optional (`REPO_CONTEXT_ENABLED=false` by default) and fall back to diff-only review on retrieval errors. For private GitHub repositories, existing diff-only PR review still runs normally, while full repository snapshot context requires `RAG_ALLOW_PRIVATE_REPOS=true`.

## Contributing

See the repository-root [contribution guide](../CONTRIBUTING.md).
