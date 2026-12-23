# Contributing to Dev-Sentinels

Thanks for helping improve Dev-Sentinels. Contributions are welcome for bug fixes,
review quality, documentation, tests, and developer experience.

## Development setup

Use Python 3.10 or newer. From the repository root:

```bash
cd dev-sentinels
python -m venv .venv
```

Activate the virtual environment and install dependencies:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

```bash
# macOS/Linux
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Set `GEMINI_API_KEY` before running a review. The default models are
`gemini-3.5-flash-lite` (primary) and `gemini-3.5-flash` (fallback). For webhook/API
development, also configure `GITHUB_TOKEN` and `GITHUB_WEBHOOK_SECRET`. Do not
commit credentials, local `.env` files, or generated review data.

## Run a local review

From `dev-sentinels/`, pass a unified diff file or review the current working tree:

```bash
python -m app.cli review --diff-file path/to/change.diff
python -m app.cli review
python -m app.cli review --enable-repo-context
```

The CLI calls Gemini directly and does not require a webhook server, ngrok, or
GitHub credentials.

## Tests and pull requests

Run the same checks as CI from `dev-sentinels/`:

```bash
python -m pip install ruff==0.16.3
python -m ruff check .
python -m ruff format --check .
```

Then run the tests:

```bash
python -m pytest
```

Pull requests should describe the user-facing change, include focused tests for
new behavior, and update relevant documentation. The CI workflow runs the test
suite on pushes and pull requests.
