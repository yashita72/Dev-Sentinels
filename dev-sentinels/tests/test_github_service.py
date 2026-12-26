from types import SimpleNamespace

import pytest

from app.services import github_service


class FakeResponse:
    def __init__(self, payload=None):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeAsyncClient:
    def __init__(self, *args, **kwargs):
        self.get_calls = []
        self.patch_calls = []
        self.post_calls = []
        self.comments = []
        self.response = FakeResponse()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    async def get(self, url, **kwargs):
        self.get_calls.append((url, kwargs))
        return FakeResponse(self.comments)

    async def patch(self, url, **kwargs):
        self.patch_calls.append((url, kwargs))
        return self.response

    async def post(self, url, **kwargs):
        self.post_calls.append((url, kwargs))
        return self.response


@pytest.fixture
def github_client(monkeypatch):
    monkeypatch.setattr(
        github_service,
        "get_settings",
        lambda: SimpleNamespace(GITHUB_TOKEN="test-token"),
    )

    def create_client(*args, **kwargs):
        return client

    client = FakeAsyncClient()
    monkeypatch.setattr(github_service.httpx, "AsyncClient", create_client)
    return client


@pytest.mark.asyncio
async def test_existing_review_comment_is_updated(github_client):
    service = github_service.GitHubService()
    github_client.comments = [{"id": 42, "body": "Existing review\n<!-- devsentinels-review -->"}]

    success = await service.post_pr_comment("owner/repo", 7, "Updated review")

    assert success
    assert github_client.patch_calls[0][0] == (
        "https://api.github.com/repos/owner/repo/issues/comments/42"
    )
    assert github_client.patch_calls[0][1]["json"] == {"body": "Updated review"}
    assert github_client.post_calls == []


@pytest.mark.asyncio
async def test_missing_review_comment_is_created(github_client):
    service = github_service.GitHubService()
    github_client.comments = [{"id": 24, "body": "A different comment"}]

    success = await service.post_pr_comment("owner/repo", 7, "New review")

    assert success
    assert github_client.patch_calls == []
    assert github_client.post_calls[0][0] == (
        "https://api.github.com/repos/owner/repo/issues/7/comments"
    )
    assert github_client.post_calls[0][1]["json"] == {"body": "New review"}
