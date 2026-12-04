"""
GitHub Service module.
Handles interaction with GitHub REST API:
- Fetching Pull Request unified diffs
- Posting review comments to Pull Requests
"""

import io
import logging
import re
import tarfile
from pathlib import Path, PurePosixPath
from typing import Optional
import httpx

from app.config import get_settings
from app.rag.loader import is_sensitive_or_excluded_path
from app.services.diff_filter import filter_review_diff

logger = logging.getLogger(__name__)
REVIEW_MARKER = "<!-- devsentinels-review -->"
GITHUB_API_URL = "https://api.github.com"
_REPO_FULL_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
_GIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")


class GitHubService:
    """
    Service client for interacting with GitHub Pull Requests and Comments.
    """

    def __init__(self, token: Optional[str] = None):
        settings = get_settings()
        self.token = token or settings.GITHUB_TOKEN

    def _api_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "DevSentinels-PR-Reviewer",
        }

    async def fetch_pr_diff(self, repo_full_name: str, pr_number: int) -> str:
        """
        Fetches raw git diff for a specific Pull Request via GitHub REST API with custom Accept header.

        Args:
            repo_full_name: e.g. "octocat/Hello-World"
            pr_number: Pull request integer number

        Returns:
            Unified diff text string.
        """
        url = f"{GITHUB_API_URL}/repos/{repo_full_name}/pulls/{pr_number}"
        headers = self._api_headers()
        headers["Accept"] = "application/vnd.github.v3.diff"

        async with httpx.AsyncClient(timeout=30.0) as http_client:
            response = await http_client.get(url, headers=headers)
            if response.status_code != 200:
                logger.error(
                    f"Failed to fetch PR diff for {repo_full_name}#{pr_number}: "
                    f"Status {response.status_code} - {response.text}"
                )
                response.raise_for_status()

            return filter_review_diff(response.text)

    async def post_pr_comment(self, repo_full_name: str, pr_number: int, comment_body: str) -> bool:
        """
        Updates the existing DevSentinels PR comment or creates one if absent.

        Args:
            repo_full_name: Repository name with owner (e.g. 'owner/repo')
            pr_number: PR ID number
            comment_body: Markdown content to post

        Returns:
            True if the comment was updated or created, False otherwise.
        """
        comments_url = (
            f"{GITHUB_API_URL}/repos/{repo_full_name}/issues/{pr_number}/comments"
        )
        try:
            async with httpx.AsyncClient(timeout=30.0) as http_client:
                page = 1
                existing_comment_url = None
                while True:
                    response = await http_client.get(
                        comments_url,
                        headers=self._api_headers(),
                        params={"per_page": 100, "page": page},
                    )
                    response.raise_for_status()
                    comments = response.json()
                    if not isinstance(comments, list):
                        logger.error(
                            "Unexpected comments response for %s#%s",
                            repo_full_name,
                            pr_number,
                        )
                        return False

                    for comment in comments:
                        if (
                            isinstance(comment, dict)
                            and isinstance(comment.get("body"), str)
                            and REVIEW_MARKER in comment["body"]
                            and comment.get("id") is not None
                        ):
                            existing_comment_url = (
                                f"{GITHUB_API_URL}/repos/{repo_full_name}/"
                                f"issues/comments/{comment['id']}"
                            )
                            break

                    if existing_comment_url or len(comments) < 100:
                        break
                    page += 1

                if existing_comment_url:
                    response = await http_client.patch(
                        existing_comment_url,
                        headers=self._api_headers(),
                        json={"body": comment_body},
                    )
                    action = "updated"
                else:
                    response = await http_client.post(
                        comments_url,
                        headers=self._api_headers(),
                        json={"body": comment_body},
                    )
                    action = "created"
                response.raise_for_status()

            logger.info(
                "Successfully %s DevSentinels review on %s#%s",
                action,
                repo_full_name,
                pr_number,
            )
            return True
        except httpx.HTTPError as err:
            logger.error(
                "GitHub API error updating review comment on %s#%s: %s",
                repo_full_name,
                pr_number,
                err,
            )
            return False

    @staticmethod
    def _safe_extract_tarball(
        archive_bytes: bytes,
        target_dir: Path,
        *,
        max_files: int = 500,
        max_file_bytes: int = 200_000,
        max_total_bytes: int = 2_000_000,
    ) -> Path:
        """
        Safely extracts a GitHub repository tarball into `target_dir`,
        rejecting symlinks, hardlinks, special files, path traversal, and
        sensitive/excluded paths, while enforcing file count and size limits.
        """
        resolved_root = target_dir.resolve()
        extracted_files = 0
        extracted_bytes = 0

        with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as tf:
            for member in tf.getmembers():
                # Reject symlinks, hardlinks, FIFOs, devices
                if member.issym() or member.islnk() or not (member.isreg() or member.isdir()):
                    logger.warning("Rejected unsafe tar member type: %s", member.name)
                    continue

                raw_name = member.name.replace("\\", "/")
                if "\x00" in raw_name or raw_name.startswith("/") or ":" in raw_name:
                    raise ValueError(f"Unsafe archive member path: {member.name}")

                parts = PurePosixPath(raw_name).parts
                if ".." in parts:
                    raise ValueError(f"Archive path traversal detected: {member.name}")

                # GitHub tarballs wrap files in a single top-level directory
                if len(parts) <= 1:
                    continue
                rel_parts = parts[1:]
                rel_posix = "/".join(rel_parts)

                if member.isdir():
                    continue

                if is_sensitive_or_excluded_path(rel_posix):
                    continue

                if member.size <= 0 or member.size > max_file_bytes:
                    continue

                if extracted_files >= max_files:
                    logger.info("Reached snapshot max_files limit (%d).", max_files)
                    break
                if extracted_bytes + member.size > max_total_bytes:
                    logger.info("Reached snapshot max_total_bytes limit (%d).", max_total_bytes)
                    break

                dest_path = (resolved_root / rel_posix).resolve()
                if not dest_path.is_relative_to(resolved_root):
                    raise ValueError(f"Archive extraction escaped target directory: {member.name}")

                extracted_stream = tf.extractfile(member)
                if extracted_stream is None:
                    continue
                data = extracted_stream.read(max_file_bytes + 1)
                if len(data) > max_file_bytes:
                    continue

                dest_path.parent.mkdir(parents=True, exist_ok=True)
                dest_path.write_bytes(data)
                extracted_files += 1
                extracted_bytes += len(data)

        return resolved_root

    async def fetch_repo_snapshot(
        self,
        repo_full_name: str,
        ref_sha: str,
        target_dir: Path,
        *,
        max_files: int = 500,
        max_file_bytes: int = 200_000,
        max_total_bytes: int = 2_000_000,
        max_archive_bytes: int = 20_000_000,
    ) -> Path:
        """
        Downloads and safely extracts an authorized GitHub repository tarball
        for the exact commit SHA into `target_dir`.
        """
        if not _REPO_FULL_NAME_RE.match(repo_full_name):
            raise ValueError(f"Invalid repository identifier: {repo_full_name}")
        if not _GIT_SHA_RE.match(ref_sha):
            raise ValueError(f"Invalid commit SHA: {ref_sha}")

        url = f"{GITHUB_API_URL}/repos/{repo_full_name}/tarball/{ref_sha}"
        chunks: list[bytes] = []
        total_downloaded = 0
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as http_client:
            async with http_client.stream("GET", url, headers=self._api_headers()) as response:
                if response.status_code != 200:
                    logger.error(
                        "Failed to fetch repository snapshot for %s@%s: Status %s",
                        repo_full_name,
                        ref_sha[:12],
                        response.status_code,
                    )
                    response.raise_for_status()
                async for chunk in response.aiter_bytes(chunk_size=65536):
                    total_downloaded += len(chunk)
                    if total_downloaded > max_archive_bytes:
                        raise ValueError(
                            f"Repository archive exceeds max_archive_bytes ({total_downloaded} > {max_archive_bytes})"
                        )
                    chunks.append(chunk)
        archive_bytes = b"".join(chunks)

        return self._safe_extract_tarball(
            archive_bytes,
            target_dir,
            max_files=max_files,
            max_file_bytes=max_file_bytes,
            max_total_bytes=max_total_bytes,
        )

