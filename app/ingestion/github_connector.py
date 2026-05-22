"""GitHub connector — READMEs, merged PRs, and recent commit messages.

Ingests three artifact types from one or more repositories:

- README: the repository README decoded to UTF-8
- PR: merged pull request title + description + metadata
- Commit: non-merge commit messages from the last N days

Interface
---------
ingest(config: dict) -> list[Chunk]

config keys:
    github_token : str          Personal Access Token
    repos        : list[str]    e.g. ["owner/repo-name"]
    days_back    : int = 90     commit history window
    max_prs      : int = 100    max merged PRs per repo

Permission model
----------------
Public repos  → members = ["public"]
Private repos → members = ["github:{owner}/{repo}"]
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import TypedDict

from loguru import logger

# Guarded import — connector is optional; the rest of the app must import
# this module without PyGithub installed (e.g. CI that skips connector tests).
try:
    from github import Github
    from github.GithubException import UnknownObjectException
except ImportError:  # pragma: no cover
    Github = None  # type: ignore[assignment]
    UnknownObjectException = Exception  # type: ignore[assignment,misc]


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------

class ChunkMetadata(TypedDict):
    repo: str
    type: str  # "readme" | "pr" | "commit"
    author: str
    date: str


class Chunk(TypedDict):
    source: str
    content: str
    source_type: str
    metadata: ChunkMetadata
    members: list[str]


# ---------------------------------------------------------------------------
# Connector
# ---------------------------------------------------------------------------

class GitHubConnector:
    """Ingest README, merged PRs, and recent commits from GitHub repos."""

    def __init__(self, token: str = "") -> None:
        if Github is None:  # pragma: no cover
            raise RuntimeError(
                "PyGithub is not installed.  Run: pip install PyGithub"
            )
        self._token = token
        self._client: Github | None = None

    # Lazy client so tests can inject a mock before the first call
    @property
    def client(self) -> Github:
        if self._client is None:
            self._client = Github(self._token)
        return self._client

    @client.setter
    def client(self, value: Github) -> None:
        self._client = value

    # ------------------------------------------------------------------

    def _members(self, repo) -> list[str]:
        if repo.private:
            return [f"github:{repo.full_name}"]
        return ["public"]

    def ingest_readme(self, repo) -> list[Chunk]:
        """Return one Chunk for the repo README, or [] if none exists."""
        try:
            readme = repo.get_readme()
        except UnknownObjectException:
            logger.warning(f"GitHub: no README found for {repo.full_name}")
            return []

        content = readme.decoded_content.decode("utf-8", errors="replace")
        pushed = repo.pushed_at
        return [Chunk(
            source=f"github/{repo.full_name}/README",
            content=content,
            source_type="authoritative",
            metadata=ChunkMetadata(
                repo=repo.full_name,
                type="readme",
                author=repo.owner.login,
                date=pushed.isoformat() if pushed else "",
            ),
            members=self._members(repo),
        )]

    def ingest_prs(self, repo, max_prs: int = 100) -> list[Chunk]:
        """Return one Chunk per merged PR (newest first, up to max_prs)."""
        chunks: list[Chunk] = []
        for pr in repo.get_pulls(state="closed", sort="updated", direction="desc"):
            if not pr.merged:
                continue
            body = (pr.body or "").strip()
            merged_iso = pr.merged_at.isoformat() if pr.merged_at else "unknown"
            content = (
                f"PR #{pr.number}: {pr.title}\n\n"
                f"Author: {pr.user.login}\n"
                f"Merged: {merged_iso}\n\n"
                f"{body}"
            ).strip()
            chunks.append(Chunk(
                source=f"github/{repo.full_name}/pr/{pr.number}",
                content=content,
                source_type="authoritative",
                metadata=ChunkMetadata(
                    repo=repo.full_name,
                    type="pr",
                    author=pr.user.login,
                    date=merged_iso,
                ),
                members=self._members(repo),
            ))
            if len(chunks) >= max_prs:
                break
        return chunks

    def ingest_commits(self, repo, days_back: int = 90) -> list[Chunk]:
        """Return one Chunk per non-merge commit in the last days_back days."""
        since = datetime.now(timezone.utc) - timedelta(days=days_back)
        chunks: list[Chunk] = []
        for commit in repo.get_commits(since=since):
            msg = commit.commit.message
            if msg.startswith("Merge"):
                continue
            commit_author = commit.commit.author
            author_name = commit_author.name if commit_author else "unknown"
            commit_date = commit_author.date if commit_author else None
            date_str = commit_date.isoformat() if commit_date else ""
            content = (
                f"Commit {commit.sha[:7]}: {msg}\n"
                f"Author: {author_name}\n"
                f"Date: {date_str}"
            ).strip()
            chunks.append(Chunk(
                source=f"github/{repo.full_name}/commit/{commit.sha[:7]}",
                content=content,
                source_type="authoritative",
                metadata=ChunkMetadata(
                    repo=repo.full_name,
                    type="commit",
                    author=author_name,
                    date=date_str,
                ),
                members=self._members(repo),
            ))
        return chunks

    def ingest_repo(
        self,
        repo_name: str,
        days_back: int = 90,
        max_prs: int = 100,
    ) -> list[Chunk]:
        repo = self.client.get_repo(repo_name)
        chunks: list[Chunk] = []
        chunks.extend(self.ingest_readme(repo))
        chunks.extend(self.ingest_prs(repo, max_prs=max_prs))
        chunks.extend(self.ingest_commits(repo, days_back=days_back))
        logger.info(f"GitHub: ingested {len(chunks)} chunks from {repo_name}")
        return chunks


# ---------------------------------------------------------------------------
# Module-level entry point
# ---------------------------------------------------------------------------

def ingest(config: dict) -> list[Chunk]:
    """Ingest GitHub content for one or more repos.

    Errors for individual repos are logged and skipped so a single bad
    repo name does not abort the whole batch.
    """
    token = config.get("github_token", "")
    repos: list[str] = config.get("repos", [])
    days_back: int = int(config.get("days_back", 90))
    max_prs: int = int(config.get("max_prs", 100))

    connector = GitHubConnector(token=token)
    all_chunks: list[Chunk] = []
    for repo_name in repos:
        try:
            chunks = connector.ingest_repo(repo_name, days_back=days_back, max_prs=max_prs)
            all_chunks.extend(chunks)
        except Exception as exc:
            logger.error(f"GitHub ingest failed for {repo_name!r}: {exc}")
    return all_chunks
