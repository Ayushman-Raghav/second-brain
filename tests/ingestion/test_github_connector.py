"""GitHub connector tests — no live GitHub API calls anywhere in this file.

All PyGithub objects are replaced with MagicMock, so tests run offline and
without a valid token.
"""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from app.ingestion.github_connector import GitHubConnector, ingest


# ---------------------------------------------------------------------------
# Mock helpers
# ---------------------------------------------------------------------------

def _make_repo(full_name: str = "owner/my-repo", private: bool = False) -> MagicMock:
    repo = MagicMock()
    repo.full_name = full_name
    repo.private = private
    repo.owner.login = full_name.split("/")[0]
    repo.pushed_at = datetime(2026, 1, 15, 12, 0, 0, tzinfo=timezone.utc)
    return repo


def _make_readme(text: str = "# Hello\n\nThis is the README.") -> MagicMock:
    readme = MagicMock()
    readme.decoded_content = text.encode()
    return readme


def _make_pr(
    number: int = 42,
    title: str = "Fix the bug",
    body: str = "This PR fixes things.",
    login: str = "alice",
    merged: bool = True,
) -> MagicMock:
    pr = MagicMock()
    pr.number = number
    pr.title = title
    pr.body = body
    pr.merged = merged
    pr.user.login = login
    pr.merged_at = datetime(2026, 3, 1, 10, 0, tzinfo=timezone.utc)
    return pr


def _make_commit(
    sha: str = "abc1234567890",
    message: str = "Add feature X",
    author_name: str = "bob",
) -> MagicMock:
    commit = MagicMock()
    commit.sha = sha
    commit.commit.message = message
    commit.commit.author.name = author_name
    commit.commit.author.date = datetime(2026, 4, 10, 8, 0, tzinfo=timezone.utc)
    return commit


def _connector(repo: MagicMock | None = None) -> GitHubConnector:
    c = GitHubConnector(token="fake-token")
    if repo is not None:
        gh = MagicMock()
        gh.get_repo.return_value = repo
        c.client = gh
    return c


# ---------------------------------------------------------------------------
# README tests
# ---------------------------------------------------------------------------

def test_readme_source_string():
    repo = _make_repo("owner/my-repo")
    repo.get_readme.return_value = _make_readme()
    chunks = _connector().ingest_readme(repo)
    assert len(chunks) == 1
    assert chunks[0]["source"] == "github/owner/my-repo/README"


def test_readme_content_decoded():
    repo = _make_repo()
    repo.get_readme.return_value = _make_readme("# Title\n\nBody text here.")
    chunks = _connector().ingest_readme(repo)
    assert "Title" in chunks[0]["content"]
    assert "Body text here." in chunks[0]["content"]


def test_readme_missing_returns_empty():
    from github.GithubException import UnknownObjectException as GHExc
    repo = _make_repo()
    repo.get_readme.side_effect = GHExc(404, "Not Found")
    chunks = _connector().ingest_readme(repo)
    assert chunks == []


def test_readme_source_type_authoritative():
    repo = _make_repo()
    repo.get_readme.return_value = _make_readme()
    chunks = _connector().ingest_readme(repo)
    assert chunks[0]["source_type"] == "authoritative"


# ---------------------------------------------------------------------------
# PR tests
# ---------------------------------------------------------------------------

def test_pr_source_string():
    repo = _make_repo("owner/repo")
    repo.get_pulls.return_value = [_make_pr(number=7)]
    chunks = _connector().ingest_prs(repo)
    assert len(chunks) == 1
    assert chunks[0]["source"] == "github/owner/repo/pr/7"


def test_pr_content_includes_title_author_date():
    repo = _make_repo()
    pr = _make_pr(number=1, title="Refactor auth", login="carol")
    repo.get_pulls.return_value = [pr]
    chunks = _connector().ingest_prs(repo)
    assert "Refactor auth" in chunks[0]["content"]
    assert "carol" in chunks[0]["content"]
    assert "2026-03-01" in chunks[0]["content"]


def test_pr_unmerged_skipped():
    repo = _make_repo()
    merged = _make_pr(number=1, merged=True)
    unmerged = _make_pr(number=2, merged=False)
    repo.get_pulls.return_value = [merged, unmerged]
    chunks = _connector().ingest_prs(repo)
    assert len(chunks) == 1
    assert chunks[0]["source"].endswith("/pr/1")


def test_pr_max_prs_respected():
    repo = _make_repo()
    repo.get_pulls.return_value = [_make_pr(number=i) for i in range(1, 11)]
    chunks = _connector().ingest_prs(repo, max_prs=3)
    assert len(chunks) == 3


# ---------------------------------------------------------------------------
# Commit tests
# ---------------------------------------------------------------------------

def test_merge_commits_skipped():
    repo = _make_repo()
    merge = _make_commit(sha="aaa111", message="Merge pull request #5 from branch")
    regular = _make_commit(sha="bbb222", message="Fix login redirect bug")
    repo.get_commits.return_value = [merge, regular]
    chunks = _connector().ingest_commits(repo, days_back=90)
    assert len(chunks) == 1
    assert "Fix login redirect bug" in chunks[0]["content"]


def test_merge_commits_various_prefixes_skipped():
    repo = _make_repo()
    merge1 = _make_commit(message="Merge branch 'main' into feature/x")
    merge2 = _make_commit(message="Merge remote-tracking branch 'origin/main'")
    repo.get_commits.return_value = [merge1, merge2]
    chunks = _connector().ingest_commits(repo, days_back=90)
    assert chunks == []


def test_commit_source_string():
    sha = "deadbeef1234"
    repo = _make_repo("owner/proj")
    repo.get_commits.return_value = [_make_commit(sha=sha, message="Add tests")]
    chunks = _connector().ingest_commits(repo, days_back=90)
    assert chunks[0]["source"] == f"github/owner/proj/commit/{sha[:7]}"


def test_commit_content_includes_message_author_date():
    repo = _make_repo()
    repo.get_commits.return_value = [
        _make_commit(message="Improve performance", author_name="dave")
    ]
    chunks = _connector().ingest_commits(repo, days_back=90)
    assert "Improve performance" in chunks[0]["content"]
    assert "dave" in chunks[0]["content"]
    assert "2026-04-10" in chunks[0]["content"]


# ---------------------------------------------------------------------------
# Permission / membership tests
# ---------------------------------------------------------------------------

def test_public_repo_gets_public_member():
    connector = _connector()
    repo = _make_repo("owner/public-repo", private=False)
    assert connector._members(repo) == ["public"]


def test_private_repo_gets_github_prefixed_member():
    connector = _connector()
    repo = _make_repo("owner/secret-repo", private=True)
    assert connector._members(repo) == ["github:owner/secret-repo"]


def test_public_readme_chunk_members():
    repo = _make_repo("owner/oss", private=False)
    repo.get_readme.return_value = _make_readme()
    chunks = _connector().ingest_readme(repo)
    assert chunks[0]["members"] == ["public"]


def test_private_pr_chunk_members():
    repo = _make_repo("corp/secret", private=True)
    repo.get_pulls.return_value = [_make_pr()]
    chunks = _connector().ingest_prs(repo)
    assert chunks[0]["members"] == ["github:corp/secret"]


# ---------------------------------------------------------------------------
# Metadata field tests
# ---------------------------------------------------------------------------

def test_readme_chunk_metadata_fields():
    repo = _make_repo("owner/test-repo")
    repo.get_readme.return_value = _make_readme()
    chunks = _connector().ingest_readme(repo)
    meta = chunks[0]["metadata"]
    assert meta["repo"] == "owner/test-repo"
    assert meta["type"] == "readme"
    assert meta["author"] == "owner"
    assert "date" in meta


def test_pr_chunk_metadata_fields():
    repo = _make_repo("owner/test-repo")
    repo.get_pulls.return_value = [_make_pr()]
    chunks = _connector().ingest_prs(repo)
    meta = chunks[0]["metadata"]
    assert meta["repo"] == "owner/test-repo"
    assert meta["type"] == "pr"
    assert "author" in meta
    assert "date" in meta


def test_commit_chunk_metadata_fields():
    repo = _make_repo("owner/test-repo")
    repo.get_commits.return_value = [_make_commit()]
    chunks = _connector().ingest_commits(repo, days_back=90)
    meta = chunks[0]["metadata"]
    assert meta["repo"] == "owner/test-repo"
    assert meta["type"] == "commit"
    assert "author" in meta
    assert "date" in meta


# ---------------------------------------------------------------------------
# Module-level ingest() function
# ---------------------------------------------------------------------------

def test_ingest_skips_bad_repo_returns_empty():
    from unittest.mock import patch

    with patch("app.ingestion.github_connector.GitHubConnector") as MockConnector:
        MockConnector.return_value.ingest_repo.side_effect = Exception("repo not found")
        result = ingest({
            "github_token": "fake",
            "repos": ["nonexistent/repo"],
        })

    # Error is logged and skipped; overall result is empty, not a raised exception
    assert result == []


def test_ingest_aggregates_chunks_across_repos():
    connector = GitHubConnector(token="fake")

    repo_a = _make_repo("org/repo-a", private=False)
    repo_a.get_readme.return_value = _make_readme("Repo A README")
    repo_a.get_pulls.return_value = []
    repo_a.get_commits.return_value = []

    repo_b = _make_repo("org/repo-b", private=False)
    repo_b.get_readme.return_value = _make_readme("Repo B README")
    repo_b.get_pulls.return_value = []
    repo_b.get_commits.return_value = []

    gh = MagicMock()
    gh.get_repo.side_effect = lambda name: repo_a if "repo-a" in name else repo_b
    connector.client = gh

    result = connector.ingest_repo("org/repo-a") + connector.ingest_repo("org/repo-b")
    sources = [c["source"] for c in result]
    assert "github/org/repo-a/README" in sources
    assert "github/org/repo-b/README" in sources
