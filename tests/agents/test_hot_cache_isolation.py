"""The hot cache feeds the Planner prompt, so it must never cross users:
a shared file would carry one user's RBAC-scoped answer into another
user's pipeline."""
import os

import pytest

import app.agents.hot_cache as hc
from app.agents.hot_cache import read_hot_cache, write_hot_cache


@pytest.fixture(autouse=True)
def use_tmp_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(hc.settings, "indices_dir", str(tmp_path))


def _result(answer: str) -> dict:
    return {
        "answer": answer,
        "source_provenance": ["private-channel"],
        "passed": True,
        "confidence": 0.9,
    }


def test_other_user_does_not_see_hot_cache():
    write_hot_cache("Q", _result("Alice-only secret."), user_id="alice")
    assert read_hot_cache("bob") is None


def test_user_reads_own_hot_cache():
    write_hot_cache("Q", _result("Alice-only secret."), user_id="alice")
    assert "Alice-only secret." in read_hot_cache("alice")


def test_anonymous_cache_is_separate_from_users():
    write_hot_cache("Q", _result("Alice-only secret."), user_id="alice")
    assert read_hot_cache() is None
    write_hot_cache("Q", _result("Anonymous answer."))
    assert "Alice-only secret." in read_hot_cache("alice")


def test_user_id_is_not_used_raw_in_path():
    path = hc._hot_cache_path("../../etc/passwd")
    assert os.path.dirname(path) == os.path.join(hc.settings.indices_dir, "hot")
    assert ".." not in os.path.basename(path)
