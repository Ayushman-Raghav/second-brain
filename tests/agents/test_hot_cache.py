import os
import pytest
import app.agents.hot_cache as hc
from app.agents.hot_cache import write_hot_cache, read_hot_cache


@pytest.fixture(autouse=True)
def use_tmp_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(hc.settings, "indices_dir", str(tmp_path))


def _result(**kwargs) -> dict:
    base = {
        "answer": "Chunks are stored in turbovec as float32 vectors.",
        "source_provenance": ["data-model.md"],
        "passed": True,
        "confidence": 0.9,
        "needs_retrieval": False,
        "retrieval_hint": "",
    }
    base.update(kwargs)
    return base


def test_hot_md_exists_after_write():
    write_hot_cache("What is the data model?", _result())
    assert os.path.exists(hc._hot_cache_path())


def test_hot_md_is_non_empty():
    write_hot_cache("How are chunks stored?", _result())
    content = read_hot_cache()
    assert content is not None
    assert len(content) > 50


def test_hot_md_parses_expected_sections():
    write_hot_cache("Test query", _result())
    content = read_hot_cache()
    assert "# Hot Cache" in content
    assert "## Last Query" in content
    assert "## Key Findings" in content
    assert "## Sources Cited" in content
    assert "## Open Threads" in content


def test_hot_md_contains_query_text():
    write_hot_cache("What is the data model?", _result())
    content = read_hot_cache()
    assert "What is the data model?" in content


def test_hot_md_overwrites_on_second_write():
    write_hot_cache("First query", _result(answer="First answer."))
    write_hot_cache("Second query", _result(answer="Second answer."))
    content = read_hot_cache()
    assert "Second query" in content
    assert "First query" not in content


def test_read_returns_none_when_absent():
    assert read_hot_cache() is None


def test_long_answer_truncated_to_500_words():
    long_answer = " ".join([f"word{i}" for i in range(600)])
    write_hot_cache("Query", _result(answer=long_answer))
    content = read_hot_cache()
    # Ellipsis marker present because answer was over 500 words
    assert "…" in content


def test_open_threads_populated_when_retrieval_needed():
    result = _result(needs_retrieval=True, retrieval_hint="search for chunk schema details")
    write_hot_cache("Query", result)
    content = read_hot_cache()
    assert "chunk schema details" in content
