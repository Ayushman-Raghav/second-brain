"""Tests for GraphContext — graphify integration into Planner."""
import json
import pytest
from pathlib import Path
from unittest.mock import patch, AsyncMock, MagicMock

from app.agents.graph_context import GraphContext


# ── Fixtures ──────────────────────────────────────────────────────────────────

SAMPLE_GRAPH = {
    "directed": False,
    "multigraph": False,
    "graph": {},
    "nodes": [
        {"id": "node_a", "label": "hybrid_search()", "norm_label": "hybrid_search()", "community": 0, "source_file": "app/retrieval/searcher.py", "file_type": "code"},
        {"id": "node_b", "label": "upsert_chunks()", "norm_label": "upsert_chunks()", "community": 0, "source_file": "app/db/turbovec_store.py", "file_type": "code"},
        {"id": "node_c", "label": "run_pipeline()", "norm_label": "run_pipeline()", "community": 1, "source_file": "app/agents/orchestrator.py", "file_type": "code"},
    ],
    "links": [
        {"source": "node_a", "target": "node_b", "relation": "calls", "weight": 1.0, "confidence_score": 1.0},
        {"source": "node_b", "target": "node_c", "relation": "calls", "weight": 1.0, "confidence_score": 1.0},
    ],
    "hyperedges": [],
}

SAMPLE_REPORT = "# Graph Report\n\nTop nodes by edge count:\n- hybrid_search() (19 edges)\n"


@pytest.fixture()
def graph_files(tmp_path: Path):
    graph_path = tmp_path / "graph.json"
    report_path = tmp_path / "GRAPH_REPORT.md"
    graph_path.write_text(json.dumps(SAMPLE_GRAPH), encoding="utf-8")
    report_path.write_text(SAMPLE_REPORT, encoding="utf-8")
    return str(graph_path), str(report_path)


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_loads_successfully(graph_files):
    gp, rp = graph_files
    gc = GraphContext(gp, rp)
    assert gc.available is True
    assert len(gc._nodes) == 3


def test_unavailable_when_graph_missing(tmp_path):
    gc = GraphContext(str(tmp_path / "nonexistent.json"), str(tmp_path / "report.md"))
    assert gc.available is False


def test_get_context_returns_empty_when_unavailable(tmp_path):
    gc = GraphContext(str(tmp_path / "nonexistent.json"), str(tmp_path / "report.md"))
    result = gc.get_context(["hybrid_search"])
    assert result == ""


def test_get_context_matches_term(graph_files):
    gp, rp = graph_files
    gc = GraphContext(gp, rp)
    result = gc.get_context(["hybrid_search"])
    assert "hybrid_search()" in result
    assert "Knowledge graph context:" in result


def test_get_context_includes_neighbors(graph_files):
    gp, rp = graph_files
    gc = GraphContext(gp, rp)
    result = gc.get_context(["hybrid_search"])
    # node_a connects to node_b; context should list upsert_chunks() as neighbor
    assert "upsert_chunks()" in result


def test_get_context_empty_terms_returns_empty(graph_files):
    gp, rp = graph_files
    gc = GraphContext(gp, rp)
    result = gc.get_context([])
    assert result == ""


def test_planner_injects_graph_context():
    """Planner passes graph context to the LLM when graphify_enabled=True."""
    captured_messages = []

    async def fake_create(**kwargs):
        captured_messages.extend(kwargs.get("messages", []))
        mock_resp = MagicMock()
        mock_resp.choices = [MagicMock()]
        mock_resp.choices[0].message.content = json.dumps({
            "expanded_query": "test query",
            "search_terms": ["hybrid_search"],
            "success_criteria": "answer found",
            "token_budget": 400,
            "complexity": "simple",
        })
        return mock_resp

    fake_client = MagicMock()
    fake_client.chat.completions.create = fake_create

    # Patch GraphContext to return known context
    fake_gc = MagicMock()
    fake_gc.get_context.return_value = "Knowledge graph context:\n- hybrid_search() (19 edges): connected to upsert_chunks()"

    import asyncio
    from app.agents import planner as planner_mod

    with patch("app.agents.planner.AsyncOpenAI", return_value=fake_client), \
         patch("app.agents.planner._graph_context", return_value=fake_gc), \
         patch("app.agents.planner.settings") as mock_settings, \
         patch("app.agents.planner.read_hot_cache", return_value=""):
        mock_settings.graphify_enabled = True
        mock_settings.get_evaluator_api_key = "test-key"
        mock_settings.get_evaluator_base_url = "https://api.groq.com/openai/v1"
        mock_settings.planner_model = "llama-3.1-8b-instant"

        asyncio.run(planner_mod.run_planner("How does RBAC work?"))

    user_msg = next(m for m in captured_messages if m["role"] == "user")
    assert "Knowledge graph context" in user_msg["content"]
