"""Tests for the RAGAS evaluator — all LLM/embedding calls are mocked."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_result_df(scores: dict):
    """Return a minimal pandas DataFrame stub for ragas EvaluationResult."""
    import pandas as pd
    return pd.DataFrame([scores])


def _mock_evaluate(scores: dict):
    """Patch ragas.evaluate() to return a fake EvaluationResult."""
    mock_result = MagicMock()
    mock_result.to_pandas.return_value = _make_result_df(scores)
    return mock_result


# ---------------------------------------------------------------------------
# Unit tests — RagasEvaluator
# ---------------------------------------------------------------------------

class TestRagasEvaluatorUnit:

    def test_evaluate_batch_returns_scores(self):
        """evaluate_batch() maps ragas output to RagasResult fields correctly."""
        from app.evaluation.ragas_evaluator import RagasEvaluator, RagasSample

        scores = {
            "faithfulness": 0.9,
            "answer_relevancy": 0.85,
            "context_precision": 0.8,
            "context_recall": 0.75,
        }
        sample = RagasSample(
            question="What is RBAC?",
            answer="RBAC stands for Role-Based Access Control.",
            contexts=["RBAC is a method of restricting system access."],
            ground_truth="Role-Based Access Control limits access by user role.",
        )

        evaluator = RagasEvaluator()
        with patch.object(evaluator, "_build_llm", return_value=MagicMock()), \
             patch.object(evaluator, "_build_embeddings", return_value=MagicMock()), \
             patch("app.evaluation.ragas_evaluator.evaluate", return_value=_mock_evaluate(scores)):
            result = evaluator.evaluate_batch([sample])

        assert result.faithfulness == pytest.approx(0.9)
        assert result.answer_relevancy == pytest.approx(0.85)
        assert result.context_precision == pytest.approx(0.8)
        assert result.context_recall == pytest.approx(0.75)
        assert result.samples_evaluated == 1
        assert result.error is None

    def test_evaluate_batch_empty_returns_error(self):
        """evaluate_batch([]) must not call ragas — returns error result."""
        from app.evaluation.ragas_evaluator import RagasEvaluator

        evaluator = RagasEvaluator()
        result = evaluator.evaluate_batch([])

        assert result.error is not None
        assert result.samples_evaluated == 0

    def test_evaluate_batch_exception_sets_error(self):
        """If ragas.evaluate raises, result.error is set and no exception propagates."""
        from app.evaluation.ragas_evaluator import RagasEvaluator, RagasSample

        sample = RagasSample(
            question="q", answer="a", contexts=["c"]
        )
        evaluator = RagasEvaluator()
        with patch.object(evaluator, "_build_llm", return_value=MagicMock()), \
             patch.object(evaluator, "_build_embeddings", return_value=MagicMock()), \
             patch("app.evaluation.ragas_evaluator.evaluate", side_effect=RuntimeError("quota exceeded")):
            result = evaluator.evaluate_batch([sample])

        assert result.error is not None
        assert "quota exceeded" in result.error
        assert result.samples_evaluated == 0


# ---------------------------------------------------------------------------
# API tests — /api/v1/ragas/evaluate
# ---------------------------------------------------------------------------

@pytest.fixture()
def client():
    return TestClient(app)


class TestRagasRoutes:

    def test_evaluate_endpoint_returns_scores(self, client):
        """POST /api/v1/ragas/evaluate returns all metric fields on success."""
        scores = {
            "faithfulness": 0.88,
            "answer_relevancy": 0.82,
            "context_precision": 0.79,
            "context_recall": 0.71,
        }

        mock_result = MagicMock()
        mock_result.error = None
        mock_result.faithfulness = 0.88
        mock_result.answer_relevancy = 0.82
        mock_result.context_recall = 0.71
        mock_result.context_precision = 0.79
        mock_result.samples_evaluated = 1

        with patch(
            "app.evaluation.ragas_evaluator.RagasEvaluator.evaluate_batch_async",
            new_callable=AsyncMock,
            return_value=mock_result,
        ):
            response = client.post(
                "/api/v1/ragas/evaluate",
                json={
                    "samples": [
                        {
                            "question": "What is RBAC?",
                            "answer": "Role-based access control.",
                            "contexts": ["RBAC restricts system access."],
                            "ground_truth": "RBAC limits access by role.",
                        }
                    ]
                },
            )

        assert response.status_code == 200
        body = response.json()
        for key in ("faithfulness", "answer_relevancy", "context_precision", "samples_evaluated"):
            assert key in body, f"Missing key: {key}"
        assert body["samples_evaluated"] == 1

    def test_evaluate_endpoint_rejects_empty_samples(self, client):
        """POST with empty samples list → 400."""
        response = client.post(
            "/api/v1/ragas/evaluate",
            json={"samples": []},
        )
        assert response.status_code == 400
