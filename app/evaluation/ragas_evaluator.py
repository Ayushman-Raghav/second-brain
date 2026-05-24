"""RAGAS-based evaluation for the retrieval pipeline.

Uses faithfulness, answer_relevancy, context_recall, and context_precision.
Judge LLM defaults to Anthropic claude-haiku (ragas_judge_provider=anthropic)
because Groq/Llama returns malformed claim decomposition in RAGAS 0.2.x,
producing faithfulness=0.0 and context_precision=0.0. Set ragas_judge_provider
to "groq" in .env to fall back to Groq.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from loguru import logger
from ragas import evaluate

from app.config import settings


@dataclass
class RagasSample:
    question: str
    answer: str
    contexts: list[str]
    ground_truth: str = ""


@dataclass
class RagasResult:
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    context_recall: float | None = None
    context_precision: float | None = None
    samples_evaluated: int = 0
    error: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


class RagasEvaluator:
    """Thin wrapper around ragas.evaluate() using a judge LLM + local embeddings."""

    def __init__(self) -> None:
        self._llm = None
        self._embeddings = None

    def _build_llm(self):
        if self._llm is not None:
            return self._llm
        from ragas.llms import LangchainLLMWrapper

        if settings.ragas_judge_provider == "anthropic":
            from langchain_anthropic import ChatAnthropic
            lc_llm = ChatAnthropic(
                model=settings.ragas_judge_model,
                api_key=settings.anthropic_api_key,
            )
        else:
            from langchain_groq import ChatGroq
            model_name = settings.ragas_llm_model
            if model_name.startswith("groq/"):
                model_name = model_name[len("groq/"):]
            api_key = settings.evaluator_api_key or settings.groq_api_key
            lc_llm = ChatGroq(model=model_name, api_key=api_key)

        self._llm = LangchainLLMWrapper(lc_llm)
        return self._llm

    def _build_embeddings(self):
        if self._embeddings is not None:
            return self._embeddings
        from langchain_huggingface import HuggingFaceEmbeddings
        from ragas.embeddings import LangchainEmbeddingsWrapper

        lc_emb = HuggingFaceEmbeddings(model_name=settings.ragas_embedding_model)
        self._embeddings = LangchainEmbeddingsWrapper(lc_emb)
        return self._embeddings

    def _build_dataset(self, samples: list[RagasSample]):
        from datasets import Dataset

        # RAGAS 0.2.x renamed columns from 0.1.x:
        #   question → user_input, answer → response,
        #   contexts → retrieved_contexts, ground_truth → reference
        return Dataset.from_list(
            [
                {
                    "user_input": s.question,
                    "response": s.answer,
                    "retrieved_contexts": s.contexts,
                    "reference": s.ground_truth if s.ground_truth else s.answer,
                }
                for s in samples
            ]
        )

    def _available_metrics(self, samples: list[RagasSample]) -> list:
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
            context_recall,
            context_precision,
        )

        has_ground_truth = any(s.ground_truth for s in samples)
        metrics = [faithfulness, answer_relevancy, context_precision]
        if has_ground_truth:
            metrics.append(context_recall)
        return metrics

    def evaluate_batch(self, samples: list[RagasSample]) -> RagasResult:
        """Run RAGAS on a list of samples. Returns aggregated mean scores."""
        if not samples:
            return RagasResult(error="No samples provided", samples_evaluated=0)

        try:
            dataset = self._build_dataset(samples)
            metrics = self._available_metrics(samples)

            result = evaluate(
                dataset=dataset,
                metrics=metrics,
                llm=self._build_llm(),
                embeddings=self._build_embeddings(),
                raise_exceptions=False,
                show_progress=False,
            )

            scores = result.to_pandas().mean(numeric_only=True).to_dict()
            return RagasResult(
                faithfulness=scores.get("faithfulness"),
                answer_relevancy=scores.get("answer_relevancy"),
                context_recall=scores.get("context_recall"),
                context_precision=scores.get("context_precision"),
                samples_evaluated=len(samples),
                raw=scores,
            )
        except Exception as exc:
            logger.error(f"RAGAS evaluation failed: {exc}")
            return RagasResult(error=str(exc), samples_evaluated=0)

    def evaluate_single(self, sample: RagasSample) -> RagasResult:
        return self.evaluate_batch([sample])

    async def evaluate_batch_async(self, samples: list[RagasSample]) -> RagasResult:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.evaluate_batch, samples)
