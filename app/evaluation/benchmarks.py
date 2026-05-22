"""
Offline evaluation metrics — no LLM calls, pure token/set arithmetic.

All scorers return float in [0.0, 1.0] unless noted.
"""
from __future__ import annotations

import re
from typing import Sequence

# ── Token helpers ─────────────────────────────────────────────────────────────

_STOP = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to",
    "for", "of", "and", "or", "but", "it", "its", "this", "that", "with",
    "from", "by", "be", "been", "has", "have", "had", "do", "did", "not",
    "no", "so", "as", "if", "we", "our", "you", "your", "all", "can",
    "will", "would", "should", "may", "might", "also", "just", "been",
    "they", "them", "their", "which", "who", "when", "how", "than",
})


def _content_tokens(text: str) -> list[str]:
    """Lowercase alphabetic tokens, stop-words removed, minimum length 3."""
    return [
        t for t in re.findall(r"\b[a-z]+\b", text.lower())
        if t not in _STOP and len(t) >= 3
    ]


# ── Metric classes ────────────────────────────────────────────────────────────

class RetrievalRecall:
    @staticmethod
    def at_k(
        retrieved_ids: Sequence,
        relevant_ids: Sequence,
        k: int,
        answer: str = "",
    ) -> float | None:
        """Recall@K — fraction of relevant items found in the top-K retrieved.

        Returns None when relevant_ids is empty and the answer signals
        INSUFFICIENT_CONTEXT (recall is undefined/unanswerable in that case).
        Returns 0.0 when relevant_ids is empty for any other reason.
        """
        relevant_set = set(relevant_ids)
        if not relevant_set:
            if answer.startswith("INSUFFICIENT_CONTEXT"):
                return None
            return 0.0
        top_k_set = set(list(retrieved_ids)[:k])
        hits = top_k_set & relevant_set
        return round(len(hits) / len(relevant_set), 4)


class CitationCorrectness:
    @staticmethod
    def score(citations: list[str], source_chunks: list[dict]) -> float:
        """Fraction of citations that reference a valid 1-based chunk index.

        Empty citation list is vacuously correct (1.0).
        """
        if not citations:
            return 1.0
        valid = 0
        for c in citations:
            if c.startswith("chunk_") and c[6:].isdigit():
                idx = int(c[6:]) - 1  # convert "chunk_1" → index 0
                if 0 <= idx < len(source_chunks):
                    valid += 1
        return round(valid / len(citations), 4)


class FaithfulnessScore:
    @staticmethod
    def score(answer: str, source_chunks: list[dict]) -> float:
        """Token-overlap faithfulness: fraction of answer content tokens found in sources.

        Returns 0.0 when source_chunks is empty (nothing to ground against).
        Returns 1.0 when answer yields no content tokens (vacuously faithful).
        """
        if not source_chunks:
            return 0.0
        source_text = " ".join(c.get("text", "") for c in source_chunks)
        source_token_set = set(_content_tokens(source_text))
        answer_tokens = _content_tokens(answer)
        if not answer_tokens:
            return 1.0
        hits = sum(1 for t in answer_tokens if t in source_token_set)
        return round(hits / len(answer_tokens), 4)


# Source-type risk multipliers for hallucination scoring.
# Generated outputs carry inherently higher unverified-claim risk.
_HALLUCINATION_MULTIPLIER: dict[str, float] = {
    "authoritative": 1.0,
    "generated": 1.3,
    "distilled": 1.1,
    "inferred": 1.2,
    "external": 1.1,
    "user_authored": 1.0,
}


class HallucinationRate:
    @staticmethod
    def score(
        answer: str,
        source_chunks: list[dict],
        source_type: str = "authoritative",
    ) -> float:
        """Unsupported-token rate, weighted by source_type risk multiplier.

        Score = (1 - faithfulness) * multiplier, clamped to [0.0, 1.0].
        A higher score means more potential hallucination.
        """
        faithfulness = FaithfulnessScore.score(answer, source_chunks)
        unsupported = 1.0 - faithfulness
        multiplier = _HALLUCINATION_MULTIPLIER.get(source_type, 1.0)
        return round(min(unsupported * multiplier, 1.0), 4)


class LatencyTracker:
    """Accumulates latency records and produces per-complexity-tier summaries."""

    def __init__(self) -> None:
        self._records: list[dict] = []

    def record(self, complexity: str, duration_ms: float) -> None:
        self._records.append({"complexity": complexity, "duration_ms": duration_ms})

    def summary(self) -> dict:
        if not self._records:
            return {"total_queries": 0, "avg_latency_ms": 0.0, "by_complexity": {}}

        total = len(self._records)
        overall_avg = sum(r["duration_ms"] for r in self._records) / total

        grouped: dict[str, list[float]] = {}
        for r in self._records:
            grouped.setdefault(r["complexity"], []).append(r["duration_ms"])

        by_complexity = {
            c: {
                "count": len(vals),
                "avg_latency_ms": round(sum(vals) / len(vals), 2),
                "min_latency_ms": round(min(vals), 2),
                "max_latency_ms": round(max(vals), 2),
            }
            for c, vals in grouped.items()
        }

        return {
            "total_queries": total,
            "avg_latency_ms": round(overall_avg, 2),
            "by_complexity": by_complexity,
        }

    def reset(self) -> None:
        self._records.clear()
