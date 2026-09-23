from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CompositeConfidence:
    """Weighted composite of five independent confidence signals (each 0.0–1.0)."""

    retrieval_score: float    # vector/BM25 match quality
    citation_density: float   # citations-per-chunk ratio
    evaluator_score: float    # evaluator grounding score
    freshness_score: float    # 1.0 for freshly generated answers (no decay model)
    source_agreement: float   # cross-source corroboration

    def composite(self) -> float:
        score = (
            self.retrieval_score * 0.25
            + self.citation_density * 0.20
            + self.evaluator_score * 0.30
            + self.freshness_score * 0.15
            + self.source_agreement * 0.10
        )
        return round(min(max(score, 0.0), 1.0), 4)
