from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum


class SourceType(str, Enum):
    authoritative = "authoritative"
    generated = "generated"
    distilled = "distilled"
    user_authored = "user_authored"
    inferred = "inferred"
    external = "external"


@dataclass
class CompositeConfidence:
    """Weighted composite of five independent confidence signals (each 0.0–1.0)."""

    retrieval_score: float    # vector/BM25 match quality
    citation_density: float   # citations-per-chunk ratio
    evaluator_score: float    # evaluator grounding score
    freshness_score: float    # DecayEngine output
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


# None → no gate (always ingest)
_GATE_THRESHOLD: dict[SourceType, float | None] = {
    SourceType.authoritative: None,
    SourceType.generated: 0.75,
    SourceType.distilled: 0.50,
    SourceType.user_authored: None,
    SourceType.inferred: 0.75,
    SourceType.external: 0.60,
}

# None → never decays; otherwise exponential half-life in days
_HALF_LIFE_DAYS: dict[SourceType, float | None] = {
    SourceType.authoritative: None,
    SourceType.user_authored: 90.0,
    SourceType.generated: 14.0,
    SourceType.distilled: 30.0,
    SourceType.inferred: 7.0,
    SourceType.external: 30.0,
}

_PROMOTION_STAGES = ["generated", "evaluated", "approved", "authoritative"]

# Score below this is treated as 0.0 (effectively expired)
_MIN_FRESHNESS = 0.01


class ConfidenceGate:
    def should_ingest(self, chunk: dict, composite_score: float) -> bool:
        """Return True iff the chunk passes its ingestion quality threshold."""
        raw = chunk.get("source_type", SourceType.generated.value)
        try:
            st = SourceType(raw)
        except ValueError:
            st = SourceType.generated  # unknown type → conservative threshold
        threshold = _GATE_THRESHOLD.get(st)
        if threshold is None:
            return True
        return composite_score >= threshold


class DecayEngine:
    def freshness_score(self, chunk: dict) -> float:
        """Exponential decay: 1.0 when fresh, 0.0 when effectively expired.

        Score = 0.5 ^ (age_days / half_life). Returns 0.0 when score < _MIN_FRESHNESS.
        authoritative chunks never decay (returns 1.0 regardless of age).
        Missing ingested_at is treated as fresh (1.0).
        """
        raw = chunk.get("source_type", SourceType.generated.value)
        try:
            st = SourceType(raw)
        except ValueError:
            st = SourceType.generated

        half_life = _HALF_LIFE_DAYS.get(st)
        if half_life is None:
            return 1.0

        ingested_at = chunk.get("ingested_at")
        if not ingested_at:
            return 1.0

        try:
            ts = datetime.fromisoformat(ingested_at)
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
        except (ValueError, TypeError):
            return 1.0

        age_days = (datetime.now(timezone.utc) - ts).total_seconds() / 86400.0
        if age_days < 0:
            return 1.0

        score = 0.5 ** (age_days / half_life)
        return 0.0 if score < _MIN_FRESHNESS else round(score, 4)


class KnowledgePromotion:
    def promote(self, chunk: dict) -> dict:
        """Advance a chunk one stage through: generated → evaluated → approved → authoritative.

        Tracks progress in the 'promotion_stage' field. Sets source_type to
        'authoritative' when the final stage is reached.
        """
        stage = chunk.get("promotion_stage", chunk.get("source_type", "generated"))
        if isinstance(stage, SourceType):
            stage = stage.value

        try:
            idx = _PROMOTION_STAGES.index(stage)
        except ValueError:
            idx = 0

        next_idx = min(idx + 1, len(_PROMOTION_STAGES) - 1)
        new_stage = _PROMOTION_STAGES[next_idx]

        result = dict(chunk)
        result["promotion_stage"] = new_stage
        if new_stage == SourceType.authoritative.value:
            result["source_type"] = SourceType.authoritative.value
        return result
