from datetime import datetime, timezone, timedelta

import pytest

from app.memory.guardrails import (
    ConfidenceGate,
    CompositeConfidence,
    DecayEngine,
    KnowledgePromotion,
    SourceType,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _chunk(source_type: str, ingested_at: str | None = None) -> dict:
    c: dict = {"source_type": source_type, "text": "sample", "source": "test.pdf"}
    if ingested_at is not None:
        c["ingested_at"] = ingested_at
    return c


def _old_ts(days: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()


def _now_ts() -> str:
    return datetime.now(timezone.utc).isoformat()


# ── ConfidenceGate ────────────────────────────────────────────────────────────

def test_confidence_gate_rejects_generated_below_threshold():
    gate = ConfidenceGate()
    chunk = _chunk("generated")
    assert gate.should_ingest(chunk, 0.74) is False


def test_confidence_gate_accepts_generated_at_threshold():
    gate = ConfidenceGate()
    chunk = _chunk("generated")
    assert gate.should_ingest(chunk, 0.75) is True


def test_confidence_gate_accepts_generated_above_threshold():
    gate = ConfidenceGate()
    chunk = _chunk("generated")
    assert gate.should_ingest(chunk, 0.90) is True


def test_confidence_gate_always_passes_authoritative():
    gate = ConfidenceGate()
    chunk = _chunk("authoritative")
    # Zero composite score — gate should still pass for authoritative
    assert gate.should_ingest(chunk, 0.0) is True


def test_confidence_gate_rejects_distilled_below_threshold():
    gate = ConfidenceGate()
    chunk = _chunk("distilled")
    assert gate.should_ingest(chunk, 0.49) is False


def test_confidence_gate_accepts_distilled_at_threshold():
    gate = ConfidenceGate()
    chunk = _chunk("distilled")
    assert gate.should_ingest(chunk, 0.50) is True


def test_confidence_gate_unknown_source_type_uses_generated_threshold():
    gate = ConfidenceGate()
    chunk = _chunk("mystery_type")
    assert gate.should_ingest(chunk, 0.74) is False
    assert gate.should_ingest(chunk, 0.75) is True


# ── CompositeConfidence ───────────────────────────────────────────────────────

def test_composite_confidence_all_ones():
    cc = CompositeConfidence(
        retrieval_score=1.0,
        citation_density=1.0,
        evaluator_score=1.0,
        freshness_score=1.0,
        source_agreement=1.0,
    )
    assert cc.composite() == 1.0


def test_composite_confidence_all_zeros():
    cc = CompositeConfidence(
        retrieval_score=0.0,
        citation_density=0.0,
        evaluator_score=0.0,
        freshness_score=0.0,
        source_agreement=0.0,
    )
    assert cc.composite() == 0.0


def test_composite_confidence_clamps_above_one():
    cc = CompositeConfidence(
        retrieval_score=1.5,
        citation_density=1.5,
        evaluator_score=1.5,
        freshness_score=1.5,
        source_agreement=1.5,
    )
    assert cc.composite() == 1.0


def test_composite_confidence_weights_sum_correctly():
    # evaluator_score dominates at 0.30 weight
    cc = CompositeConfidence(
        retrieval_score=0.0,
        citation_density=0.0,
        evaluator_score=1.0,
        freshness_score=0.0,
        source_agreement=0.0,
    )
    assert cc.composite() == round(0.30, 4)


# ── DecayEngine ───────────────────────────────────────────────────────────────

def test_decay_fresh_generated_chunk_near_one():
    chunk = _chunk("generated", _now_ts())
    score = DecayEngine().freshness_score(chunk)
    assert score > 0.99


def test_decay_returns_zero_for_expired_generated_chunk():
    # 200 days >> 92.9-day expiry horizon for 14-day half-life generated chunks
    chunk = _chunk("generated", _old_ts(200))
    score = DecayEngine().freshness_score(chunk)
    assert score == 0.0


def test_decay_authoritative_never_decays():
    chunk = _chunk("authoritative", _old_ts(3650))
    score = DecayEngine().freshness_score(chunk)
    assert score == 1.0


def test_decay_missing_ingested_at_returns_one():
    chunk = _chunk("generated")  # no ingested_at
    assert DecayEngine().freshness_score(chunk) == 1.0


def test_decay_half_life_at_14_days_is_point_five():
    chunk = _chunk("generated", _old_ts(14))
    score = DecayEngine().freshness_score(chunk)
    # Score at exactly one half-life should be ~0.5 (within 1% for rounding)
    assert 0.49 <= score <= 0.51


def test_decay_user_authored_90d_half_life():
    chunk = _chunk("user_authored", _old_ts(90))
    score = DecayEngine().freshness_score(chunk)
    assert 0.49 <= score <= 0.51


def test_decay_inferred_expires_quickly():
    # 7-day half-life: 70 days = 10 half-lives → 0.5^10 ≈ 0.001 < _MIN_FRESHNESS
    chunk = _chunk("inferred", _old_ts(70))
    assert DecayEngine().freshness_score(chunk) == 0.0


# ── KnowledgePromotion ────────────────────────────────────────────────────────

def test_promotion_generated_to_evaluated():
    p = KnowledgePromotion()
    result = p.promote({"source_type": "generated", "text": "x"})
    assert result["promotion_stage"] == "evaluated"


def test_promotion_evaluated_to_approved():
    p = KnowledgePromotion()
    result = p.promote({"promotion_stage": "evaluated", "text": "x"})
    assert result["promotion_stage"] == "approved"


def test_promotion_approved_to_authoritative():
    p = KnowledgePromotion()
    result = p.promote({"promotion_stage": "approved", "text": "x"})
    assert result["promotion_stage"] == "authoritative"
    assert result["source_type"] == SourceType.authoritative.value


def test_promotion_authoritative_stays_at_top():
    p = KnowledgePromotion()
    result = p.promote({"promotion_stage": "authoritative", "text": "x"})
    assert result["promotion_stage"] == "authoritative"


def test_promotion_full_pipeline():
    p = KnowledgePromotion()
    chunk = {"source_type": "generated", "text": "x"}
    chunk = p.promote(chunk)
    assert chunk["promotion_stage"] == "evaluated"
    chunk = p.promote(chunk)
    assert chunk["promotion_stage"] == "approved"
    chunk = p.promote(chunk)
    assert chunk["promotion_stage"] == "authoritative"
    assert chunk["source_type"] == SourceType.authoritative.value


def test_promotion_preserves_existing_fields():
    p = KnowledgePromotion()
    original = {"source_type": "generated", "text": "hello", "source": "doc.pdf"}
    result = p.promote(original)
    assert result["text"] == "hello"
    assert result["source"] == "doc.pdf"
    # original is unchanged (promote returns a copy)
    assert "promotion_stage" not in original


def test_promotion_unknown_stage_starts_from_beginning():
    p = KnowledgePromotion()
    result = p.promote({"source_type": "mystery", "text": "x"})
    assert result["promotion_stage"] == "evaluated"
