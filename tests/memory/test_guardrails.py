from app.memory.guardrails import CompositeConfidence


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
