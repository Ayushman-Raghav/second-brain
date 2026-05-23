from dataclasses import dataclass
from app.config import settings

SMALL = settings.llm_small_model
MID = settings.llm_mid_model
LARGE = settings.llm_large_model

# Relative cost per token vs LARGE baseline (approximation)
_COST = {SMALL: 0.1, MID: 0.8, LARGE: 1.0}
_BASELINE_COST = 3 * _COST[LARGE]  # all three agents on LARGE


@dataclass
class ModelAssignment:
    planner_model: str
    generator_model: str
    evaluator_model: str
    complexity: str
    reason: str
    estimated_savings_pct: float


def route(complexity: str) -> ModelAssignment:
    """Route agents to models based on query complexity.

    Planner is always SMALL regardless of complexity.
    Evaluator for simple and medium tiers uses MID: 8B is unreliable at
    fact-checking dense technical chunks and incorrectly rejects grounded
    answers that paraphrase source text.
    """
    c = (complexity or "medium").lower()

    if c == "simple":
        gen_model = SMALL
        eval_model = MID
        reason = "simple — Planner/Generator on 8B instant, Evaluator on 70B for reliable fact-checking"
    elif c == "complex":
        gen_model = LARGE
        eval_model = MID
        reason = "complex — Generator on 70B-versatile, Evaluator on 70B, Planner on 8B"
    else:  # medium or unknown
        c = "medium"
        gen_model = MID
        eval_model = MID
        reason = "medium — Planner on 8B instant, Generator/Evaluator on 70B for reliable fact-checking"

    routed_cost = _COST[SMALL] + _COST[gen_model] + _COST[eval_model]
    savings_pct = round((_BASELINE_COST - routed_cost) / _BASELINE_COST * 100, 1)

    return ModelAssignment(
        planner_model=SMALL,
        generator_model=gen_model,
        evaluator_model=eval_model,
        complexity=c,
        reason=reason,
        estimated_savings_pct=savings_pct,
    )
