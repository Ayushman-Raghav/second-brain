from app.config import settings

SMALL = settings.llm_small_model
MID = settings.llm_mid_model
LARGE = settings.llm_large_model

# complexity -> (generator_model, evaluator_model). Planner is always SMALL.
# Evaluator uses MID even for simple: 8B is unreliable at fact-checking dense
# technical chunks and incorrectly rejects grounded answers that paraphrase
# source text.
ROUTES: dict[str, tuple[str, str]] = {
    "simple": (SMALL, MID),
    "medium": (SMALL, SMALL),  # MID (qwen) max_tokens floor exceeds its 1000 OTPM free-tier cap
    "complex": (LARGE, MID),
}


def route(complexity: str | None) -> tuple[str, str]:
    """Return (generator_model, evaluator_model); unknown complexity routes as medium."""
    return ROUTES.get((complexity or "medium").lower(), ROUTES["medium"])
