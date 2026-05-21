import os
from datetime import datetime, timezone
from loguru import logger
from app.config import settings


def _hot_cache_path() -> str:
    return os.path.join(settings.indices_dir, "hot.md")


def write_hot_cache(query: str, result: dict) -> None:
    answer = result.get("answer", "")
    sources = result.get("source_provenance", [])
    passed = result.get("passed", False)
    confidence = result.get("confidence", 0.0)

    words = answer.split()
    answer_body = " ".join(words[:500]) + " …" if len(words) > 500 else answer

    sources_block = "\n".join(f"- {s}" for s in sources) if sources else "- (none)"

    open_thread = ""
    if result.get("needs_retrieval") and result.get("retrieval_hint"):
        open_thread = result["retrieval_hint"]

    content = f"""# Hot Cache
**Written**: {datetime.now(timezone.utc).isoformat()}
**Status**: {"PASS" if passed else "FAIL"} | Confidence: {confidence:.2f}

## Last Query
{query}

## Key Findings
{answer_body}

## Sources Cited
{sources_block}

## Open Threads
{open_thread if open_thread else "(none)"}"""

    os.makedirs(settings.indices_dir, exist_ok=True)
    with open(_hot_cache_path(), "w", encoding="utf-8") as f:
        f.write(content)
    logger.debug(f"Hot cache written to {_hot_cache_path()}")


def read_hot_cache() -> str | None:
    path = _hot_cache_path()
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        content = f.read().strip()
    return content or None
