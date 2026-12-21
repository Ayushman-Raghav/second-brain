import hashlib
import os
from datetime import datetime, timezone
from loguru import logger
from app.config import settings


def _hot_cache_path(user_id: str | None = None) -> str:
    # One file per user. A shared file would carry one user's answer (built
    # from chunks only they may see) into the next user's Planner prompt,
    # bypassing the kernel RBAC allowlist. The id is hashed so it never
    # becomes part of a filesystem path as-is.
    if not user_id:
        return os.path.join(settings.indices_dir, "hot.md")
    digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:32]
    return os.path.join(settings.indices_dir, "hot", f"{digest}.md")


def write_hot_cache(query: str, result: dict, user_id: str | None = None) -> None:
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

    path = _hot_cache_path(user_id)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    logger.debug(f"Hot cache written to {path}")


def read_hot_cache(user_id: str | None = None) -> str | None:
    path = _hot_cache_path(user_id)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        content = f.read().strip()
    return content or None
