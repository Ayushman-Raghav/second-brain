import json
import re

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_think_blocks(text: str) -> str:
    """Remove <think>...</think> reasoning blocks some models prepend before JSON."""
    return _THINK_BLOCK_RE.sub("", text).strip()


_UNSET = object()


def parse_llm_json(raw: str, default=_UNSET) -> dict:
    text = strip_think_blocks(raw).strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"(\{[\s\S]*\})", text)
        if m:
            try:
                return json.loads(m.group(1))
            except json.JSONDecodeError:
                pass
        if default is not _UNSET:
            return default
        raise ValueError(f"No JSON found in LLM output: {text[:200]!r}")
