import re

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_think_blocks(text: str) -> str:
    """Remove <think>...</think> reasoning blocks some models prepend before JSON."""
    return _THINK_BLOCK_RE.sub("", text).strip()


_UNSET = object()


def parse_llm_json(raw: str, default=_UNSET) -> dict:
    import re, json as _json
    text = strip_think_blocks(raw).strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = text.strip()
    try:
        return _json.loads(text)
    except _json.JSONDecodeError:
        m = re.search(r"(\{[\s\S]*\})", text)
        if m:
            try:
                return _json.loads(m.group(1))
            except _json.JSONDecodeError:
                pass
        if default is not _UNSET:
            return default
        raise ValueError(f"No JSON found in LLM output: {text[:200]!r}")
