import re

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_think_blocks(text: str) -> str:
    """Remove <think>...</think> reasoning blocks some models prepend before JSON."""
    return _THINK_BLOCK_RE.sub("", text).strip()
