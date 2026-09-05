import hashlib
import re
from pathlib import Path
from loguru import logger

import yaml
import fitz
from docx import Document
import markdown
from bs4 import BeautifulSoup


SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt", ".docx"}

# Matches the YAML block between the opening and closing `---` delimiters.
_FM_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*\r?\n", re.DOTALL)


class _FrontmatterSafeLoader(yaml.SafeLoader):
    """SafeLoader with float/int/timestamp auto-coercion disabled.

    Frontmatter fields like Slack's message_ts ("1748000000.000001") and
    Notion's created_time ("2026-05-20T10:00:00.000Z") are opaque IDs and
    timestamps that must stay strings. PyYAML's default resolvers would
    silently coerce them to float/int/datetime (confirmed: message_ts ->
    float, ISO timestamps -> datetime, "12:34:56"-shaped values -> int via
    the sexagesimal resolver). bool and null resolution are left intact —
    no current field is at risk from those.

    Scoped to this subclass only — yaml.SafeLoader itself, and any other
    yaml.safe_load() call, is unaffected (there are none elsewhere in this
    codebase today; confirmed via a repo-wide search).
    """


_FrontmatterSafeLoader.yaml_implicit_resolvers = {
    first_char: [
        (tag, regexp)
        for tag, regexp in resolvers
        if tag not in (
            "tag:yaml.org,2002:float",
            "tag:yaml.org,2002:int",
            "tag:yaml.org,2002:timestamp",
        )
    ]
    for first_char, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}


def parse_frontmatter(text: str) -> dict:
    """Return a flat dict of YAML frontmatter key/value pairs.

    Parsed with _FrontmatterSafeLoader so IDs and timestamps (Slack
    message_ts, Notion created_time, etc.) survive as plain strings
    instead of being silently reinterpreted as float/int/datetime.
    """
    m = _FM_RE.match(text)
    if not m:
        return {}
    return yaml.load(m.group(1), Loader=_FrontmatterSafeLoader) or {}


def read_frontmatter(path: Path) -> dict:
    """Read and parse YAML frontmatter from a file path (returns {} if absent)."""
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
        return parse_frontmatter(text)
    except Exception:
        return {}


def strip_frontmatter(text: str) -> str:
    """Remove the leading frontmatter block (if any) and return the body."""
    return _FM_RE.sub("", text, count=1)


def render_frontmatter(data: dict) -> str:
    """Render a dict as a YAML frontmatter block.

    yaml.safe_dump() quotes any value that would otherwise be ambiguous on
    read-back (numeric-looking, timestamp-shaped, etc.), so this also fixes
    the previous hand-rolled colon-escape hack — which was confirmed to be
    an active data-corruption bug (it permanently inserted an extra space
    into any value containing ": ", and was never actually needed for the
    old parser's own round-trip). Deleted entirely, not ported.
    """
    body = yaml.safe_dump(data, default_flow_style=False, sort_keys=False, allow_unicode=True)
    return f"---\n{body}---"


def _extract_pdf(path: Path) -> str:
    doc = fitz.open(str(path))
    pages = [page.get_text() for page in doc]
    doc.close()
    return "\n".join(pages)


def _extract_markdown(path: Path) -> str:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    body = strip_frontmatter(raw)
    html = markdown.markdown(body)
    return BeautifulSoup(html, "html.parser").get_text(separator="\n")


def _extract_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _extract_docx(path: Path) -> str:
    doc = Document(str(path))
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


EXTRACTORS = {
    ".pdf": _extract_pdf,
    ".md": _extract_markdown,
    ".txt": _extract_txt,
    ".docx": _extract_docx,
}


def extract_text(path: Path) -> str | None:
    ext = path.suffix.lower()
    extractor = EXTRACTORS.get(ext)
    if not extractor:
        logger.warning(f"Unsupported file type: {path.name}")
        return None
    try:
        text = extractor(path)
        return text.strip()
    except Exception as e:
        logger.error(f"Failed to extract {path.name}: {e}")
        return None


def scan_directory(data_dir: str) -> list[Path]:
    root = Path(data_dir)
    files = [
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    logger.info(f"Found {len(files)} supported files in {data_dir}")
    return files


def stable_chunk_id(source: str, chunk_index: int) -> int:
    raw = f"{source}::{chunk_index}"
    hash_bytes = hashlib.sha256(raw.encode()).digest()
    return int.from_bytes(hash_bytes[:8], byteorder="big") % (2**63)
