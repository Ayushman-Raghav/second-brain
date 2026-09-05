import hashlib
import re
from pathlib import Path
from loguru import logger

import fitz
from docx import Document
import markdown
from bs4 import BeautifulSoup


SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt", ".docx"}

# Matches the YAML block between the opening and closing `---` delimiters.
_FM_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*\r?\n", re.DOTALL)


def parse_frontmatter(text: str) -> dict:
    """Return a flat dict of YAML frontmatter key/value pairs.

    Supports scalar values and simple YAML lists (two-space-indented ``- item``
    entries).  Complex YAML (nested mappings, multi-line scalars) is not
    supported — Slack-generated files only need scalar + list.
    """
    m = _FM_RE.match(text)
    if not m:
        return {}
    result: dict = {}
    current_key: str | None = None
    for line in m.group(1).splitlines():
        if line.startswith("  - ") and current_key is not None and isinstance(result.get(current_key), list):
            result[current_key].append(line[4:].strip())
        elif ":" in line and not line.startswith(" "):
            key, _, val = line.partition(":")
            key = key.strip()
            val = val.strip()
            if val:
                result[key] = val
                current_key = key
            else:
                result[key] = []
                current_key = key
    return result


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
    """Render a dict as a YAML-ish frontmatter block (scalars + simple lists)."""
    lines = ["---"]
    for k, v in data.items():
        if isinstance(v, list):
            lines.append(f"{k}:")
            for item in v:
                lines.append(f"  - {item}")
        else:
            # Escape colons in values that could confuse a YAML reader
            safe_v = str(v).replace(": ", ":  ")
            lines.append(f"{k}: {safe_v}")
    lines.append("---")
    return "\n".join(lines)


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
