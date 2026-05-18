import hashlib
from pathlib import Path
from loguru import logger

import fitz
from docx import Document
import markdown
from bs4 import BeautifulSoup


SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt", ".docx"}


def _extract_pdf(path: Path) -> str:
    doc = fitz.open(str(path))
    pages = [page.get_text() for page in doc]
    doc.close()
    return "\n".join(pages)


def _extract_markdown(path: Path) -> str:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    html = markdown.markdown(raw)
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