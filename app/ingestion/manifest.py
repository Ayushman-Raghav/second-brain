import json
import hashlib
import os
from datetime import datetime, timezone
from pathlib import Path
from loguru import logger
from app.config import settings


def _manifest_path() -> str:
    return os.path.join(settings.indices_dir, "manifest.json")


def compute_file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def load_manifest() -> dict:
    path = _manifest_path()
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_manifest(manifest: dict) -> None:
    os.makedirs(settings.indices_dir, exist_ok=True)
    path = _manifest_path()
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    os.replace(tmp, path)
    logger.debug(f"Manifest saved: {len(manifest)} entries")


def is_unchanged(path: Path, manifest: dict) -> bool:
    entry = manifest.get(str(path))
    if not entry:
        return False
    return entry.get("hash") == compute_file_hash(path)


def record_ingestion(
    path: Path,
    file_hash: str,
    chunk_ids: list[int],
    manifest: dict,
    source: str | None = None,
) -> None:
    manifest[str(path)] = {
        "hash": file_hash,
        "ingested_at": datetime.now(timezone.utc).isoformat(),
        "chunk_ids": chunk_ids,
        "source": source or path.name,
    }


def purge_stale_entries(
    manifest: dict,
    directory: Path,
) -> list[str]:
    """Delete turbovec chunks and manifest entries for files that have been
    removed from *directory* since they were ingested.

    Returns the list of source names that were cleaned up.
    """
    from app.db.turbovec_store import delete_by_source  # avoid circular at module level

    dir_resolved = directory.resolve()
    stale_keys = [
        k for k in manifest
        if Path(k).is_relative_to(dir_resolved) and not Path(k).exists()
    ]
    cleaned: list[str] = []
    for key in stale_keys:
        source = manifest[key].get("source", Path(key).name)
        delete_by_source(source)
        del manifest[key]
        cleaned.append(source)
        logger.info(f"Manifest purge: removed chunks for deleted source '{source}'")
    return cleaned
