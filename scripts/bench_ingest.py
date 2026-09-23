"""Ingest staged EnterpriseRAG-Bench documents into the running server.

bench_staging/*.md is split into batch_NNN/ subdirectories of 100 files each,
and each batch is ingested via one POST /ingest/directory call (the endpoint
that actually parses frontmatter — see Phase-1 notes on why /ingest/file
can't be used here).

Requires the server already running at http://localhost:8000 (started
separately; this script does not manage the server process).
"""
import math
import pathlib
import shutil
import time

import requests

STAGING_DIR = pathlib.Path("bench_staging")
BATCH_SIZE = 100
BASE_URL = "http://localhost:8000/api/v1"
BATCH_SLEEP_S = 10
RETRY_WAIT_S = 30


def split_into_batches() -> list[pathlib.Path]:
    files = sorted(p for p in STAGING_DIR.glob("*.md"))
    n_batches = math.ceil(len(files) / BATCH_SIZE)
    batch_dirs = []
    for i in range(n_batches):
        batch_dir = STAGING_DIR / f"batch_{i + 1:03d}"
        batch_dir.mkdir(exist_ok=True)
        batch_dirs.append(batch_dir)
        for f in files[i * BATCH_SIZE : (i + 1) * BATCH_SIZE]:
            shutil.move(str(f), str(batch_dir / f.name))
    return batch_dirs


def ingest_batch(batch_dir: pathlib.Path) -> tuple[bool, int]:
    body = {"directory": str(batch_dir.resolve()), "force": True}
    for attempt in (1, 2):
        try:
            resp = requests.post(f"{BASE_URL}/ingest/directory", json=body, timeout=600)
        except requests.RequestException as exc:
            if attempt == 1:
                time.sleep(RETRY_WAIT_S)
                continue
            print(f"  error: request failed: {exc}")
            return False, 0
        if resp.status_code >= 500:
            if attempt == 1:
                time.sleep(RETRY_WAIT_S)
                continue
            print(f"  error: HTTP {resp.status_code} on retry: {resp.text[:200]}")
            return False, 0
        if resp.status_code != 200:
            print(f"  error: HTTP {resp.status_code}: {resp.text[:200]}")
            return False, 0
        chunks = sum(item.get("chunks_stored", 0) for item in resp.json().get("ingested", []))
        return True, chunks
    return False, 0


def main() -> None:
    batch_dirs = split_into_batches()
    total = len(batch_dirs)

    total_chunks = 0
    errored_batches: list[str] = []

    for i, batch_dir in enumerate(batch_dirs, start=1):
        ok, chunks = ingest_batch(batch_dir)
        status = "ok" if ok else "error"
        if ok:
            total_chunks += chunks
        else:
            errored_batches.append(batch_dir.name)
        print(f"[batch {i}/{total}] dir={batch_dir.name} chunks_stored={chunks} status={status}")
        time.sleep(BATCH_SLEEP_S)

    print()
    print(f"Total batches attempted: {total}")
    print(f"Total chunks stored: {total_chunks}")
    print(f"Batches errored: {errored_batches if errored_batches else 'none'}")


if __name__ == "__main__":
    main()
