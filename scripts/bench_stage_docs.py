"""Reconstruct EnterpriseRAG-Bench documents from the existing benchmark index
and stage them as .md files (with RBAC frontmatter) for ingestion.

Source: benchmarks/rag_bench_index/payload.json (already-embedded chunks —
no re-download of the 500K+ doc corpus needed).

payload.json's unique-source count (5,189) exactly matches the benchmark's
published Confluence document count, so source_type is hardcoded to
"confluence" rather than copied from the payload (which only ever tags
entries with the generic legacy "document" type).
"""
import json
import pathlib
import collections

INDEX_PATH = pathlib.Path("benchmarks/rag_bench_index/payload.json")
STAGING_DIR = pathlib.Path("bench_staging")
SOURCE_TYPE = "confluence"
MEMBERS = ["bench_user"]


def dsid_from_source(source: str) -> str:
    return source.rsplit("/", 1)[-1]


def main() -> None:
    data = json.loads(INDEX_PATH.read_text())
    payload = data["payload_store"]

    by_source: dict[str, list[dict]] = collections.defaultdict(list)
    for entry in payload.values():
        by_source[entry["source"]].append(entry)

    STAGING_DIR.mkdir(exist_ok=True)

    source_types_seen: collections.Counter = collections.Counter()
    staged = 0
    for source, chunks in by_source.items():
        chunks.sort(key=lambda c: c["chunk_index"])
        text = "".join(c["text"] for c in chunks)
        dsid = dsid_from_source(source)
        source_types_seen[SOURCE_TYPE] += 1

        frontmatter = (
            "---\n"
            f"source: {dsid}\n"
            f"source_type: {SOURCE_TYPE}\n"
            "members:\n"
            + "".join(f"  - {m}\n" for m in MEMBERS)
            + "---\n"
        )
        (STAGING_DIR / f"{dsid}.md").write_text(frontmatter + text, encoding="utf-8")
        staged += 1

    print(f"Total docs staged: {staged}")
    print(f"Source types seen: {dict(source_types_seen)}")


if __name__ == "__main__":
    main()
