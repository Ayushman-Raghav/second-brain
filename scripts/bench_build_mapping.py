"""Build a dsid -> chunk_ids mapping table from the live turbovec index, for
scoring EnterpriseRAG-Bench retrieval against expected_doc_ids.
"""
import json
import pathlib
import collections

INDEX_PATH = pathlib.Path("indices/payload.json")
OUTPUT_PATH = pathlib.Path("bench_mapping.json")


def main() -> None:
    data = json.loads(INDEX_PATH.read_text())
    store = data["payload_store"]

    mapping: dict[str, dict] = {}
    chunk_ids_by_dsid: dict[str, list[int]] = collections.defaultdict(list)
    source_type_by_dsid: dict[str, str] = {}

    for chunk_id, entry in store.items():
        source = entry.get("source", "")
        if not source.startswith("dsid_"):
            continue
        chunk_ids_by_dsid[source].append(int(chunk_id))
        source_type_by_dsid[source] = entry.get("source_type", "document")

    for dsid, chunk_ids in chunk_ids_by_dsid.items():
        mapping[dsid] = {
            "chunk_ids": chunk_ids,
            "source_type": source_type_by_dsid[dsid],
        }

    OUTPUT_PATH.write_text(json.dumps(mapping, indent=2))

    total_chunks = sum(len(v["chunk_ids"]) for v in mapping.values())
    print(f"Total dsids mapped: {len(mapping)}")
    print(f"Total chunks covered: {total_chunks}")


if __name__ == "__main__":
    main()
