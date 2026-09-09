"""
PHASE 3 / STAGE 5 -- controlled chunk-size diagnostic experiment.

ONE substantive variable changed:  chunk_size / chunk_overlap.
Everything else held identical to the frozen bge-base baseline:
  corpus (5,189-doc Confluence slice), embedding model (BAAI/bge-base-en-v1.5),
  production chunk_text / embed_texts / embed_query, turbovec bit_width=4,
  top_k=10, RRF k=60, candidate pool top_k*2, filed/authoritative boosts,
  allowlist=None, source_type forced to "document" (exactly as the C0 build).

Configurations
  C0  512 / 64   -- production baseline. NOT rebuilt: reuse the frozen
                    benchmarks/rag_bench_index/ + scripts/rag_bench_results_baseline_v1_confluence.json
  C1  256 / 32   -- smaller chunks   -> benchmarks/rag_bench_index_chunk256/
  C2  1024 / 128 -- larger chunks    -> benchmarks/rag_bench_index_chunk1024/

Isolation (HARD -- verified by SHA-256 before/after):
  * live indices/                         -- NEVER written
  * benchmarks/rag_bench_index/            -- NEVER written (C0, frozen)
  * benchmarks/rag_bench_index_bgelarge/   -- NEVER written (prior diagnostic)
  * scripts/rag_bench_results_baseline_v1_confluence.json -- READ-ONLY
  * app/                                   -- not imported for mutation; in-process settings only

BM25 is rebuilt per experimental corpus (chunk text differs -> BM25 differs).
The rank_bm25 implementation is untouched; only the benchmark's cross-call
BM25Okapi memoisation from benchmark_enterprise_rag_recall is reused.

Scope: the 23 frozen diagnostic questions only (scripts/diagnostic_set.json:
15 semantic + 4 constrained + 4 conflicting_info). NOT the 114-q benchmark.

Embedding-time gate: --plan calibrates on a 200-chunk sample and projects the
full-corpus embed time. If a projection exceeds EMBED_TIME_LIMIT_S (2 h) the
experiment STOPS and reports -- no embedding is launched.

Run:
    # 1. cheap: chunk both corpora, validate, project embed cost, STOP
    HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8 venv/Scripts/python.exe scripts/bench_chunksize_diagnostic.py --plan

    # 2. after approval: build one isolated index (embeds)
    HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8 venv/Scripts/python.exe scripts/bench_chunksize_diagnostic.py --build C1
    HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8 venv/Scripts/python.exe scripts/bench_chunksize_diagnostic.py --build C2

    # 3. score all 23 questions x {vector,bm25,hybrid} for C0/C1/C2
    HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8 venv/Scripts/python.exe scripts/bench_chunksize_diagnostic.py --score
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

# import-time side effects we WANT: WARNING-only logging + the cross-call BM25 cache
import benchmark_enterprise_rag_recall as bench  # noqa: E402
from benchmark_enterprise_rag_recall import (  # noqa: E402
    _load_confluence_slice, _dir_hash, _manifest_key, _reset_state,
    _first_gold_rank, _rebuild_bm25_from_payload, SOURCE_TYPE,
    EMBED_TIME_LIMIT_S, CALIBRATION_SAMPLE, EXPECTED_DOCS,
)
from rag_bench_corrected_metrics import (  # noqa: E402
    coverage_at_k, ndcg_at_10_multi, legacy_first_rel_ndcg10,
)

import app.db.turbovec_store as tvs  # noqa: E402
import app.retrieval.searcher as searcher  # noqa: E402
from app.config import settings  # noqa: E402
from app.ingestion.chunker import chunk_text  # noqa: E402
from app.ingestion.embedder import embed_texts, get_model  # noqa: E402
from app.ingestion.file_connector import stable_chunk_id  # noqa: E402

MODEL = "BAAI/bge-base-en-v1.5"
DIM = 768
TOP_K = 10
KS = (1, 5, 10)

# C0 = 512/64, frozen. C1/C2 built here.
CONFIGS: dict[str, tuple[int, int]] = {"C1": (256, 32), "C2": (1024, 128)}
INDEX_DIR = {
    "C1": REPO_ROOT / "benchmarks" / "rag_bench_index_chunk256",
    "C2": REPO_ROOT / "benchmarks" / "rag_bench_index_chunk1024",
}

BASE_INDEX_DIR = REPO_ROOT / "benchmarks" / "rag_bench_index"           # C0, frozen
LARGE_INDEX_DIR = REPO_ROOT / "benchmarks" / "rag_bench_index_bgelarge"  # prior diag, frozen
FROZEN = REPO_ROOT / "scripts" / "rag_bench_results_baseline_v1_confluence.json"
DIAG_SET = REPO_ROOT / "scripts" / "diagnostic_set.json"
OUT = REPO_ROOT / "scripts" / "chunksize_diagnostic_results.json"

EXPORT_PATH = {
    "C1": REPO_ROOT / "scripts" / "chunksize_c1_colab_export.json",
    "C2": REPO_ROOT / "scripts" / "chunksize_c2_colab_export.json",
}
# filled in after a Colab encode run; the import step refuses a .npy whose
# SHA-256 is not listed here (verified out-of-band before pasting).
EXPECTED_VECTOR_SHA256: dict[str, str] = {
    "C1": "af090cd2ba77da2a31b61fd3e6a7b2ac048cd298060827b2c471d8b52ae1202d",
    "C2": "ecba28d1960c0924870f3eefd3670292e7357ccfbbddfe871f58e4c81a815316",
}

EXPECTED_C0_CHUNKS = 16722


# ---------------------------------------------------------------------------
# corpus re-chunk (production chunk_text; source_type forced to "document"
# exactly as the C0 build in benchmark_enterprise_rag_recall._build)
# ---------------------------------------------------------------------------

def _chunk_corpus(docs: list[dict]) -> list[dict]:
    all_sub: list[dict] = []
    for d in docs:
        source = f"enterprise_rag_bench/{d['doc_id']}"
        content = f"{d['title']}\n\n{d['content']}"
        for sc in chunk_text(content, source):
            sc["source_type"] = "document"   # neutralise authoritative/answer boosts (== C0)
            sc["file_type"] = SOURCE_TYPE
            all_sub.append(sc)
    return all_sub


def _set_chunking(cfg: str) -> None:
    cs, ov = CONFIGS[cfg]
    settings.chunk_size = cs
    settings.chunk_overlap = ov
    tvs.settings.chunk_size = cs
    tvs.settings.chunk_overlap = ov


def _integrity_snapshot(live_dir: str) -> dict:
    return {
        "_live_dir": live_dir,
        "live": _dir_hash(live_dir),
        "c0_idx": _dir_hash(str(BASE_INDEX_DIR)),
        "large_idx": _dir_hash(str(LARGE_INDEX_DIR)),
        "frozen": hashlib.sha256(FROZEN.read_bytes()).hexdigest(),
    }


def _integrity_check(before: dict, tag: str) -> bool:
    now = _integrity_snapshot(before["_live_dir"])
    ok = True
    for k in ("live", "c0_idx", "large_idx", "frozen"):
        same = now[k] == before[k]
        ok &= same
        print(f"  [{tag}] {k:<10} {'UNCHANGED' if same else 'CHANGED !!!'}")
    return ok


# ---------------------------------------------------------------------------
# validation shared by --plan and --build
# ---------------------------------------------------------------------------

def _validate_chunks(cfg: str, docs: list[dict], all_sub: list[dict]) -> dict:
    cs, ov = CONFIGS[cfg]
    docids = {d["doc_id"] for d in docs}

    # stable provenance + id-collision guard
    ids: list[int] = []
    prov_bad = 0
    per_doc_idx: dict[str, list[int]] = {}
    for sc in all_sub:
        cid = stable_chunk_id(sc["source"], sc["chunk_index"])
        ids.append(cid)
        did = sc["source"].split("/", 1)[-1]
        per_doc_idx.setdefault(did, []).append(sc["chunk_index"])
        if not sc["source"].startswith("enterprise_rag_bench/") or did not in docids:
            prov_bad += 1
    dup = len(ids) - len(set(ids))

    # chunk_index within each doc must be 0..n-1 contiguous (production chunker invariant)
    idx_bad = sum(
        1 for did, idxs in per_doc_idx.items() if sorted(idxs) != list(range(len(idxs)))
    )

    docs_with_chunks = set(per_doc_idx)
    docs_missing = docids - docs_with_chunks

    # diagnostic gold coverage
    diag = json.loads(DIAG_SET.read_text(encoding="utf-8"))
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    fpq = {q["qid"]: q for q in frozen["per_query"]}
    _, questions = _load_confluence_slice()
    qmap = {q["question_id"]: q for q in questions}

    gold_all: set[str] = set()
    gold_missing_doc: list[tuple[str, str]] = []
    gold_missing_chunk: list[tuple[str, str]] = []
    gold_mismatch_vs_frozen: list[str] = []
    for q in diag["questions"]:
        qid = q["question_id"]
        expected = list(qmap[qid]["expected_doc_ids"])
        corpus_gold = {g for g in expected if g in docids}
        frozen_gold = set(fpq[qid]["gold_doc_ids"])
        if corpus_gold != frozen_gold:
            gold_mismatch_vs_frozen.append(qid)
        if not corpus_gold:
            gold_missing_doc.append((qid, "NO gold doc in corpus"))
        for g in corpus_gold:
            gold_all.add(g)
            if g not in docs_with_chunks:
                gold_missing_chunk.append((qid, g))

    rep = {
        "config": cfg, "chunk_size": cs, "chunk_overlap": ov,
        "n_docs": len(docs), "n_chunks": len(all_sub),
        "ratio_vs_C0_chunks": round(len(all_sub) / EXPECTED_C0_CHUNKS, 3),
        "provenance_bad": prov_bad,
        "duplicate_stable_ids": dup,
        "noncontiguous_chunk_index_docs": idx_bad,
        "docs_with_zero_chunks": sorted(docs_missing),
        "diagnostic_gold_docs": len(gold_all),
        "gold_docs_missing_from_corpus": gold_missing_doc,
        "gold_docs_with_no_experimental_chunk": gold_missing_chunk,
        "gold_set_mismatch_vs_frozen_baseline": gold_mismatch_vs_frozen,
    }
    return rep


def _print_validation(rep: dict) -> bool:
    print(f"\n--- {rep['config']}  ({rep['chunk_size']}/{rep['chunk_overlap']} words) "
          f"------------------------------------------------")
    print(f"  documents chunked            : {rep['n_docs']}   (expect {EXPECTED_DOCS})")
    print(f"  chunks produced              : {rep['n_chunks']}   "
          f"({rep['ratio_vs_C0_chunks']}x the {EXPECTED_C0_CHUNKS} C0 chunks)")
    print(f"  provenance bad               : {rep['provenance_bad']}")
    print(f"  duplicate stable chunk ids   : {rep['duplicate_stable_ids']}")
    print(f"  non-contiguous chunk_index   : {rep['noncontiguous_chunk_index_docs']} docs")
    print(f"  docs with zero chunks        : {len(rep['docs_with_zero_chunks'])}")
    print(f"  distinct diagnostic gold docs: {rep['diagnostic_gold_docs']}")
    print(f"  gold docs missing from corpus: {rep['gold_docs_missing_from_corpus'] or 'none'}")
    print(f"  gold docs w/ no exp. chunk   : {rep['gold_docs_with_no_experimental_chunk'] or 'none'}")
    print(f"  gold set vs frozen baseline  : "
          f"{'IDENTICAL' if not rep['gold_set_mismatch_vs_frozen_baseline'] else rep['gold_set_mismatch_vs_frozen_baseline']}")

    hard = []
    if rep["n_docs"] != EXPECTED_DOCS:
        hard.append(f"doc count {rep['n_docs']} != {EXPECTED_DOCS}")
    if rep["provenance_bad"]:
        hard.append(f"{rep['provenance_bad']} chunks with broken provenance")
    if rep["duplicate_stable_ids"]:
        hard.append(f"{rep['duplicate_stable_ids']} duplicate stable ids")
    if rep["noncontiguous_chunk_index_docs"]:
        hard.append("non-contiguous chunk_index")
    if rep["gold_docs_with_no_experimental_chunk"]:
        hard.append("a diagnostic gold doc has no experimental chunk")
    if rep["gold_set_mismatch_vs_frozen_baseline"]:
        hard.append("diagnostic gold set differs from the frozen baseline")
    if rep["gold_docs_missing_from_corpus"]:
        hard.append("a diagnostic question has no gold doc in the corpus")
    if hard:
        print(f"  >>> HARD-STOP CONDITIONS: {hard}")
        return False
    print("  validation: OK")
    return True


# ---------------------------------------------------------------------------
# --plan : chunk + validate + calibrate, no embedding
# ---------------------------------------------------------------------------

def plan() -> None:
    live_dir = str(REPO_ROOT / settings.indices_dir)
    before = _integrity_snapshot(live_dir)

    print("=" * 92)
    print("PHASE 3 / STAGE 5 -- CHUNK-SIZE DIAGNOSTIC  --  PLAN (no embedding)")
    print("=" * 92)
    print(f"  embedding model : {MODEL} (dim {DIM})   [unchanged from C0]")
    print(f"  live indices/   : {live_dir}  sha {before['live'][:16]}")
    print(f"  C0 bench index  : {BASE_INDEX_DIR.name}  sha {before['c0_idx'][:16]}  (frozen, reused)")
    print(f"  bge-large index : {LARGE_INDEX_DIR.name}  sha {before['large_idx'][:16]}  (frozen)")
    print(f"  frozen baseline : sha {before['frozen'][:16]}  (read-only)")
    print(f"  embed-time gate : {EMBED_TIME_LIMIT_S / 3600:.1f} h per config")

    docs, _ = _load_confluence_slice()

    get_model()                      # load once, outside the timed sample
    embed_texts(["warmup"])

    summaries = []
    all_ok = True
    for cfg in CONFIGS:
        _set_chunking(cfg)
        all_sub = _chunk_corpus(docs)
        rep = _validate_chunks(cfg, docs, all_sub)
        ok = _print_validation(rep)
        all_ok &= ok

        sample = [c["text"] for c in all_sub[:CALIBRATION_SAMPLE]]
        t0 = time.perf_counter()
        embed_texts(sample)
        per_chunk = (time.perf_counter() - t0) / len(sample)
        projected = per_chunk * len(all_sub)
        rep["embed_ms_per_chunk"] = round(per_chunk * 1000, 1)
        rep["embed_projected_s"] = round(projected, 1)
        rep["embed_projected_h"] = round(projected / 3600, 2)
        rep["exceeds_gate"] = projected > EMBED_TIME_LIMIT_S
        print(f"  embed calibration            : {per_chunk * 1000:.1f} ms/chunk "
              f"(200-chunk sample, batch 32, CPU)")
        print(f"  projected full embed         : {projected / 60:.1f} min "
              f"({projected / 3600:.2f} h)   {'*** EXCEEDS GATE ***' if rep['exceeds_gate'] else 'within gate'}")
        summaries.append(rep)

    after_ok = _integrity_check(before, "plan")

    print("\n" + "=" * 92)
    print("PLAN SUMMARY")
    print("-" * 92)
    for r in summaries:
        print(f"  {r['config']}  {r['chunk_size']:>4}/{r['chunk_overlap']:<3}  "
              f"chunks={r['n_chunks']:>6} ({r['ratio_vs_C0_chunks']}x)   "
              f"embed ~{r['embed_projected_s'] / 60:5.1f} min   "
              f"{'GATE EXCEEDED' if r['exceeds_gate'] else 'ok'}   "
              f"validation {'OK' if not (r['gold_docs_with_no_experimental_chunk'] or r['gold_set_mismatch_vs_frozen_baseline'] or r['provenance_bad'] or r['duplicate_stable_ids']) else 'FAIL'}")
    print(f"\n  nothing was embedded, nothing was written.")
    print(f"  integrity: {'PASS' if after_ok else 'FAIL'}   validation: {'PASS' if all_ok else 'FAIL'}")
    print("=" * 92)

    (OUT.parent / "chunksize_plan.json").write_text(
        json.dumps({"configs": summaries, "integrity_ok": after_ok,
                    "embed_time_limit_s": EMBED_TIME_LIMIT_S}, indent=2),
        encoding="utf-8",
    )
    print(f"\nplan written: scripts/chunksize_plan.json")
    if not all_ok:
        raise SystemExit("HARD STOP: a validation check failed (see above).")
    if any(r["exceeds_gate"] for r in summaries):
        raise SystemExit("HARD STOP: a config exceeds the embed-time gate. Not embedding.")


# ---------------------------------------------------------------------------
# --export : Phase A -- deterministic chunk export for offline (Colab) encoding
# ---------------------------------------------------------------------------

def export() -> None:
    live_dir = str(REPO_ROOT / settings.indices_dir)
    before = _integrity_snapshot(live_dir)

    print("=" * 92)
    print("PHASE 3 / STAGE 5 -- CHUNK-SIZE DIAGNOSTIC -- PHASE A: EXPORT (no embedding)")
    print("=" * 92)
    docs, _ = _load_confluence_slice()

    for cfg in CONFIGS:
        _set_chunking(cfg)
        cs, ov = CONFIGS[cfg]
        all_sub = _chunk_corpus(docs)
        rep = _validate_chunks(cfg, docs, all_sub)
        if not _print_validation(rep):
            raise SystemExit(f"HARD STOP: {cfg} validation failed; not exporting.")

        rows = [
            {
                "row": i,
                "source": sc["source"],
                "chunk_index": sc["chunk_index"],
                "chunk_id": stable_chunk_id(sc["source"], sc["chunk_index"]),
                "text": sc["text"],
            }
            for i, sc in enumerate(all_sub)
        ]
        # row order + id-collision guard (again, on the exact serialised rows)
        assert [r["row"] for r in rows] == list(range(len(rows)))
        assert len({r["chunk_id"] for r in rows}) == len(rows)

        payload = {
            "config": cfg,
            "chunk_size": cs,
            "chunk_overlap": ov,
            "embedding_model": MODEL,
            "embedding_dim": DIM,
            "n_docs": rep["n_docs"],
            "n_chunks": len(rows),
            "row_order": "docs in _load_confluence_slice() order, then chunk_index ascending",
            "encode_params": {
                "normalize_embeddings": True,
                "batch_size": 32,
                "prefix": None,
                "note": "raw passage text, NO query/passage prefix (matches app.ingestion.embedder.embed_texts)",
            },
            "chunks": rows,
        }
        path = EXPORT_PATH[cfg]
        path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                        encoding="utf-8")
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        print(f"\n  {cfg}: wrote {path.name}")
        print(f"       chunks     : {len(rows)}")
        print(f"       size       : {len(raw):,} bytes ({len(raw) / 1024 / 1024:.1f} MiB)")
        print(f"       SHA-256    : {sha}")

    ok = _integrity_check(before, "export")
    print("\n" + "=" * 92)
    print(f"EXPORT COMPLETE. Nothing embedded. Integrity: {'PASS' if ok else 'FAIL'}")
    print("Next: encode both exports on Colab (scripts/chunksize_colab_encode.py),")
    print("then --import-vectors C1 <c1.npy> and --import-vectors C2 <c2.npy>.")
    print("=" * 92)
    if not ok:
        raise SystemExit("HARD STOP: a protected artifact changed during export.")


# ---------------------------------------------------------------------------
# --import-vectors C1|C2 <path.npy> : Phase C -- import Colab bge-base vectors
# ---------------------------------------------------------------------------

def import_vectors(cfg: str, npy_path: str, do_score: bool) -> None:
    import numpy as np

    if cfg not in CONFIGS:
        raise SystemExit(f"unknown config {cfg!r}; expected one of {list(CONFIGS)}")
    idx_dir = INDEX_DIR[cfg]
    cs, ov = CONFIGS[cfg]
    npy = Path(npy_path)

    live_dir = str(REPO_ROOT / settings.indices_dir)
    before = _integrity_snapshot(live_dir)

    print("=" * 92)
    print(f"PHASE 3 / STAGE 5 -- PHASE C: import Colab bge-base vectors for {cfg} ({cs}/{ov})")
    print("=" * 92)

    # -- 1. load + hash-verify the vector file ----------------------------
    raw = npy.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    print(f"[1] vectors: {npy}  ({len(raw):,} bytes)")
    print(f"[1] SHA-256: {sha}")
    expected = EXPECTED_VECTOR_SHA256.get(cfg) or ""
    if not expected:
        raise SystemExit(f"HARD STOP: EXPECTED_VECTOR_SHA256[{cfg!r}] is empty. "
                         "Set it to the out-of-band-verified hash before importing.")
    if sha != expected:
        raise SystemExit(f"HARD STOP: {cfg} vector SHA-256 {sha} != expected {expected}")
    try:
        vectors = np.load(npy)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"HARD STOP: cannot load .npy: {type(e).__name__}: {e}")
    print(f"[1] shape={vectors.shape}  dtype={vectors.dtype}")

    # -- 2. load this config's OWN export -------------------------------
    exp = json.loads(EXPORT_PATH[cfg].read_text(encoding="utf-8"))
    if exp["config"] != cfg or exp["chunk_size"] != cs or exp["chunk_overlap"] != ov:
        raise SystemExit(f"HARD STOP: export {EXPORT_PATH[cfg].name} is not for {cfg}")
    export_rows = exp["chunks"]
    n_exp = len(export_rows)
    print(f"[2] export {EXPORT_PATH[cfg].name}: {n_exp} chunks, model {exp['embedding_model']}")

    # -- 3. structural checks on the matrix ----------------------------
    if vectors.shape[0] != n_exp:
        raise SystemExit(f"HARD STOP: {vectors.shape[0]} vectors != {n_exp} exported chunks")
    if vectors.shape[1] != DIM:
        raise SystemExit(f"HARD STOP: dim {vectors.shape[1]} != {DIM}")
    if not np.issubdtype(vectors.dtype, np.floating):
        raise SystemExit(f"HARD STOP: dtype {vectors.dtype} not floating")
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    if not np.isfinite(vectors).all():
        raise SystemExit("HARD STOP: vectors contain NaN/Inf")
    norms = np.linalg.norm(vectors, axis=1)
    print(f"[3] finite: yes | L2 norm min/mean/max: "
          f"{norms.min():.4f}/{norms.mean():.4f}/{norms.max():.4f}")
    if not (0.99 <= norms.min() and norms.max() <= 1.01):
        raise SystemExit("HARD STOP: vectors are not unit-normalized (normalize_embeddings mismatch)")

    # -- 4. row -> chunk-id map, against THIS config's export only ------
    _set_chunking(cfg)
    docs, _ = _load_confluence_slice()
    all_sub = _chunk_corpus(docs)
    if len(all_sub) != n_exp:
        raise SystemExit(f"HARD STOP: re-chunk produced {len(all_sub)} != export {n_exp}; "
                         "production chunking no longer reproduces the export.")
    bad = 0
    for i, (sc, er) in enumerate(zip(all_sub, export_rows)):
        recon_id = stable_chunk_id(sc["source"], sc["chunk_index"])
        if (er["row"] != i or er["chunk_id"] != recon_id
                or er["source"] != sc["source"] or er["chunk_index"] != sc["chunk_index"]
                or er["text"] != sc["text"]):
            bad += 1
            if bad <= 3:
                print(f"    row {i}: export={er['chunk_id']}/{er['chunk_index']} "
                      f"recon={recon_id}/{sc['chunk_index']} text_match={er['text'] == sc['text']}")
    if bad:
        raise SystemExit(f"HARD STOP: {bad}/{n_exp} rows do not map deterministically "
                         f"(export vs re-chunk).")
    ids = [er["chunk_id"] for er in export_rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("HARD STOP: duplicate chunk_id in export")
    print(f"[4] all {n_exp} rows: export_id == stable_chunk_id(source,chunk_index), "
          f"text/source/chunk_index match, ids unique.  (mapped to {cfg} export ONLY)")

    # -- 5. build the isolated index via the production upsert path -----
    tvs.settings.indices_dir = str(idx_dir)
    _reset_state()
    import shutil
    if idx_dir.exists():
        shutil.rmtree(idx_dir)
    idx_dir.mkdir(parents=True, exist_ok=True)

    for i, sc in enumerate(all_sub):
        sc["id"] = ids[i]
        sc["vector"] = vectors[i]
    stored = tvs.upsert_chunks(all_sub)          # NO embed_texts / get_model
    _rebuild_bm25_from_payload()
    n_docs = len({p["source"] for p in tvs._payload_store.values()})
    print(f"[5] upsert_chunks: {stored} chunks / {n_docs} docs -> {idx_dir.name}")
    if stored != n_exp or n_docs != EXPECTED_DOCS:
        raise SystemExit(f"HARD STOP: stored {stored}/{n_docs}, expected {n_exp}/{EXPECTED_DOCS}")

    key = _manifest_key(docs)
    (idx_dir / "manifest.json").write_text(json.dumps({
        **key, "n_chunks": stored, "n_docs": n_docs,
        "embedding_source": "colab-t4-manual-import",
        "vector_file": npy.name, "vector_file_sha256": sha,
        "source_type": "document",
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }, indent=2), encoding="utf-8")

    ok = _integrity_check(before, "import")
    print("=" * 92)
    print(f"{cfg} IMPORT COMPLETE. Integrity: {'PASS' if ok else 'FAIL'}")
    print("=" * 92)
    if not ok:
        raise SystemExit("HARD STOP: a protected artifact changed during import.")
    if do_score:
        print()
        score()


# ---------------------------------------------------------------------------
# --build C1|C2 : embed + isolated index   (LOCAL embed path; gated at 2 h)
# ---------------------------------------------------------------------------

def build(cfg: str, force: bool) -> None:
    if cfg not in CONFIGS:
        raise SystemExit(f"unknown config {cfg!r}; expected one of {list(CONFIGS)}")
    idx_dir = INDEX_DIR[cfg]
    cs, ov = CONFIGS[cfg]

    live_dir = str(REPO_ROOT / settings.indices_dir)
    before = _integrity_snapshot(live_dir)

    print("=" * 92)
    print(f"PHASE 3 / STAGE 5 -- BUILD {cfg}  ({cs}/{ov} words)  ->  {idx_dir.name}")
    print("=" * 92)

    _set_chunking(cfg)
    tvs.settings.indices_dir = str(idx_dir)
    _reset_state()

    docs, _ = _load_confluence_slice()
    key = _manifest_key(docs)
    manifest_path = idx_dir / "manifest.json"

    if not force and (idx_dir / "main.tvim").exists() and manifest_path.exists():
        have = json.loads(manifest_path.read_text(encoding="utf-8"))
        mismatch = {k: (have.get(k), v) for k, v in key.items() if have.get(k) != v}
        if not mismatch:
            tvs.get_index()
            if len(tvs._payload_store) == have.get("n_chunks"):
                _rebuild_bm25_from_payload()
                print(f"REUSING {cfg} index: {have['n_chunks']} chunks, built {have.get('built_at')}")
                if not _integrity_check(before, "build/reuse"):
                    raise SystemExit("HARD STOP: a protected artifact changed.")
                return
            _reset_state()
        else:
            print(f"{cfg} manifest mismatch -> rebuild. {mismatch}")

    import shutil
    if idx_dir.exists():
        shutil.rmtree(idx_dir)
    idx_dir.mkdir(parents=True, exist_ok=True)

    all_sub = _chunk_corpus(docs)
    rep = _validate_chunks(cfg, docs, all_sub)
    if not _print_validation(rep):
        raise SystemExit("HARD STOP: validation failed for this config.")

    get_model()
    embed_texts(["warmup"])
    sample = [c["text"] for c in all_sub[:CALIBRATION_SAMPLE]]
    t0 = time.perf_counter()
    embed_texts(sample)
    per_chunk = (time.perf_counter() - t0) / len(sample)
    projected = per_chunk * len(all_sub)
    print(f"\n  calibrated {per_chunk * 1000:.1f} ms/chunk -> projected {projected / 60:.1f} min")
    if projected > EMBED_TIME_LIMIT_S:
        raise SystemExit(f"HARD STOP: projected {projected / 3600:.2f} h exceeds "
                         f"{EMBED_TIME_LIMIT_S / 3600:.1f} h gate. Not embedding.")

    t_embed = time.perf_counter()
    vectors = embed_texts([c["text"] for c in all_sub])
    embed_elapsed = time.perf_counter() - t_embed
    if len(vectors) != len(all_sub) or len(vectors[0]) != DIM:
        raise SystemExit(f"HARD STOP: {len(vectors)} vectors dim {len(vectors[0])} "
                         f"!= {len(all_sub)} dim {DIM}")

    for i, sc in enumerate(all_sub):
        sc["id"] = stable_chunk_id(sc["source"], sc["chunk_index"])
        sc["vector"] = vectors[i]

    stored = tvs.upsert_chunks(all_sub)
    _rebuild_bm25_from_payload()
    n_docs = len({p["source"] for p in tvs._payload_store.values()})

    manifest = {
        **key, "n_chunks": stored, "n_docs": n_docs,
        "embed_elapsed_s": round(embed_elapsed, 1),
        "source_type": "document",
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n{cfg} index built: {stored} chunks / {n_docs} docs, embed {embed_elapsed / 60:.1f} min")

    if stored != len(all_sub) or n_docs != EXPECTED_DOCS:
        raise SystemExit(f"HARD STOP: stored {stored}/{n_docs}, expected {len(all_sub)}/{EXPECTED_DOCS}")
    if not _integrity_check(before, "build"):
        raise SystemExit("HARD STOP: a protected artifact changed during build.")
    print(f"\n{cfg} ready. Run --score once every config is built.")


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------

def _retrieved_view(res: list[dict], gold_chunks: set[int]) -> list[dict]:
    return [
        {"doc_id": r["source"].split("/", 1)[-1], "chunk_index": r["chunk_index"],
         "is_gold": stable_chunk_id(r["source"], r["chunk_index"]) in gold_chunks}
        for r in res
    ]


def _metrics(retrieved: list[dict], gold_docs: set[str], rank: int | None) -> dict:
    return {
        "rank": rank,
        "hit@1": 1.0 if rank is not None and rank <= 1 else 0.0,
        "hit@5": 1.0 if rank is not None and rank <= 5 else 0.0,
        "hit@10": 1.0 if rank is not None and rank <= 10 else 0.0,
        "ndcg@10_legacy": legacy_first_rel_ndcg10(rank),
        "cov@1": coverage_at_k(retrieved, gold_docs, 1),
        "cov@5": coverage_at_k(retrieved, gold_docs, 5),
        "cov@10": coverage_at_k(retrieved, gold_docs, 10),
        "ndcg@10": ndcg_at_10_multi(retrieved, gold_docs),
        "mrr": (1.0 / rank) if rank is not None else 0.0,
    }


AGG_KEYS = ("cov@1", "cov@5", "cov@10", "ndcg@10", "mrr",
            "hit@1", "hit@5", "hit@10", "ndcg@10_legacy")


def _agg(recs: list[dict], cfg: str, mode: str) -> dict:
    n = len(recs)
    return {"n": n, **{k: round(sum(r[cfg][mode][k] for r in recs) / n, 4) for k in AGG_KEYS}}


def _load_cfg_index(cfg: str) -> None:
    """Load an experimental index + rebuild its BM25. C0 is never loaded here."""
    _set_chunking(cfg)
    tvs.settings.indices_dir = str(INDEX_DIR[cfg])
    _reset_state()
    tvs.get_index()
    if not tvs._payload_store:
        raise SystemExit(f"HARD STOP: {cfg} index at {INDEX_DIR[cfg]} is empty. Run --build {cfg}.")
    _rebuild_bm25_from_payload()


def score() -> None:
    live_dir = str(REPO_ROOT / settings.indices_dir)
    before = _integrity_snapshot(live_dir)

    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    fpq = {q["qid"]: q for q in frozen["per_query"]}
    diag = json.loads(DIAG_SET.read_text(encoding="utf-8"))
    diag_ids = [q["question_id"] for q in diag["questions"]]
    set_of = {q["question_id"]: q["set"] for q in diag["questions"]}
    type_of = {q["question_id"]: q["question_type"] for q in diag["questions"]}

    _, questions = _load_confluence_slice()
    qtext = {q["question_id"]: q for q in questions}

    recs: list[dict] = []
    for qid in diag_ids:
        gold_docs = set(fpq[qid]["gold_doc_ids"])
        recs.append({
            "qid": qid, "set": set_of[qid], "qtype": type_of[qid],
            "n_gold": len(gold_docs), "gold_docs": gold_docs,
            "question": qtext[qid]["question"],
            "C0": {}, "C1": {}, "C2": {},
        })

    # -- C0: straight from the frozen baseline ------------------------------
    for r in recs:
        pq = fpq[r["qid"]]
        for mode in ("vector", "bm25", "hybrid"):
            r["C0"][mode] = _metrics(pq["retrieved"][mode], r["gold_docs"], pq["ranks"][mode])

    # -- C1 / C2: fresh retrieval through the production interface ----------
    for cfg in ("C1", "C2"):
        _load_cfg_index(cfg)
        doc_to_chunks = {
            src.split("/", 1)[-1]: set(ids) for src, ids in tvs._source_to_ids.items()
        }
        for r in recs:
            gold_chunks: set[int] = set()
            for d in r["gold_docs"]:
                gold_chunks |= doc_to_chunks.get(d, set())
            if not gold_chunks:
                raise SystemExit(f"HARD STOP: {cfg} has no chunk for a gold doc of {r['qid']}")
            q = r["question"]
            vres = searcher.hybrid_search(q, top_k=TOP_K, use_bm25=False, allowlist=None)
            bres = searcher._bm25_search(q, TOP_K, None)
            hres = searcher.hybrid_search(q, top_k=TOP_K, allowlist=None)
            r[cfg]["vector"] = _metrics(_retrieved_view(vres, gold_chunks), r["gold_docs"],
                                       _first_gold_rank(vres, gold_chunks))
            r[cfg]["bm25"] = _metrics(_retrieved_view(bres, gold_chunks), r["gold_docs"],
                                     _first_gold_rank(bres, gold_chunks))
            r[cfg]["hybrid"] = _metrics(_retrieved_view(hres, gold_chunks), r["gold_docs"],
                                       _first_gold_rank(hres, gold_chunks))

    # -- aggregates -------------------------------------------------------
    groups = {
        "SEMANTIC (15)": [r for r in recs if r["qtype"] == "semantic"],
        "CONSTRAINED (4)": [r for r in recs if r["qtype"] == "constrained"],
        "CONFLICTING_INFO (4)": [r for r in recs if r["qtype"] == "conflicting_info"],
        "CONTROL (8)": [r for r in recs if r["set"] == "control"],
        "ALL DIAGNOSTIC (23)": recs,
    }
    modes = ("vector", "bm25", "hybrid")
    cfgs = ("C0", "C1", "C2")

    for gname, grp in groups.items():
        print("=" * 100)
        print(f"{gname}   (n={len(grp)})")
        print("-" * 100)
        print(f"{'cfg/mode':<14}{'Cov@1':<8}{'Cov@5':<8}{'Cov@10':<8}{'NDCG@10':<9}{'MRR':<8}"
              f"|| {'Hit@1':<8}{'Hit@5':<8}{'Hit@10':<8}{'L:NDCG@10':<10}")
        for mode in modes:
            for cfg in cfgs:
                a = _agg(grp, cfg, mode)
                print(f"{cfg + ':' + mode:<14}{a['cov@1']:<8.3f}{a['cov@5']:<8.3f}{a['cov@10']:<8.3f}"
                      f"{a['ndcg@10']:<9.3f}{a['mrr']:<8.3f}|| {a['hit@1']:<8.3f}{a['hit@5']:<8.3f}"
                      f"{a['hit@10']:<8.3f}{a['ndcg@10_legacy']:<10.3f}")
            print()

    # -- per-question first-gold rank + transitions ----------------------
    print("=" * 100)
    print("PER-QUESTION  first-gold rank  ('-' = MISS at top-10)   [v=vector b=bm25 h=hybrid]")
    print("-" * 100)
    hdr = f"{'qid':<10}{'set':<9}{'type':<17}"
    for cfg in cfgs:
        hdr += f"{cfg + '.v':<6}{cfg + '.b':<6}{cfg + '.h':<6}"
    print(hdr)

    def _rr(v):
        return "-" if v is None else str(v)

    transitions = {
        cfg: {mode: {"HIT->MISS": [], "MISS->HIT": [], "rank_changed": []}
              for mode in modes}
        for cfg in ("C1", "C2")
    }
    for r in recs:
        row = f"{r['qid']:<10}{r['set'][:8]:<9}{r['qtype'][:16]:<17}"
        for cfg in cfgs:
            for mode in modes:
                row += f"{_rr(r[cfg][mode]['rank']):<6}"
        print(row)
        for cfg in ("C1", "C2"):
            for mode in modes:
                b, x = r["C0"][mode]["rank"], r[cfg][mode]["rank"]
                if b is not None and x is None:
                    transitions[cfg][mode]["HIT->MISS"].append(r["qid"])
                elif b is None and x is not None:
                    transitions[cfg][mode]["MISS->HIT"].append(r["qid"])
                elif b != x:
                    transitions[cfg][mode]["rank_changed"].append(f"{r['qid']}:{b}->{x}")

    print("\n" + "=" * 100)
    print("TRANSITIONS vs C0")
    print("-" * 100)
    for cfg in ("C1", "C2"):
        for mode in modes:
            t = transitions[cfg][mode]
            print(f"  {cfg} {mode:<7}: HIT->MISS {t['HIT->MISS'] or '[]'}   "
                  f"MISS->HIT {t['MISS->HIT'] or '[]'}")
            if t["rank_changed"]:
                print(f"           rank changed (still hit): {t['rank_changed']}")

    # -- semantic all-mode miss reduction -------------------------------
    print("\n" + "=" * 100)
    print("SEMANTIC all-mode MISS  (question missed by vector AND bm25 AND hybrid at top-10)")
    print("-" * 100)
    for cfg in cfgs:
        hard = [r["qid"] for r in groups["SEMANTIC (15)"]
                if all(r[cfg][m]["rank"] is None for m in modes)]
        print(f"  {cfg}: {len(hard)}/15   {hard}")

    after_ok = _integrity_check(before, "score")

    print("\n" + "=" * 100)
    print(f"INTEGRITY: {'PASS' if after_ok else 'FAIL'}")
    print("=" * 100)

    OUT.write_text(json.dumps({
        "experiment": "chunk-size diagnostic: C0 512/64 (frozen) vs C1 256/32 vs C2 1024/128",
        "embedding_model": MODEL,
        "one_variable": "chunk_size / chunk_overlap",
        "held_constant": {
            "corpus": "5,189-doc Confluence slice", "embedding_model": MODEL,
            "top_k": TOP_K, "rrf_k": 60, "candidate_pool_per_arm": TOP_K * 2,
            "filed_answer_boost": settings.filed_answer_boost,
            "authoritative_source_boost": settings.authoritative_source_boost,
            "chunk_source_type": "document", "allowlist": None,
            "retrieval_fns": "app.retrieval.searcher (unmodified)",
        },
        "configs": {"C0": [512, 64], "C1": list(CONFIGS["C1"]), "C2": list(CONFIGS["C2"])},
        "aggregates": {
            g: {f"{cfg}:{mode}": _agg(grp, cfg, mode) for mode in modes for cfg in cfgs}
            for g, grp in groups.items()
        },
        "transitions_vs_C0": transitions,
        "semantic_all_mode_miss": {
            cfg: [r["qid"] for r in groups["SEMANTIC (15)"]
                  if all(r[cfg][m]["rank"] is None for m in modes)]
            for cfg in cfgs
        },
        "per_question": [
            {"qid": r["qid"], "set": r["set"], "qtype": r["qtype"], "n_gold": r["n_gold"],
             "gold_docs": sorted(r["gold_docs"]),
             **{cfg: {m: r[cfg][m] for m in modes} for cfg in cfgs}}
            for r in recs
        ],
        "integrity_ok": after_ok,
    }, indent=2), encoding="utf-8")
    print(f"\nresults saved: {OUT.name}")
    if not after_ok:
        raise SystemExit("HARD STOP: a protected artifact changed during scoring.")


# ---------------------------------------------------------------------------

def main() -> None:
    argv = sys.argv[1:]
    if "--plan" in argv:
        plan()
    elif "--export" in argv:
        export()
    elif "--import-vectors" in argv:
        i = argv.index("--import-vectors")
        if i + 2 >= len(argv):
            raise SystemExit("usage: --import-vectors C1|C2 <path.npy> [--score]")
        import_vectors(argv[i + 1], argv[i + 2], do_score="--score" in argv)
    elif "--build" in argv:
        i = argv.index("--build")
        if i + 1 >= len(argv):
            raise SystemExit("usage: --build C1|C2 [--rebuild]")
        build(argv[i + 1], force="--rebuild" in argv)
    elif "--score" in argv:
        score()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
