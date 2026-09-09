"""
PHASE 3 / STAGE 4 -- controlled BGE-base vs BGE-large diagnostic experiment.

ONE substantive variable changed:  BAAI/bge-base-en-v1.5  ->  BAAI/bge-large-en-v1.5
Everything else (corpus, chunking, top_k, RRF k, candidate pool, boosts,
allowlist=None, production retrieval functions) is held identical.

Isolation (HARD):
  * settings.indices_dir  -> benchmarks/rag_bench_index_bgelarge/   (NEW, separate)
  * benchmarks/rag_bench_index/   (bge-base bench index)  -- NEVER written
  * indices/                      (live)                  -- NEVER written; hashed before+after
  * scripts/rag_bench_results_baseline_v1_confluence.json -- READ-ONLY; hashed before+after

BM25:
  embedding-independent. The bge-large hybrid arm runs _bm25_search against the
  re-derived corpus (identical chunk text -> identical BM25), and a sanity check
  proves equality vs the frozen bge-base BM25 results. BM25-only ranks for the
  diagnostic set are REUSED verbatim from the frozen baseline -- not rerun.

Scope:
  Only the 23 frozen diagnostic questions (scripts/diagnostic_set.json).
  NOT the 114-question benchmark. No other models. No other source types.

Embedding-time gate:
  Calibrate on a sample, project full-corpus time. If projection exceeds
  EMBED_LIMIT_S (2 h, matching benchmark_enterprise_rag_recall.EMBED_TIME_LIMIT_S)
  -> STOP before launching the full embed and report the calibration.

Run:
    PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 venv/Scripts/python.exe scripts/bench_bgelarge_diagnostic.py
    # add --score once the bge-large index is built to run the 23-q comparison
"""
from __future__ import annotations

import json
import math
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

# import-time side effects we WANT: WARNING-only logging + the STAGE 1 BM25 cache
import benchmark_enterprise_rag_recall as bench
from benchmark_enterprise_rag_recall import (
    _load_confluence_slice, _dir_hash, _manifest_key, _reset_state,
    _first_gold_rank, _rebuild_bm25_from_payload, SOURCE_TYPE,
)
from rag_bench_corrected_metrics import (
    coverage_at_k, ndcg_at_10_multi, legacy_first_rel_ndcg10,
)

import app.db.turbovec_store as tvs
import app.retrieval.searcher as searcher
from app.config import settings
from app.ingestion.chunker import chunk_text
from app.ingestion.embedder import embed_texts, get_model
from app.ingestion.file_connector import stable_chunk_id

MODEL_BASE = "BAAI/bge-base-en-v1.5"
MODEL_LARGE = "BAAI/bge-large-en-v1.5"
DIM_LARGE = 1024

# externally-verified SHA-256 of the Colab-encoded passage matrix (STEP C)
EXPECTED_VECTOR_SHA256 = "587928f062eb8ecfa90741c13d79e250c9f49d31b29b2109c4648446c9eddb9b"

LARGE_INDEX_DIR = REPO_ROOT / "benchmarks" / "rag_bench_index_bgelarge"
LARGE_MANIFEST = LARGE_INDEX_DIR / "manifest.json"
BASE_INDEX_DIR = REPO_ROOT / "benchmarks" / "rag_bench_index"
BASE_PAYLOAD = BASE_INDEX_DIR / "payload.json"
FROZEN = REPO_ROOT / "scripts" / "rag_bench_results_baseline_v1_confluence.json"
DIAG_SET = REPO_ROOT / "scripts" / "diagnostic_set.json"
OUT = REPO_ROOT / "scripts" / "bgelarge_diagnostic_results.json"
COLAB_EXPORT = REPO_ROOT / "scripts" / "bgelarge_colab_export.json"

TOP_K = 10
KS = (1, 5, 10)
EMBED_LIMIT_S = bench.EMBED_TIME_LIMIT_S          # 2 h
CALIBRATION_SAMPLE = bench.CALIBRATION_SAMPLE     # 200
EXPECTED_DOCS = bench.EXPECTED_DOCS               # 5189
EXPECTED_CHUNKS = bench.EXPECTED_CHUNKS           # 16722


# ---------------------------------------------------------------------------
# corpus (re-derived, identical to the bge-base build in bench._build)
# ---------------------------------------------------------------------------

def _chunk_corpus(docs: list[dict]) -> list[dict]:
    all_sub: list[dict] = []
    for d in docs:
        source = f"enterprise_rag_bench/{d['doc_id']}"
        content = f"{d['title']}\n\n{d['content']}"
        for sc in chunk_text(content, source):
            sc["source_type"] = "document"     # avoid authoritative/answer boosts (same as bge-base)
            sc["file_type"] = SOURCE_TYPE
            all_sub.append(sc)
    return all_sub


def export_chunks() -> None:
    """STEP A: export the 16,722 Confluence chunk texts for offline (Colab) encoding.

    No embedding, no model, no index writes. Chunking is embedding-independent, so
    the same chunk_text() calls in the same doc order + the same stable_chunk_id()
    reproduce the exact texts/ids/order of the bge-base build.
    """
    docs, _ = _load_confluence_slice()
    all_sub = _chunk_corpus(docs)          # same order as bench._build
    print(f"reconstructed chunks: {len(all_sub)}  (expected {EXPECTED_CHUNKS})")
    if len(all_sub) != EXPECTED_CHUNKS:
        raise SystemExit(f"STOP: got {len(all_sub)} chunks, expected {EXPECTED_CHUNKS}")

    export = [
        {"chunk_id": stable_chunk_id(sc["source"], sc["chunk_index"]), "text": sc["text"]}
        for sc in all_sub
    ]

    # -- spot-check ids + text against the frozen bge-base payload store --------
    base = json.loads(BASE_PAYLOAD.read_text(encoding="utf-8"))["payload_store"]
    idx = {0, 1, 42, 5000, 9999, len(all_sub) // 2, len(all_sub) - 1}
    print("spot-check vs benchmarks/rag_bench_index/payload.json:")
    bad = 0
    for i in sorted(idx):
        sc = all_sub[i]
        cid = stable_chunk_id(sc["source"], sc["chunk_index"])
        p = base.get(str(cid))
        ok = (p is not None and p["text"] == sc["text"]
              and p["source"] == sc["source"] and p["chunk_index"] == sc["chunk_index"])
        bad += not ok
        where = "OK" if ok else ("id absent from payload" if p is None else "FIELD MISMATCH")
        print(f"  chunk[{i:>6}]  id={cid}  src={sc['source'].split('/')[-1][:20]}  "
              f"chunk_index={sc['chunk_index']}  -> {where}")
    if bad:
        raise SystemExit(f"STOP: {bad} spot-check mismatch(es); reconstruction is NOT identical "
                         "to the bge-base build.")

    # id collision guard (stable_chunk_id is mod 2**63)
    ids = [e["chunk_id"] for e in export]
    if len(set(ids)) != len(ids):
        raise SystemExit("STOP: duplicate chunk_id in export.")

    COLAB_EXPORT.write_text(
        json.dumps(export, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    size = COLAB_EXPORT.stat().st_size
    print(f"\nwrote {COLAB_EXPORT.name}")
    print(f"  chunks:    {len(export)}")
    print(f"  file size: {size:,} bytes  ({size / 1024 / 1024:.1f} MiB)")
    print(f"  order:     bge-base build order (docs as returned by _load_confluence_slice, "
          f"then chunk_index ascending)")
    print(f"  schema:    [{{'chunk_id': int, 'text': str}}]  (no prefix applied — see prefix note)")


def _calibrate(sample_texts: list[str], n_total: int) -> float:
    get_model()
    embed_texts(["warmup"])
    t0 = time.perf_counter()
    embed_texts(sample_texts)
    per_chunk = (time.perf_counter() - t0) / len(sample_texts)
    projected = per_chunk * n_total
    print(f"  calibration sample:   {len(sample_texts)} chunks")
    print(f"  measured:             {per_chunk * 1000:.1f} ms/chunk  (batch_size=32, CPU)")
    print(f"  full corpus:          {n_total} chunks")
    print(f"  projected embed time: {projected / 60:.1f} min  ({projected / 3600:.2f} h)")
    print(f"  gate:                 {EMBED_LIMIT_S / 3600:.1f} h")
    return projected


# ---------------------------------------------------------------------------
# build the isolated bge-large index
# ---------------------------------------------------------------------------

def build_large_index(force: bool) -> dict:
    docs, _ = _load_confluence_slice()
    key = _manifest_key(docs)   # embedding_model/dim now reflect bge-large (settings already switched)

    # reuse a matching prior build?
    if not force and (LARGE_INDEX_DIR / "main.tvim").exists() and LARGE_MANIFEST.exists():
        have = json.loads(LARGE_MANIFEST.read_text(encoding="utf-8"))
        mismatch = {k: (have.get(k), v) for k, v in key.items() if have.get(k) != v}
        if not mismatch:
            tvs.get_index()
            if len(tvs._payload_store) == have.get("n_chunks"):
                _rebuild_bm25_from_payload()
                print(f"REUSING bge-large index ({have['n_chunks']} chunks, "
                      f"built {have.get('built_at')}, embed {have.get('embed_elapsed_s')}s)")
                return {"reused": True, **have}
            _reset_state()
        else:
            print(f"bge-large manifest mismatch -> rebuild. {mismatch}")

    # fresh build
    _reset_state()
    import shutil
    if LARGE_INDEX_DIR.exists():
        shutil.rmtree(LARGE_INDEX_DIR)
    LARGE_INDEX_DIR.mkdir(parents=True, exist_ok=True)

    all_sub = _chunk_corpus(docs)
    if len(all_sub) != EXPECTED_CHUNKS:
        raise SystemExit(f"STOP: re-chunk produced {len(all_sub)} chunks, expected {EXPECTED_CHUNKS} "
                         "-- chunking is not identical to the bge-base build.")
    print(f"corpus re-chunked: {len(docs)} docs -> {len(all_sub)} chunks (matches bge-base)")

    print("\n-- EMBEDDING-TIME GATE --------------------------------------------------")
    projected = _calibrate([c["text"] for c in all_sub[:CALIBRATION_SAMPLE]], len(all_sub))
    if projected > EMBED_LIMIT_S:
        print("\n" + "=" * 92)
        print(f"HARD STOP: projected bge-large embed time {projected / 3600:.2f} h "
              f"exceeds the {EMBED_LIMIT_S / 3600:.1f} h gate.")
        print("Full-corpus embedding NOT launched. Reporting calibration only.")
        print("=" * 92)
        raise SystemExit(2)
    print("  -> within gate, proceeding to full embed\n")

    t0 = time.perf_counter()
    vectors = embed_texts([c["text"] for c in all_sub])
    embed_elapsed = time.perf_counter() - t0
    if len(vectors) != len(all_sub) or len(vectors[0]) != DIM_LARGE:
        raise SystemExit(f"STOP: got {len(vectors)} vectors dim {len(vectors[0])}, "
                         f"expected {len(all_sub)} dim {DIM_LARGE}")

    for i, sc in enumerate(all_sub):
        sc["id"] = stable_chunk_id(sc["source"], sc["chunk_index"])
        sc["vector"] = vectors[i]

    stored = tvs.upsert_chunks(all_sub)
    _rebuild_bm25_from_payload()

    manifest = {**key, "n_chunks": stored, "embed_elapsed_s": round(embed_elapsed, 1),
                "built_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    LARGE_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nbge-large index built: {stored} chunks, embed {embed_elapsed / 60:.1f} min")
    return {"reused": False, **manifest}


# ---------------------------------------------------------------------------
# STEP C: import Colab-encoded bge-large vectors, build the isolated index
# ---------------------------------------------------------------------------

def import_vectors(npy_path: str, do_score: bool) -> None:
    npy = Path(npy_path)
    print("=" * 92)
    print("PHASE 3 / STAGE 4 -- STEP C: import Colab-encoded bge-large vectors")
    print("=" * 92)

    # -- 1. LOAD + VALIDATE IMPORT ARTIFACTS --------------------------------
    export = json.loads(COLAB_EXPORT.read_text(encoding="utf-8"))
    print(f"[1] export:  {COLAB_EXPORT.name}  ({len(export)} entries)")

    raw = npy.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    print(f"[1] vectors: {npy}  ({len(raw):,} bytes)")
    print(f"[1] imported .npy SHA-256: {sha}")
    print(f"[1] expected      SHA-256: {EXPECTED_VECTOR_SHA256}")
    if sha != EXPECTED_VECTOR_SHA256:
        raise SystemExit("HARD STOP: imported vector SHA-256 does not match the verified hash.")
    try:
        vectors = np.load(npy)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"HARD STOP: cannot load .npy: {type(e).__name__}: {e}")
    print(f"[1] shape={vectors.shape}  dtype={vectors.dtype}")
    if vectors.shape[0] != len(export):
        raise SystemExit(f"HARD STOP: vectors.shape[0]={vectors.shape[0]} != len(export)={len(export)}")
    if vectors.shape[1] != DIM_LARGE:
        raise SystemExit(f"HARD STOP: vectors.shape[1]={vectors.shape[1]} != {DIM_LARGE}")
    if not np.issubdtype(vectors.dtype, np.floating):
        raise SystemExit(f"HARD STOP: dtype {vectors.dtype} is not float-compatible")
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    if not np.isfinite(vectors).all():
        raise SystemExit("HARD STOP: vectors contain NaN or Inf")
    norms = np.linalg.norm(vectors, axis=1)
    print(f"[1] finite: yes | L2 norm min/mean/max: {norms.min():.4f}/{norms.mean():.4f}/{norms.max():.4f}")

    # -- 2. VERIFY EXPORT ORDER + CHUNK IDS --------------------------------
    if len(export) != EXPECTED_CHUNKS:
        raise SystemExit(f"HARD STOP: export has {len(export)} entries, expected {EXPECTED_CHUNKS}")
    for i, e in enumerate(export):
        if "chunk_id" not in e or "text" not in e:
            raise SystemExit(f"HARD STOP: export[{i}] missing chunk_id/text")
    export_ids = [int(e["chunk_id"]) for e in export]
    if len(set(export_ids)) != len(export_ids):
        raise SystemExit("HARD STOP: duplicate chunk_id in export")
    print(f"[2] {len(export_ids)} entries, all have chunk_id+text, all chunk_ids unique. Vectors NOT reordered.")

    # -- 3. FULL CHUNK-ID ALIGNMENT (primary 1:1 correctness gate) --------
    docs, _ = _load_confluence_slice()
    all_sub = _chunk_corpus(docs)                    # same order as the bge-base build
    if len(all_sub) != EXPECTED_CHUNKS:
        raise SystemExit(f"HARD STOP: re-chunk produced {len(all_sub)} chunks, expected {EXPECTED_CHUNKS}")
    recon_ids = [stable_chunk_id(sc["source"], sc["chunk_index"]) for sc in all_sub]
    # row i of vectors  <->  export[i]  <->  all_sub[i]  (deterministic map)
    for i in range(EXPECTED_CHUNKS):
        if recon_ids[i] != export_ids[i] or all_sub[i]["text"] != export[i]["text"]:
            raise SystemExit(f"HARD STOP: row {i} does not map deterministically "
                             f"(recon_id={recon_ids[i]} export_id={export_ids[i]}, "
                             f"text_match={all_sub[i]['text'] == export[i]['text']})")
    print(f"[3] row->chunk map: all {EXPECTED_CHUNKS} rows map export_id == stable_chunk_id(source,idx) and text matches")

    base_payload = json.loads(BASE_PAYLOAD.read_text(encoding="utf-8"))["payload_store"]
    base_ids = {int(k) for k in base_payload}
    imp_ids = set(export_ids)
    missing = base_ids - imp_ids
    extra = imp_ids - base_ids
    print(f"[3] bge-base payload_store ids: {len(base_ids)} | imported ids: {len(imp_ids)} "
          f"| missing: {len(missing)} | extra: {len(extra)}")
    if missing or extra or len(imp_ids) != len(export_ids):
        raise SystemExit("HARD STOP: chunk-id sets are not exactly identical")
    fld_bad = 0
    for i, sc in enumerate(all_sub):
        p = base_payload[str(export_ids[i])]
        if not (p["text"] == sc["text"] and p["source"] == sc["source"]
                and p["chunk_index"] == sc["chunk_index"]):
            fld_bad += 1
    if fld_bad:
        raise SystemExit(f"HARD STOP: {fld_bad} entries where text/source/chunk_index != frozen bge-base payload")
    print(f"[3] text/source/chunk_index of all {EXPECTED_CHUNKS} entries match the frozen bge-base payload. "
          "1:1 ALIGNMENT OK.")

    # -- 4. BUILD ONLY THE ISOLATED BGE-LARGE INDEX -----------------------
    live_dir = str(REPO_ROOT / settings.indices_dir)
    hashes = {
        "_live_dir": live_dir,
        "live_before": _dir_hash(live_dir),
        "base_idx_before": _dir_hash(str(BASE_INDEX_DIR)),
        "frozen_before": hashlib.sha256(FROZEN.read_bytes()).hexdigest(),
    }
    print(f"[4] live indices/ hash (before): {hashes['live_before']}")

    tvs.EMBEDDING_DIMS[MODEL_LARGE] = DIM_LARGE
    tvs.settings.indices_dir = str(LARGE_INDEX_DIR)
    tvs.settings.embedding_model = MODEL_LARGE
    settings.embedding_model = MODEL_LARGE
    _reset_state()

    import shutil
    if LARGE_INDEX_DIR.exists():
        shutil.rmtree(LARGE_INDEX_DIR)
    LARGE_INDEX_DIR.mkdir(parents=True, exist_ok=True)

    for i, sc in enumerate(all_sub):
        sc["id"] = export_ids[i]
        sc["vector"] = vectors[i]
    stored = tvs.upsert_chunks(all_sub)          # NO embed_texts / get_model anywhere
    _rebuild_bm25_from_payload()
    n_docs = len({p["source"] for p in tvs._payload_store.values()})
    print(f"[4] upsert_chunks: {stored} chunks / {n_docs} docs into {LARGE_INDEX_DIR.name}")

    key = _manifest_key(docs)
    manifest = {
        **key,
        "embedding_source": "colab-t4-manual-import",
        "vector_file": npy.name,
        "vector_file_sha256": sha,
        "n_docs": n_docs,
        "n_chunks": stored,
        "source_type": SOURCE_TYPE,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    LARGE_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[4] manifest written: {LARGE_MANIFEST}")

    # -- 5. ISOLATION CHECK ---------------------------------------------
    live_after = _dir_hash(live_dir)
    base_after = _dir_hash(str(BASE_INDEX_DIR))
    frozen_after = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
    live_ok = live_after == hashes["live_before"]
    base_ok = base_after == hashes["base_idx_before"]
    frozen_ok = frozen_after == hashes["frozen_before"]
    print("[5] ISOLATION:")
    print(f"      live indices/            {'UNCHANGED' if live_ok else 'CHANGED !!!'}  ({live_after})")
    print(f"      benchmarks/rag_bench_index/  {'UNCHANGED' if base_ok else 'CHANGED !!!'}")
    print(f"      frozen baseline json     {'UNCHANGED' if frozen_ok else 'CHANGED !!!'}")
    print(f"      app/ files               not written by this script (in-process settings only)")
    if not (live_ok and base_ok and frozen_ok):
        raise SystemExit("HARD STOP: an artifact that must not change, changed.")
    if stored != EXPECTED_CHUNKS or n_docs != EXPECTED_DOCS:
        raise SystemExit(f"HARD STOP: stored {stored}/{n_docs}, expected {EXPECTED_CHUNKS}/{EXPECTED_DOCS}")
    print("[5] ISOLATION: PASS")

    if not do_score:
        print("\n" + "=" * 92)
        print("STEPS 1-5 COMPLETE. Isolated bge-large index built from imported vectors.")
        print("STOP before STEP 6: bge-large vector/hybrid retrieval must encode the 23 query")
        print("strings with the local bge-large model (searcher.hybrid_search -> embed_query ->")
        print("get_model). That is a model-loading path; not doing it without explicit go-ahead.")
        print("Re-run with --score once query-side encoding is approved (or supply query vectors).")
        print("=" * 92)
        return

    print()
    score(manifest, hashes)


# ---------------------------------------------------------------------------
# scoring the 23-question diagnostic set
# ---------------------------------------------------------------------------

def _retrieved_view(res: list[dict], gold_chunks: set[int]) -> list[dict]:
    return [
        {"doc_id": r["source"].split("/", 1)[-1], "chunk_index": r["chunk_index"],
         "score": r.get("rrf_score", r.get("score")),
         "is_gold": stable_chunk_id(r["source"], r["chunk_index"]) in gold_chunks}
        for r in res
    ]


def _metrics(retrieved: list[dict], gold_docs: set[str], rank: int | None) -> dict:
    return {
        "rank": rank,
        # legacy / lenient (first gold CHUNK rank <= k) -- same definition as the frozen baseline
        "hit@1": 1.0 if rank is not None and rank <= 1 else 0.0,
        "hit@5": 1.0 if rank is not None and rank <= 5 else 0.0,
        "hit@10": 1.0 if rank is not None and rank <= 10 else 0.0,
        "ndcg@10_legacy": legacy_first_rel_ndcg10(rank),
        # corrected / primary (Stage 2): doc-level dedup
        "cov@1": coverage_at_k(retrieved, gold_docs, 1),
        "cov@5": coverage_at_k(retrieved, gold_docs, 5),
        "cov@10": coverage_at_k(retrieved, gold_docs, 10),
        "ndcg@10": ndcg_at_10_multi(retrieved, gold_docs),
        "mrr": (1.0 / rank) if rank is not None else 0.0,
    }


def _agg(recs: list[dict], model: str, mode: str) -> dict:
    n = len(recs)
    keys = ("cov@1", "cov@5", "cov@10", "ndcg@10", "mrr",
            "hit@1", "hit@5", "hit@10", "ndcg@10_legacy")
    return {"n": n, **{k: round(sum(r[model][mode][k] for r in recs) / n, 4) for k in keys}}


def score(manifest: dict, hashes: dict) -> None:
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    pq = {q["qid"]: q for q in frozen["per_query"]}
    diag = json.loads(DIAG_SET.read_text(encoding="utf-8"))
    diag_ids = [q["question_id"] for q in diag["questions"]]
    set_of = {q["question_id"]: q["set"] for q in diag["questions"]}

    docs_all, questions = _load_confluence_slice()
    qtext = {q["question_id"]: q for q in questions}

    # gold doc -> chunk ids, from the bge-large payload store (chunk ids are
    # stable_chunk_id(source, idx) -> identical to bge-base regardless of model)
    doc_to_chunks: dict[str, set[int]] = {}
    for d in docs_all:
        ids = tvs._source_to_ids.get(f"enterprise_rag_bench/{d['doc_id']}", set())
        if ids:
            doc_to_chunks[d["doc_id"]] = set(ids)

    # -- BM25 identity sanity: bge-large corpus vs frozen bge-base BM25 --------
    print("=" * 92)
    print("BM25 IDENTITY CHECK  (bge-large corpus _bm25_search  vs  frozen bge-base retrieved[bm25])")
    print("-" * 92)
    bm25_ok = True
    for qid in diag_ids[:5]:
        q = qtext[qid]
        res = searcher._bm25_search(q["question"], top_k=TOP_K, allowlist=None)
        now = [(r["source"].split("/", 1)[-1], r["chunk_index"], round(float(r["score"]), 4)) for r in res]
        frz = [(r["doc_id"], r["chunk_index"], round(float(r["score"]), 4)) for r in pq[qid]["retrieved"]["bm25"]]
        same = now == frz
        bm25_ok &= same
        print(f"  {qid}: {'MATCH' if same else 'DIFFER'}  ({len(now)} results)")
    if not bm25_ok:
        raise SystemExit("STOP: bge-large corpus BM25 != frozen bge-base BM25; corpus text not identical.")
    print("  -> BM25 is embedding-independent here; reusing frozen bge-base BM25 for the diagnostic set.\n")

    # -- per-question scoring -------------------------------------------------
    recs = []
    for qid in diag_ids:
        q = qtext[qid]
        gold_doc_ids = [d for d in list(q["expected_doc_ids"]) if d in doc_to_chunks]
        gold_docs = set(gold_doc_ids)
        gold_chunks: set[int] = set()
        for d in gold_doc_ids:
            gold_chunks |= doc_to_chunks[d]

        rec: dict = {"qid": qid, "qtype": q["question_type"], "set": set_of[qid],
                     "n_gold": len(gold_doc_ids), "base": {}, "large": {}}

        # bge-base: straight from frozen baseline (vector, bm25, hybrid)
        for mode in ("vector", "bm25", "hybrid"):
            retr = pq[qid]["retrieved"][mode]
            rank = pq[qid]["ranks"][mode]
            rec["base"][mode] = _metrics(retr, gold_docs, rank)

        # bge-large: vector + hybrid fresh; bm25 REUSED from frozen bge-base
        vres = searcher.hybrid_search(q["question"], top_k=TOP_K, use_bm25=False, allowlist=None)
        hres = searcher.hybrid_search(q["question"], top_k=TOP_K, allowlist=None)
        v_view = _retrieved_view(vres, gold_chunks)
        h_view = _retrieved_view(hres, gold_chunks)
        rec["large"]["vector"] = _metrics(v_view, gold_docs, _first_gold_rank(vres, gold_chunks))
        rec["large"]["hybrid"] = _metrics(h_view, gold_docs, _first_gold_rank(hres, gold_chunks))
        rec["large"]["bm25"] = dict(rec["base"]["bm25"])   # reused verbatim
        recs.append(rec)

    # -- aggregates: SEMANTIC FAILURE SET / CONTROL SET / ALL ----------------
    groups = {
        "SEMANTIC FAILURE SET": [r for r in recs if r["set"] == "semantic_failure"],
        "CONTROL SET": [r for r in recs if r["set"] == "control"],
        "ALL DIAGNOSTIC (23)": recs,
    }
    modes = ("vector", "bm25", "hybrid")

    for gname, grp in groups.items():
        print("=" * 92)
        print(f"{gname}   (n={len(grp)})")
        print("-" * 92)
        print(f"{'model/mode':<16}{'Cov@1':<8}{'Cov@5':<8}{'Cov@10':<8}{'NDCG@10':<9}{'MRR':<8}"
              f"|| {'L:Hit@1':<9}{'L:Hit@5':<9}{'L:Hit@10':<10}{'L:NDCG@10':<10}")
        for mode in modes:
            for model in ("base", "large"):
                a = _agg(grp, model, mode)
                tag = f"{model}:{mode}"
                print(f"{tag:<16}{a['cov@1']:<8.3f}{a['cov@5']:<8.3f}{a['cov@10']:<8.3f}"
                      f"{a['ndcg@10']:<9.3f}{a['mrr']:<8.3f}"
                      f"|| {a['hit@1']:<9.3f}{a['hit@5']:<9.3f}{a['hit@10']:<10.3f}{a['ndcg@10_legacy']:<10.3f}")
            print()
        # raw counts
        for mode in ("vector", "hybrid"):
            b = sum(1 for r in grp if r["base"][mode]["rank"] is not None and r["base"][mode]["rank"] <= 10)
            l = sum(1 for r in grp if r["large"][mode]["rank"] is not None and r["large"][mode]["rank"] <= 10)
            print(f"  raw Hit@10 {mode:<7}: base {b}/{len(grp)}  ->  large {l}/{len(grp)}")
        print()

    # -- per-question comparison table (first-gold-chunk rank) --------------
    print("=" * 92)
    print("PER-QUESTION  (rank = 1-based rank of first retrieved chunk in a gold doc; '-' = MISS)")
    print("-" * 92)
    print(f"{'qid':<10}{'set':<9}{'type':<18}"
          f"{'b.vec':<7}{'l.vec':<7}{'b.hyb':<7}{'l.hyb':<7}{'result(hybrid)'}")

    def _rr(v):
        return "-" if v is None else str(v)

    def _verdict(b, l):
        if b is None and l is None:
            return "SAME (both miss)"
        if b is None and l is not None:
            return "MISS -> HIT"
        if b is not None and l is None:
            return "HIT -> MISS"
        if l < b:
            return "BETTER"
        if l > b:
            return "WORSE"
        return "SAME"

    counts = {"BETTER": 0, "WORSE": 0, "SAME": 0, "SAME (both miss)": 0,
              "MISS -> HIT": 0, "HIT -> MISS": 0}
    for r in recs:
        bv, lv = r["base"]["vector"]["rank"], r["large"]["vector"]["rank"]
        bh, lh = r["base"]["hybrid"]["rank"], r["large"]["hybrid"]["rank"]
        verdict = _verdict(bh, lh)
        counts[verdict] += 1
        print(f"{r['qid']:<10}{r['set'][:8]:<9}{r['qtype'][:17]:<18}"
              f"{_rr(bv):<7}{_rr(lv):<7}{_rr(bh):<7}{_rr(lh):<7}{verdict}")
    print("-" * 92)
    print("hybrid verdict counts:", {k: v for k, v in counts.items() if v})

    # vector verdicts too
    vcounts = {"BETTER": 0, "WORSE": 0, "SAME": 0, "SAME (both miss)": 0,
               "MISS -> HIT": 0, "HIT -> MISS": 0}
    for r in recs:
        vcounts[_verdict(r["base"]["vector"]["rank"], r["large"]["vector"]["rank"])] += 1
    print("vector verdict counts:", {k: v for k, v in vcounts.items() if v})

    # -- control-set regression ------------------------------------------------
    print("\n" + "=" * 92)
    print("CONTROL-SET REGRESSION")
    print("-" * 92)
    ctl = groups["CONTROL SET"]
    for mode in ("vector", "hybrid"):
        for k in ("hit@1", "hit@10"):
            b = sum(r["base"][mode][k] for r in ctl)
            l = sum(r["large"][mode][k] for r in ctl)
            flag = "  <-- REGRESSION" if l < b else ("  (gain)" if l > b else "")
            print(f"  control {mode:<7} {k:<7}: base {b:.0f}/{len(ctl)}  ->  large {l:.0f}/{len(ctl)}{flag}")

    # -- semantic raw summary lines -----------------------------------------
    print("\n" + "=" * 92)
    print("SEMANTIC FAILURE SET -- raw hit counts (of 15)")
    print("-" * 92)
    sem = groups["SEMANTIC FAILURE SET"]
    for mode in ("vector", "bm25", "hybrid"):
        for k in ("hit@1", "hit@5", "hit@10"):
            b = sum(r["base"][mode][k] for r in sem)
            l = sum(r["large"][mode][k] for r in sem)
            note = " (bm25 reused, unchanged)" if mode == "bm25" else ""
            print(f"  semantic {mode:<7} {k:<7}: {b:.0f}/15  ->  {l:.0f}/15{note}")

    # -- integrity -----------------------------------------------------------
    import hashlib
    hashes["live_after"] = _dir_hash(hashes["_live_dir"])
    hashes["base_idx_after"] = _dir_hash(str(BASE_INDEX_DIR))
    hashes["frozen_after"] = hashlib.sha256(FROZEN.read_bytes()).hexdigest()

    print("\n" + "=" * 92)
    print("INTEGRITY")
    print("-" * 92)
    print(f"  live indices/ hash   before {hashes['live_before']}")
    print(f"                       after  {hashes['live_after']}   "
          f"{'UNCHANGED' if hashes['live_before'] == hashes['live_after'] else 'CHANGED !!!'}")
    print(f"  bge-base bench idx   before {hashes['base_idx_before']}")
    print(f"                       after  {hashes['base_idx_after']}   "
          f"{'UNCHANGED' if hashes['base_idx_before'] == hashes['base_idx_after'] else 'CHANGED !!!'}")
    print(f"  frozen baseline json before {hashes['frozen_before']}")
    print(f"                       after  {hashes['frozen_after']}   "
          f"{'UNCHANGED' if hashes['frozen_before'] == hashes['frozen_after'] else 'CHANGED !!!'}")
    print(f"  bge-large index dir  {LARGE_INDEX_DIR}  (created/updated this run)")
    print(f"  n docs / n chunks    {len({p['source'] for p in tvs._payload_store.values()})} / "
          f"{len(tvs._payload_store)}   expected {EXPECTED_DOCS} / {EXPECTED_CHUNKS}")

    ok = (hashes["live_before"] == hashes["live_after"]
          and hashes["base_idx_before"] == hashes["base_idx_after"]
          and hashes["frozen_before"] == hashes["frozen_after"]
          and len(tvs._payload_store) == EXPECTED_CHUNKS)
    print("=" * 92)
    print(f"INTEGRITY: {'PASS' if ok else 'FAIL'}")

    OUT.write_text(json.dumps({
        "experiment": "bge-base vs bge-large, 23-q diagnostic, one variable (embedding model)",
        "model_base": MODEL_BASE, "model_large": MODEL_LARGE,
        "manifest_large": manifest,
        "retrieval_config": {
            "top_k": TOP_K, "chunk_size": settings.chunk_size, "chunk_overlap": settings.chunk_overlap,
            "rrf_k": 60, "candidate_pool_per_arm": TOP_K * 2,
            "filed_answer_boost": settings.filed_answer_boost,
            "authoritative_source_boost": settings.authoritative_source_boost,
            "allowlist": None, "bm25": "reused from frozen bge-base (embedding-independent)",
        },
        "aggregates": {g: {f"{model}:{mode}": _agg(grp, model, mode)
                           for mode in modes for model in ("base", "large")}
                       for g, grp in groups.items()},
        "hybrid_verdicts": {k: v for k, v in counts.items() if v},
        "vector_verdicts": {k: v for k, v in vcounts.items() if v},
        "per_question": [
            {"qid": r["qid"], "set": r["set"], "qtype": r["qtype"], "n_gold": r["n_gold"],
             "base": {m: r["base"][m] for m in modes},
             "large": {m: r["large"][m] for m in modes}}
            for r in recs
        ],
        "integrity": {k: v for k, v in hashes.items() if not k.startswith("_")},
    }, indent=2), encoding="utf-8")
    print(f"\nresults saved: {OUT.name}   (frozen baseline untouched)")


def main() -> None:
    force = "--rebuild" in sys.argv
    do_score = "--score" in sys.argv

    if "--export-chunks" in sys.argv:
        # pure text export: no model, no index, no live indices/ access, no var switch
        print("=" * 92)
        print("PHASE 3 / STAGE 4 -- STEP A: export chunk texts for offline encoding")
        print("=" * 92)
        export_chunks()
        return

    if "--import-vectors" in sys.argv:
        i = sys.argv.index("--import-vectors")
        if i + 1 >= len(sys.argv):
            raise SystemExit("usage: --import-vectors <path/to/vectors.npy> [--score]")
        import_vectors(sys.argv[i + 1], do_score=do_score)
        return

    live_dir = str(REPO_ROOT / settings.indices_dir)
    hashes = {
        "_live_dir": live_dir,
        "live_before": _dir_hash(live_dir),
        "base_idx_before": _dir_hash(str(BASE_INDEX_DIR)),
        "frozen_before": hashlib.sha256(FROZEN.read_bytes()).hexdigest(),
    }

    # -- switch the single variable, in-process only -------------------------
    tvs.EMBEDDING_DIMS[MODEL_LARGE] = DIM_LARGE
    tvs.settings.indices_dir = str(LARGE_INDEX_DIR)
    tvs.settings.embedding_model = MODEL_LARGE
    settings.embedding_model = MODEL_LARGE   # same object, but be explicit
    LARGE_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    _reset_state()

    print("=" * 92)
    print("PHASE 3 / STAGE 4 -- BGE-BASE vs BGE-LARGE  (23-question diagnostic)")
    print("=" * 92)
    print(f"  embedding model:     {settings.embedding_model}  (dim {tvs.EMBEDDING_DIMS[MODEL_LARGE]})")
    print(f"  isolated index dir:  {LARGE_INDEX_DIR}")
    print(f"  live indices_dir:    {live_dir}  (hash {hashes['live_before']})")
    print(f"  bge-base bench idx:  {BASE_INDEX_DIR}  (hash {hashes['base_idx_before']})")
    print(f"  frozen baseline:     sha256 {hashes['frozen_before']}")
    print(f"  chunk size/overlap:  {settings.chunk_size}/{settings.chunk_overlap}   top_k {TOP_K}   "
          f"RRF k 60   pool {TOP_K * 2}/arm   allowlist None")
    print()

    manifest = build_large_index(force)

    live_after_build = _dir_hash(live_dir)
    base_after_build = _dir_hash(str(BASE_INDEX_DIR))
    print(f"\npost-build: live indices/ {'UNCHANGED' if live_after_build == hashes['live_before'] else 'CHANGED !!!'}"
          f" | bge-base idx {'UNCHANGED' if base_after_build == hashes['base_idx_before'] else 'CHANGED !!!'}")
    if live_after_build != hashes["live_before"] or base_after_build != hashes["base_idx_before"]:
        raise SystemExit("STOP: an index that must not change, changed during the build.")

    if not do_score:
        print("\nIndex ready. Re-run with --score to run the 23-question comparison.")
        return

    print()
    score(manifest, hashes)


if __name__ == "__main__":
    main()
