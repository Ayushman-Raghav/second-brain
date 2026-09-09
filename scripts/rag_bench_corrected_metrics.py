"""
PHASE 3 / STAGE 2 -- metric correction, RECOMPUTE ONLY.

Reads ONLY the frozen baseline:
    scripts/rag_bench_results_baseline_v1_confluence.json   (READ-ONLY)

Does NOT run retrieval, does NOT load any index/model, does NOT touch app/,
does NOT write or modify the frozen baseline. Pure arithmetic over the
per-query retrieved lists already saved in that file.

Corrected PRIMARY metrics
-------------------------
  Coverage@k  = |gold_docs  ∩  retrieved_docs@k| / |gold_docs|
                retrieved_docs@k = first k DISTINCT doc_ids in ranked order
                (chunks deduped to document identity, order preserved)
  NDCG@10     = standard binary-relevance, multi-relevant:
                  dedupe retrieved -> docs (keep best position) -> positions 1..N
                  DCG@10  = sum_{i=1..10}  rel_i / log2(i+1),  rel_i = 1 if doc is gold
                  IDCG@10 = sum_{i=1..min(n_gold,10)} 1 / log2(i+1)
                  NDCG@10 = DCG@10 / IDCG@10

LEGACY / LENIENT metrics (preserved, not deleted, explicitly labelled)
  Hit@k               = 1 if first gold CHUNK rank <= k        (the old "any one gold doc found")
  first-relevant NDCG = 1/log2(rank+1) if rank<=10 else 0      (the old headline)

gold-document interpretation
  q["gold_doc_ids"] in the frozen file is q["expected_doc_ids"] already filtered
  to documents present in the Confluence corpus (questions_skipped_no_gold == 0,
  so every question keeps >=1 gold doc). Document identity = the dataset doc_id,
  recovered in the frozen run as source.split("/",1)[-1]. Each retrieved item
  carries that doc_id plus is_gold (chunk belongs to a gold doc).

Run:
    PYTHONIOENCODING=utf-8 venv/Scripts/python.exe scripts/rag_bench_corrected_metrics.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BASELINE = REPO_ROOT / "scripts" / "rag_bench_results_baseline_v1_confluence.json"
MODES = ("vector", "bm25", "hybrid")
KS = (1, 5, 10)

B = json.loads(BASELINE.read_text(encoding="utf-8"))
PQ = B["per_query"]


# ---------------------------------------------------------------------------
# per-query metric primitives
# ---------------------------------------------------------------------------

def ranked_docs(retrieved: list[dict]) -> list[str]:
    """Chunk list -> distinct doc_ids, ranked order preserved (first occurrence)."""
    return list(dict.fromkeys(r["doc_id"] for r in retrieved))


def coverage_at_k(retrieved: list[dict], gold: set[str], k: int) -> float:
    topk = set(ranked_docs(retrieved)[:k])
    return len(topk & gold) / len(gold)


def ndcg_at_10_multi(retrieved: list[dict], gold: set[str]) -> float:
    docs = ranked_docs(retrieved)[:10]
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(docs, start=1) if d in gold)
    ideal_n = min(len(gold), 10)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_n + 1))
    return dcg / idcg if idcg else 0.0


def legacy_hit_at_k(rank: int | None, k: int) -> float:
    return 1.0 if rank is not None and rank <= k else 0.0


def legacy_first_rel_ndcg10(rank: int | None) -> float:
    if rank is None or rank > 10:
        return 0.0
    return 1.0 / math.log2(rank + 1)


# ---------------------------------------------------------------------------
# integrity: is_gold (chunk-level) must agree with doc_id in gold_doc_ids
# ---------------------------------------------------------------------------

def _check_is_gold_consistency() -> None:
    bad = 0
    for q in PQ:
        gold = set(q["gold_doc_ids"])
        for m in MODES:
            for r in q["retrieved"][m]:
                if (r["doc_id"] in gold) != bool(r["is_gold"]):
                    bad += 1
    if bad:
        raise SystemExit(f"STOP: {bad} retrieved items where is_gold != (doc_id in gold_doc_ids); "
                         "document identity is not consistent -- cannot recompute safely.")
    print("integrity: is_gold == (doc_id in gold_doc_ids) for every retrieved item in every mode  OK")


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------

def aggregate(rows: list[dict], mode: str) -> dict:
    n = len(rows)
    def mean(f) -> float:
        return round(sum(f(r) for r in rows) / n, 4)
    return {
        "n": n,
        "coverage@1": mean(lambda r: r[mode]["cov"][1]),
        "coverage@5": mean(lambda r: r[mode]["cov"][5]),
        "coverage@10": mean(lambda r: r[mode]["cov"][10]),
        "ndcg@10_standard": mean(lambda r: r[mode]["ndcg_std"]),
        "LEGACY_hit@1": mean(lambda r: r[mode]["hit"][1]),
        "LEGACY_hit@5": mean(lambda r: r[mode]["hit"][5]),
        "LEGACY_hit@10": mean(lambda r: r[mode]["hit"][10]),
        "LEGACY_ndcg@10_first_rel": mean(lambda r: r[mode]["ndcg_legacy"]),
    }


def build_rows() -> list[dict]:
    rows = []
    for q in PQ:
        gold = set(q["gold_doc_ids"])
        rec: dict = {"qid": q["qid"], "qtype": q["qtype"], "n_gold": len(gold)}
        for m in MODES:
            retr = q["retrieved"][m]
            rank = q["ranks"][m]
            rec[m] = {
                "cov": {k: coverage_at_k(retr, gold, k) for k in KS},
                "ndcg_std": ndcg_at_10_multi(retr, gold),
                "hit": {k: legacy_hit_at_k(rank, k) for k in KS},
                "ndcg_legacy": legacy_first_rel_ndcg10(rank),
            }
        rows.append(rec)
    return rows


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

def _print_block(title: str, agg: dict[str, dict]) -> None:
    print("-" * 108)
    print(title)
    print("-" * 108)
    h = (f"{'mode':<9}{'n':<5}"
         f"{'Cov@1':<9}{'Cov@5':<9}{'Cov@10':<9}{'NDCG@10':<10}"
         f"|| {'L:Hit@1':<9}{'L:Hit@5':<9}{'L:Hit@10':<10}{'L:NDCG@10':<10}")
    print(h)
    for m in MODES:
        a = agg[m]
        print(f"{m:<9}{a['n']:<5}"
              f"{a['coverage@1']:<9.4f}{a['coverage@5']:<9.4f}{a['coverage@10']:<9.4f}"
              f"{a['ndcg@10_standard']:<10.4f}"
              f"|| {a['LEGACY_hit@1']:<9.4f}{a['LEGACY_hit@5']:<9.4f}"
              f"{a['LEGACY_hit@10']:<10.4f}{a['LEGACY_ndcg@10_first_rel']:<10.4f}")
    print()


def validate(rows: list[dict]) -> None:
    by_id = {q["qid"]: q for q in PQ}
    row_by_id = {r["qid"]: r for r in rows}

    single = next(r for r in rows if r["n_gold"] == 1)
    multis = [r for r in rows if r["n_gold"] >= 2][:2]

    print("=" * 108)
    print("VALIDATION -- hand calculation (mode = hybrid)")
    print("=" * 108)
    for r in [single] + multis:
        q = by_id[r["qid"]]
        gold = set(q["gold_doc_ids"])
        retr = q["retrieved"]["hybrid"]
        docs = ranked_docs(retr)
        print(f"\n{r['qid']}  qtype={r['qtype']}  n_gold={len(gold)}")
        print(f"  gold_doc_ids      : {sorted(gold)}")
        print(f"  retrieved chunks  : {[(x['doc_id'], x['chunk_index'], x['is_gold']) for x in retr]}")
        print(f"  deduped doc order : {docs}")
        gpos = [i for i, d in enumerate(docs[:10], start=1) if d in gold]
        for k in KS:
            inter = sorted(set(docs[:k]) & gold)
            print(f"  Coverage@{k:<2} = |{inter} ∩ gold| / {len(gold)} "
                  f"= {len(inter)}/{len(gold)} = {len(inter) / len(gold):.4f}   "
                  f"(script: {row_by_id[r['qid']]['hybrid']['cov'][k]:.4f})")
        ideal_n = min(len(gold), 10)
        idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_n + 1))
        dcg_terms = " + ".join(f"1/log2({p}+1)" for p in gpos) or "0"
        dcg = sum(1.0 / math.log2(p + 1) for p in gpos)
        print(f"  gold positions in deduped top-10: {gpos}")
        print(f"  DCG@10  = {dcg_terms} = {dcg:.4f}")
        print(f"  IDCG@10 = sum_i=1..{ideal_n} 1/log2(i+1) = {idcg:.4f}")
        print(f"  NDCG@10 = {dcg:.4f} / {idcg:.4f} = {dcg / idcg:.4f}   "
              f"(script: {row_by_id[r['qid']]['hybrid']['ndcg_std']:.4f})")


def main() -> None:
    print("=" * 108)
    print("PHASE 3 / STAGE 2 -- CORRECTED BASELINE METRICS  (recompute from frozen JSON, no retrieval)")
    print(f"source: {BASELINE.name}  (READ-ONLY)")
    print("=" * 108)

    _check_is_gold_consistency()

    n_total = len(PQ)
    n_multi = sum(1 for q in PQ if len(q["gold_doc_ids"]) >= 2)
    n_excluded = B["questions_skipped_no_gold"]
    print(f"eligible questions      : {n_total}")
    print(f"  multi-gold (>=2 docs) : {n_multi}")
    print(f"  single-gold           : {n_total - n_multi}")
    print(f"  excluded (no gold)    : {n_excluded}")
    print(f"gold interpretation     : expected_doc_ids ∩ confluence-corpus doc_ids; "
          f"doc identity = dataset doc_id")
    print(f"retrieved-list depth    : top-{B['top_k']} chunks/mode (bm25 may be shorter: s>0 filter)")
    print()

    rows = build_rows()

    overall = {m: aggregate(rows, m) for m in MODES}
    _print_block("OVERALL", overall)

    for qt in sorted({r["qtype"] for r in rows}):
        sub = [r for r in rows if r["qtype"] == qt]
        _print_block(f"question_type = {qt}   (n={len(sub)})", {m: aggregate(sub, m) for m in MODES})

    # side-by-side vs the frozen file's own reported (legacy) headline
    print("=" * 108)
    print("CROSS-CHECK -- legacy metrics recomputed here vs as stored in frozen JSON overall{}")
    print("-" * 108)
    for m in MODES:
        a = overall[m]
        s = B["overall"][m]
        print(f"  {m:<8}  hit@1 {a['LEGACY_hit@1']:.4f}/{s['recall@1']:.4f}   "
              f"hit@5 {a['LEGACY_hit@5']:.4f}/{s['recall@5']:.4f}   "
              f"hit@10 {a['LEGACY_hit@10']:.4f}/{s['recall@10']:.4f}   "
              f"mrr -/{s['mrr']:.4f}   "
              f"ndcg@10(first-rel) {a['LEGACY_ndcg@10_first_rel']:.4f}/{s['ndcg@10']:.4f}")
    print()

    validate(rows)

    # machine-readable sidecar (NOT the frozen baseline)
    out = REPO_ROOT / "scripts" / "rag_bench_corrected_metrics.json"
    out.write_text(json.dumps({
        "source": BASELINE.name,
        "note": "corrected metrics recomputed from frozen baseline; no retrieval rerun",
        "eligible": n_total, "multi_gold": n_multi, "excluded": n_excluded,
        "primary": {
            "coverage@k": "|gold ∩ retrieved_docs@k| / |gold|, chunks deduped to docs",
            "ndcg@10": "standard binary multi-relevant, docs deduped, IDCG capped at 10",
        },
        "legacy": {
            "hit@k": "first gold CHUNK rank <= k",
            "ndcg@10_first_rel": "1/log2(rank+1) if rank<=10 else 0",
        },
        "overall": overall,
        "per_question_type": {
            qt: {m: aggregate([r for r in rows if r["qtype"] == qt], m) for m in MODES}
            for qt in sorted({r["qtype"] for r in rows})
        },
    }, indent=2), encoding="utf-8")
    print(f"\nsidecar written: {out.name}  (frozen baseline untouched)")


if __name__ == "__main__":
    main()
