"""
PHASE 2 - READ-ONLY diagnostic.  No retrieval, no re-embedding, no rerun of the
scoring loop, no change to scoring logic.

Reads ONLY:
  - scripts/rag_bench_results_baseline_v1_confluence.json  (frozen snapshot:
    per-query ranks + retrieved lists + scores)
  - the cached HF parquet files            (documents + questions text, HF_HUB_OFFLINE)

Does NOT touch: live indices/, app/, production retrieval code, the persisted
benchmark index (no get_index() call is needed - retrieved lists and scores are
already in the frozen baseline JSON).

Outputs:
  STEP 1 - per-question dossier for all 15 semantic-type questions
  STEP 2 - NDCG@10 verification (script formula vs hand formula vs standard
           multi-relevant formula), per-query + aggregate
  STEP 3 - classification table + NDCG verification table

Run:
  PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 venv/Scripts/python.exe scripts/diagnose_semantic_misses.py
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = REPO_ROOT / "scripts" / "rag_bench_results_baseline_v1_confluence.json"
DATASET = "onyx-dot-app/EnterpriseRAG-Bench"
MODES = ("vector", "bm25", "hybrid")

RESULTS = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
PER_QUERY = {q["qid"]: q for q in RESULTS["per_query"]}


def _load_parquet() -> tuple[dict, dict]:
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    dp = hf_hub_download(DATASET, "data/documents/test.parquet", repo_type="dataset", local_files_only=True)
    qp = hf_hub_download(DATASET, "data/questions/test.parquet", repo_type="dataset", local_files_only=True)
    docs = {d["doc_id"]: d for d in pq.read_table(dp).to_pylist()}
    qs = {q["question_id"]: q for q in pq.read_table(qp).to_pylist()}
    return docs, qs


DOCS, QS = _load_parquet()

_WORD = re.compile(r"[a-z0-9]+")


def _content_terms(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if len(w) >= 4}


def _fact_coverage(fact: str, doc_text: str) -> float:
    """Fraction of a fact's content terms (>=4 chars) that appear literally in
    the doc text. Crude lexical signal only -- NOT a semantic judgement."""
    ft = _content_terms(fact)
    if not ft:
        return 0.0
    dt = _content_terms(doc_text)
    return round(len(ft & dt) / len(ft), 2)


def _num_hits(fact: str, doc_text: str) -> str:
    ft = sorted(_content_terms(fact))
    dt = _content_terms(doc_text)
    present = [t for t in ft if t in dt]
    missing = [t for t in ft if t not in dt]
    return f"present={present}  missing={missing}"


# ----------------------------------------------------------------------------
# STEP 1 - semantic question dossier
# ----------------------------------------------------------------------------

def step1() -> list[dict]:
    semantic_qids = [q["qid"] for q in RESULTS["per_query"] if q["qtype"] == "semantic"]
    hard_miss = [
        qid for qid in semantic_qids
        if all(PER_QUERY[qid]["ranks"][m] is None for m in MODES)
    ]

    print("=" * 100)
    print(f"STEP 1 - {len(semantic_qids)} semantic questions "
          f"({len(hard_miss)} are all-mode hard misses: {hard_miss})")
    print("=" * 100)

    dossier: list[dict] = []
    for qid in semantic_qids:
        q = QS[qid]
        pq = PER_QUERY[qid]
        is_hard = qid in hard_miss
        gold_ids = pq["gold_doc_ids"]
        ranks = pq["ranks"]
        facts = list(q.get("answer_facts") or [])

        print("\n" + "-" * 100)
        print(f"{qid}   ranks: vector={ranks['vector']}  bm25={ranks['bm25']}  hybrid={ranks['hybrid']}"
              f"   {'*** ALL-MODE HARD MISS ***' if is_hard else ''}")
        print("-" * 100)
        print(f"Q: {q['question']}")
        print(f"gold_doc_ids ({len(gold_ids)}): {gold_ids}")
        print(f"gold_answer: {q.get('gold_answer')}")
        print("answer_facts:")
        for i, f in enumerate(facts, 1):
            print(f"   {i}. {f}")

        gold_cov: list[dict] = []
        for gd in gold_ids:
            doc = DOCS.get(gd)
            if doc is None:
                print(f"\n  [gold {gd}] NOT FOUND in documents parquet")
                gold_cov.append({"doc_id": gd, "found": False})
                continue
            content = doc["content"]
            full_text = f"{doc['title']}\n{content}"
            covs = [_fact_coverage(f, full_text) for f in facts] or [0.0]
            print(f"\n  [gold {gd}]  title: {doc['title']}")
            print(f"    content length: {len(content)} chars / ~{len(content.split())} words")
            print(f"    per-fact lexical term coverage: {covs}   (mean {round(sum(covs)/len(covs), 2)})")
            for i, f in enumerate(facts, 1):
                print(f"      fact {i}: {_num_hits(f, full_text)}")
            snippet = content[:2400].replace("\n", " ")
            print(f"    content[:2400]: {snippet}")
            gold_cov.append({
                "doc_id": gd, "found": True, "title": doc["title"],
                "content_words": len(content.split()),
                "fact_cov_mean": round(sum(covs) / len(covs), 2),
                "fact_cov": covs,
            })

        retrieved_dump: dict[str, list] = {}
        if is_hard:
            print("\n  WHAT WAS RETRIEVED (top-5 per mode, from rag_bench_results_baseline_v1_confluence.json):")
            for m in MODES:
                print(f"    --- {m} ---")
                rows = pq["retrieved"][m][:5]
                retrieved_dump[m] = rows
                for j, r in enumerate(rows, 1):
                    rdoc = DOCS.get(r["doc_id"])
                    rtitle = rdoc["title"] if rdoc else "(doc not found)"
                    rsnip = (rdoc["content"][:240].replace("\n", " ")) if rdoc else ""
                    print(f"      {j}. {r['doc_id']} chunk#{r['chunk_index']} "
                          f"score={r['score']} is_gold={r['is_gold']}")
                    print(f"         title: {rtitle}")
                    print(f"         snip:  {rsnip}")

        dossier.append({
            "qid": qid, "is_hard_miss": is_hard, "ranks": ranks,
            "n_gold": len(gold_ids), "gold_cov": gold_cov,
            "question": q["question"], "answer_facts": facts,
            "retrieved_top5": retrieved_dump,
        })
    return dossier


# ----------------------------------------------------------------------------
# STEP 2 - NDCG@10 verification
# ----------------------------------------------------------------------------

def ndcg_script_formula(rank: int | None) -> float:
    """The formula the benchmark documents + uses: binary relevance, gain taken
    from the FIRST relevant retrieved chunk only, IDCG normalised to one ideal
    hit at rank 1  ->  1/log2(rank+1) if rank<=10 else 0."""
    if rank is None or rank > 10:
        return 0.0
    return 1.0 / math.log2(rank + 1)


def ndcg_multi_relevant(retrieved: list[dict], n_gold: int) -> float:
    """Standard doc-level multi-relevant NDCG@10: dedupe the retrieved list to
    documents (keep best position), gain 1 per gold doc, DCG over those
    positions; IDCG = all gold docs ranked first (capped at 10)."""
    seen: set[str] = set()
    dcg = 0.0
    pos = 0
    for r in retrieved:
        if r["doc_id"] in seen:
            continue
        seen.add(r["doc_id"])
        pos += 1
        if r["is_gold"]:
            dcg += 1.0 / math.log2(pos + 1)
        if pos >= 10:
            break
    ideal_n = min(n_gold, 10)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_n + 1))
    return dcg / idcg if idcg else 0.0


def step2() -> dict:
    print("\n\n" + "=" * 100)
    print("STEP 2 - NDCG@10 verification")
    print("=" * 100)

    # aggregate: does mean(ndcg_script_formula(rank)) reproduce the reported headline?
    print("\nAggregate check - mean of documented per-query formula vs reported overall.ndcg@10:")
    agg = {}
    for m in MODES:
        vals = [ndcg_script_formula(PER_QUERY[q]["ranks"][m]) for q in PER_QUERY]
        mean_v = round(sum(vals) / len(vals), 4)
        reported = RESULTS["overall"][m]["ndcg@10"]
        agg[m] = {"recomputed": mean_v, "reported": reported, "match": mean_v == reported}
        print(f"  {m:8}  recomputed={mean_v:.4f}   reported={reported:.4f}   "
              f"{'MATCH' if mean_v == reported else 'MISMATCH'}")

    # multi-relevant aggregate, for comparison only
    print("\nSame aggregate under STANDARD multi-relevant NDCG@10 (not the headline):")
    multi_agg = {}
    for m in MODES:
        vals = [
            ndcg_multi_relevant(PER_QUERY[q]["retrieved"][m], PER_QUERY[q]["n_gold"])
            for q in PER_QUERY
        ]
        multi_agg[m] = round(sum(vals) / len(vals), 4)
        print(f"  {m:8}  multi_relevant_mean={multi_agg[m]:.4f}   "
              f"(headline formula = {agg[m]['recomputed']:.4f})")

    # pick worked examples: >=1 single-gold, >=1 multi-gold, >=1 miss
    examples = ["qst_0011", "qst_0367", "qst_0379", "qst_0433", "qst_0183"]
    print("\nWorked examples (mode = hybrid unless noted):")
    ex_rows = []
    for qid in examples:
        pq = PER_QUERY[qid]
        for m in (["hybrid"] if qid != "qst_0011" else ["hybrid"]):
            rank = pq["ranks"][m]
            ded = []
            seen = set()
            for r in pq["retrieved"][m]:
                if r["doc_id"] in seen:
                    continue
                seen.add(r["doc_id"])
                ded.append((len(ded) + 1, r["doc_id"], r["is_gold"]))
            gold_positions = [p for p, _, g in ded if g]
            s_val = ndcg_script_formula(rank)
            m_val = ndcg_multi_relevant(pq["retrieved"][m], pq["n_gold"])
            print("\n  " + "-" * 90)
            print(f"  {qid}  mode={m}  n_gold={pq['n_gold']}  qtype={pq['qtype']}")
            print(f"    first-gold rank (script)      : {rank}")
            print(f"    deduped-doc gold positions    : {gold_positions}  (top-10 docs)")
            print(f"    script NDCG@10 = 1/log2(rank+1) = "
                  f"{'0 (miss)' if rank is None or rank > 10 else f'1/log2({rank}+1) = {s_val:.4f}'}")
            ideal_n = min(pq["n_gold"], 10)
            idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_n + 1))
            dcg_terms = " + ".join(f"1/log2({p}+1)" for p in gold_positions) or "0"
            print(f"    multi-rel DCG@10  = {dcg_terms} = "
                  f"{sum(1.0/math.log2(p+1) for p in gold_positions):.4f}")
            print(f"    multi-rel IDCG@10 = sum_i=1..{ideal_n} 1/log2(i+1) = {idcg:.4f}")
            print(f"    multi-rel NDCG@10 = {m_val:.4f}")
            ex_rows.append({
                "qid": qid, "mode": m, "n_gold": pq["n_gold"], "rank": rank,
                "script_ndcg": round(s_val, 4), "multi_rel_ndcg": round(m_val, 4),
                "materially_different": abs(s_val - m_val) >= 0.05,
            })
    return {"aggregate": agg, "multi_aggregate": multi_agg, "examples": ex_rows}


# ----------------------------------------------------------------------------
# STEP 3 - tables (classification is filled in the written report, not here;
# this prints the raw signal the classification is based on)
# ----------------------------------------------------------------------------

def step3(dossier: list[dict], ndcg: dict) -> None:
    print("\n\n" + "=" * 100)
    print("STEP 3 - signal tables (human classification in the report)")
    print("=" * 100)
    print(f"\n{'qid':<10}{'hard_miss':<11}{'n_gold':<8}{'gold_found':<12}"
          f"{'fact_cov_mean(gold)':<22}{'ranks v/b/h'}")
    for d in dossier:
        covs = [g.get("fact_cov_mean") for g in d["gold_cov"] if g.get("found")]
        allfound = all(g["found"] for g in d["gold_cov"])
        r = d["ranks"]
        print(f"{d['qid']:<10}{str(d['is_hard_miss']):<11}{d['n_gold']:<8}"
              f"{str(allfound):<12}{str(covs):<22}"
              f"{r['vector']}/{r['bm25']}/{r['hybrid']}")

    print("\nNDCG verification table:")
    print(f"{'qid':<10}{'mode':<8}{'n_gold':<8}{'rank':<7}{'script_NDCG':<13}"
          f"{'multi_rel_NDCG':<15}{'material_diff'}")
    for e in ndcg["examples"]:
        print(f"{e['qid']:<10}{e['mode']:<8}{e['n_gold']:<8}{str(e['rank']):<7}"
              f"{e['script_ndcg']:<13}{e['multi_rel_ndcg']:<15}{e['materially_different']}")
    print("\nAggregate NDCG@10:")
    for m in MODES:
        a = ndcg["aggregate"][m]
        print(f"  {m:8} headline(recomputed/reported)={a['recomputed']:.4f}/{a['reported']:.4f} "
              f"match={a['match']}   multi_relevant={ndcg['multi_aggregate'][m]:.4f}")


if __name__ == "__main__":
    _dossier = step1()
    _ndcg = step2()
    step3(_dossier, _ndcg)
