"""
PHASE 3 / STAGE 3 -- construct the fixed diagnostic evaluation set.

Reads ONLY the frozen baseline (READ-ONLY):
    scripts/rag_bench_results_baseline_v1_confluence.json

No retrieval, no model, no index, no corpus change. Pure selection over the
saved per-query ranks.

Set composition
  SEMANTIC FAILURE SET : all 15 question_type == "semantic" questions (no subs, no removals)
  CONTROL SET          : deterministic pick from the two question_types where the
                         current hybrid retriever is verified strong, per saved
                         results, rebalanced to cover BOTH categories:
                           - for EACH qtype in {constrained, conflicting_info}:
                               pool  = questions of that qtype with saved hybrid rank == 1
                               order = ascending question_id
                               take  = first 4
                           - total control = 4 + 4 = 8
                         (rule fixed in advance; NOT tuned to results)

Writes scripts/diagnostic_set.json (the frozen set for Stage 4). Frozen
baseline untouched.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BASELINE = REPO_ROOT / "scripts" / "rag_bench_results_baseline_v1_confluence.json"
OUT = REPO_ROOT / "scripts" / "diagnostic_set.json"

CONTROL_QTYPES = ("constrained", "conflicting_info")
CONTROL_TAKE_PER_QTYPE = 4

B = json.loads(BASELINE.read_text(encoding="utf-8"))
PQ = {q["qid"]: q for q in B["per_query"]}


def _rank(qid: str, mode: str):
    return PQ[qid]["ranks"][mode]


def _fmt(r) -> str:
    return "MISS" if r is None else str(r)


def main() -> None:
    semantic = sorted(q["qid"] for q in B["per_query"] if q["qtype"] == "semantic")
    assert len(semantic) == 15, f"expected 15 semantic questions, got {len(semantic)}"

    control = []
    control_pools = {}
    for qt in CONTROL_QTYPES:
        pool = sorted(
            q["qid"] for q in B["per_query"]
            if q["qtype"] == qt and q["ranks"]["hybrid"] == 1
        )
        control_pools[qt] = pool
        picked = pool[:CONTROL_TAKE_PER_QTYPE]
        if len(picked) < CONTROL_TAKE_PER_QTYPE:
            raise SystemExit(
                f"STOP: only {len(picked)} '{qt}' questions have saved hybrid rank == 1; "
                f"need {CONTROL_TAKE_PER_QTYPE}. Cannot freeze the required control set.")
        control.extend(picked)

    print("=" * 96)
    print("PHASE 3 / STAGE 3 -- DIAGNOSTIC SET")
    print(f"source: {BASELINE.name} (READ-ONLY)   |   bge-base baseline ranks")
    print("=" * 96)

    print("\nCONTROL selection: per qtype, saved hybrid rank == 1, first "
          f"{CONTROL_TAKE_PER_QTYPE} by question_id")
    for qt in CONTROL_QTYPES:
        print(f"  {qt:<18} pool={len(control_pools[qt])}  -> {control_pools[qt][:CONTROL_TAKE_PER_QTYPE]}")
    print()

    hdr = f"{'#':<4}{'question_id':<12}{'question_type':<20}{'vector':<9}{'bm25':<9}{'hybrid':<9}{'set'}"
    print(hdr)
    print("-" * 96)

    rows = []
    for i, qid in enumerate(semantic, 1):
        qt = PQ[qid]["qtype"]
        rv, rb, rh = _rank(qid, "vector"), _rank(qid, "bm25"), _rank(qid, "hybrid")
        rows.append({"question_id": qid, "question_type": qt, "set": "semantic_failure",
                     "bge_base_ranks": {"vector": rv, "bm25": rb, "hybrid": rh}})
        print(f"{i:<4}{qid:<12}{qt:<20}{_fmt(rv):<9}{_fmt(rb):<9}{_fmt(rh):<9}semantic_failure")

    print()
    for j, qid in enumerate(control, len(semantic) + 1):
        qt = PQ[qid]["qtype"]
        rv, rb, rh = _rank(qid, "vector"), _rank(qid, "bm25"), _rank(qid, "hybrid")
        rows.append({"question_id": qid, "question_type": qt, "set": "control",
                     "bge_base_ranks": {"vector": rv, "bm25": rb, "hybrid": rh}})
        print(f"{j:<4}{qid:<12}{qt:<20}{_fmt(rv):<9}{_fmt(rb):<9}{_fmt(rh):<9}control")

    print("-" * 96)
    print(f"TOTAL: {len(rows)} questions  ({len(semantic)} semantic_failure + {len(control)} control)")

    # -- required composition assertions ------------------------------------
    n_sem = sum(1 for r in rows if r["set"] == "semantic_failure")
    n_con = sum(1 for r in rows if r["set"] == "control" and r["question_type"] == "constrained")
    n_cfl = sum(1 for r in rows if r["set"] == "control" and r["question_type"] == "conflicting_info")
    n_ctrl_h1 = sum(1 for r in rows if r["set"] == "control" and r["bge_base_ranks"]["hybrid"] == 1)
    print("\nComposition check:")
    print(f"  semantic                       : {n_sem}   {'OK' if n_sem == 15 else 'FAIL'}  (expect 15)")
    print(f"  control constrained            : {n_con}   {'OK' if n_con == 4 else 'FAIL'}  (expect 4)")
    print(f"  control conflicting_info       : {n_cfl}   {'OK' if n_cfl == 4 else 'FAIL'}  (expect 4)")
    print(f"  controls w/ bge-base hybrid r=1 : {n_ctrl_h1}/8  {'OK' if n_ctrl_h1 == 8 else 'FAIL'}")
    print(f"  total                          : {len(rows)}  {'OK' if len(rows) == 23 else 'FAIL'}  (expect 23)")
    assert (n_sem, n_con, n_cfl, n_ctrl_h1, len(rows)) == (15, 4, 4, 8, 23), \
        "STOP: required diagnostic-set composition not met"
    assert "qst_0270" in {r["question_id"] for r in rows}, "STOP: mandatory qst_0270 missing"

    print("\nControl-set verification (bge-base saved ranks):")
    print(f"  vector rank == 1 : {sum(1 for r in rows if r['set']=='control' and r['bge_base_ranks']['vector']==1)}/8")
    print(f"  bm25   rank == 1 : {sum(1 for r in rows if r['set']=='control' and r['bge_base_ranks']['bm25']==1)}/8")

    hard = [r["question_id"] for r in rows
            if r["set"] == "semantic_failure"
            and all(v is None for v in r["bge_base_ranks"].values())]
    print(f"\nSemantic all-mode hard misses (bge-base): {len(hard)}/15  {hard}")

    OUT.write_text(json.dumps({
        "source": BASELINE.name,
        "note": "frozen diagnostic set for PHASE 3 STAGE 4; selection rule fixed pre-results",
        "selection_rule": {
            "semantic_failure": "all question_type == 'semantic' (15, incl. mandatory qst_0270)",
            "control": (
                "for each qtype in ['constrained', 'conflicting_info']: questions of "
                f"that qtype with saved bge-base hybrid rank == 1, ordered by ascending "
                f"question_id, first {CONTROL_TAKE_PER_QTYPE}  ->  4 + 4 = 8 controls"
            ),
        },
        "composition": {"semantic": 15, "control_constrained": 4,
                        "control_conflicting_info": 4, "n_total": 23},
        "n_total": len(rows),
        "questions": rows,
    }, indent=2), encoding="utf-8")
    print(f"\nfrozen set written: {OUT.name}")


if __name__ == "__main__":
    main()
