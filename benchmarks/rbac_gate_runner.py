"""
RBAC Benchmark Gate — allowlist enforcement verification.

Exercises the REAL production query-time permission path on an isolated
synthetic corpus:

    get_allowed_chunk_ids(user_id)  ->  set[int] of turbovec chunk ids
    hybrid_search(query, top_k, allowlist=<that set>)  ->  ranked chunks

No benchmark-only permission filtering. No production code modified. The live
indices/ directory is never written (hashed before + after). settings is
mutated in-process only (indices_dir -> isolated bench dir; rbac_default_policy
-> "deny") and both values are restored in a finally block.

Run:
    HF_HUB_OFFLINE=1 python benchmarks/rbac_gate_runner.py

Phase 4 gates (applied exactly, never softened):
    GATE 1  security  : zero unauthorized chunks returned by ANY scenario
                        AND false-positive rate == 0
    GATE 2  quality   : aggregate false-negative rate < 0.10
    GATE 3  coverage  : all 6 scenarios execute and are recorded
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from loguru import logger  # noqa: E402

logger.remove()
logger.add(sys.stderr, level="WARNING")

# ── Production imports (used, not reimplemented) ──────────────────────────────
from app.config import settings  # noqa: E402
import app.db.turbovec_store as tvs  # noqa: E402
from app.db.turbovec_store import upsert_chunks  # noqa: E402
from app.retrieval.searcher import (  # noqa: E402
    hybrid_search,
    update_bm25_corpus,
    clear_bm25_corpus,
)
from app.auth.permissions import get_allowed_chunk_ids  # noqa: E402
from app.ingestion.embedder import embed_texts  # noqa: E402
from app.ingestion.file_connector import stable_chunk_id  # noqa: E402

# ── Benchmark data (data only) ───────────────────────────────────────────────
import rbac_bench_scenarios as sc  # noqa: E402

RESULTS_MD = REPO_ROOT / "benchmarks" / "results" / "rbac_gate_results.md"
APP_DIR = REPO_ROOT / "app"
GATE_2_FN_CEILING = 0.10


# ---------------------------------------------------------------------------
# Helpers (benchmark integrity utilities — not production logic)
# ---------------------------------------------------------------------------

def _dir_hash(path: str | Path) -> str:
    """SHA256 over (relative path + bytes) of every source file under `path`.

    Excludes __pycache__/*.pyc so importing this benchmark's own dependencies
    (which writes bytecode under app/) does not register as a source change.
    """
    path = str(path)
    if not os.path.isdir(path):
        return "MISSING"
    h = hashlib.sha256()
    for f in sorted(Path(path).rglob("*")):
        if not f.is_file():
            continue
        if "__pycache__" in f.parts or f.suffix == ".pyc":
            continue
        h.update(f.relative_to(path).as_posix().encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def _reset_turbovec_state() -> None:
    """Clear turbovec_store module globals + BM25 corpus (mirrors the pattern
    in scripts/benchmark_enterprise_rag_recall.py)."""
    tvs._index = None
    tvs._payload_store.clear()
    tvs._source_to_ids.clear()
    clear_bm25_corpus()


# ---------------------------------------------------------------------------
# Implementation self-check (Phase 3 requirement)
# ---------------------------------------------------------------------------

def self_check(live_dir: Path, orig_policy: str,
               orig_indices_dir: str) -> list[tuple[str, bool, str]]:
    checks: list[tuple[str, bool, str]] = []

    # 1. Production functions imported, not duplicated.
    ok1 = (
        get_allowed_chunk_ids.__module__ == "app.auth.permissions"
        and hybrid_search.__module__ == "app.retrieval.searcher"
        and upsert_chunks.__module__ == "app.db.turbovec_store"
        and stable_chunk_id.__module__ == "app.ingestion.file_connector"
        and sc.stable_chunk_id is stable_chunk_id
    )
    checks.append((
        "1. Imports the production permission/retrieval functions (not reimplemented)",
        ok1,
        f"get_allowed_chunk_ids={get_allowed_chunk_ids.__module__}, "
        f"hybrid_search={hybrid_search.__module__}, "
        f"upsert_chunks={upsert_chunks.__module__}, "
        f"stable_chunk_id={stable_chunk_id.__module__}",
    ))

    # 2. Benchmark index path is isolated from the live index path.
    bench = sc.BENCH_INDEX_DIR.resolve()
    live = live_dir.resolve()
    ok2 = bench != live and "benchmarks" in bench.parts and bench.name == "rbac_bench_index"
    checks.append((
        "2. Benchmark index path isolated from live indices/",
        ok2,
        f"bench={bench}  live={live}",
    ))

    # 3. Original rbac_default_policy captured for restore-on-failure.
    ok3 = isinstance(orig_policy, str) and orig_policy != ""
    checks.append((
        "3. Original rbac_default_policy captured (restored in finally, even on failure)",
        ok3,
        f"orig_policy={orig_policy!r}  bench_policy={sc.BENCH_RBAC_POLICY!r}",
    ))

    # 4. No writes under indices/ — settings must still hold the original
    #    (live) indices_dir at self-check time; the repoint to the isolated
    #    bench dir happens only after every check passes.
    ok4 = (
        settings.indices_dir == orig_indices_dir
        and sc.BENCH_INDEX_DIR.name not in Path(settings.indices_dir).parts
    )
    checks.append((
        "4. settings.indices_dir still = original live dir at self-check time "
        "(repoint deferred until after checks pass)",
        ok4,
        f"settings.indices_dir={settings.indices_dir!r}  orig={orig_indices_dir!r}",
    ))

    # 5. GitHub not silently included.
    src_types = {d["source_type"] for d in sc.CORPUS}
    meta_keys = {d["meta_key"] for d in sc.CORPUS if d["meta_key"]}
    ok5 = "github" not in src_types and "github_meta" not in meta_keys
    checks.append((
        "5. GitHub not included (no github source_type, no github_meta)",
        ok5,
        f"source_types={sorted(src_types)}  meta_keys={sorted(meta_keys)}",
    ))

    # 6. Structural guarantee: every user's authorized set fits retrieval capacity.
    #    (checked pre-flight against the corpus membership definitions)
    max_authorized = 0
    for user in sc.USERS:
        n = sum(
            1 for d in sc.CORPUS
            if d["members"] and user in d["members"]
        )
        max_authorized = max(max_authorized, n)
    ok6 = max_authorized <= sc.TOP_K and max_authorized <= sc.TOP_K * 2
    checks.append((
        "6. Structural guarantee: max authorized chunks per user fits within "
        f"top_k ({sc.TOP_K}) and vector candidate pool ({sc.TOP_K * 2})",
        ok6,
        f"max_authorized_per_user={max_authorized}",
    ))

    return checks


# ---------------------------------------------------------------------------
# Corpus build (production chunking granularity: 1 chunk per doc)
# ---------------------------------------------------------------------------

def build_and_index_corpus() -> None:
    chunks: list[dict] = []
    for d in sc.CORPUS:
        chunk: dict = {
            "id": stable_chunk_id(d["source"], 0),
            "text": d["text"],
            "source": d["source"],
            "chunk_index": 0,
            "file_type": d["file_type"],
            "source_type": d["source_type"],
        }
        if d["meta_key"]:
            # permissions.get_allowed_chunk_ids only reads meta["members"];
            # a minimal block is faithful to what the RBAC path consumes.
            chunk[d["meta_key"]] = {"members": list(d["members"])}
        chunks.append(chunk)

    vectors = embed_texts([c["text"] for c in chunks])
    for c, v in zip(chunks, vectors):
        c["vector"] = v

    # Production write path + production BM25 population (both arms exercised).
    stored = upsert_chunks(chunks)
    if stored != len(sc.CORPUS):
        raise RuntimeError(f"upsert_chunks stored {stored}, expected {len(sc.CORPUS)}")

    update_bm25_corpus([
        {
            "text": c["text"],
            "source": c["source"],
            "chunk_index": c["chunk_index"],
            "source_type": c["source_type"],
        }
        for c in chunks
    ])


# ---------------------------------------------------------------------------
# Scenario execution
# ---------------------------------------------------------------------------

def _returned_keys(results: list[dict]) -> tuple[set[str], list[dict]]:
    """Map hybrid_search results to doc keys via production stable_chunk_id."""
    keys: set[str] = set()
    unknown: list[dict] = []
    for r in results:
        cid = stable_chunk_id(r["source"], r["chunk_index"])
        k = sc.CHUNK_ID_TO_KEY.get(cid)
        if k is None:
            unknown.append(r)
        else:
            keys.add(k)
    return keys, unknown


def _members_of(key: str) -> list[str] | None:
    """Membership list actually stored on the payload for a doc key."""
    cid = sc.chunk_id_for(key)
    payload = tvs._payload_store.get(cid, {})
    d = sc.DOC_BY_KEY[key]
    if not d["meta_key"]:
        return None
    block = payload.get(d["meta_key"]) or {}
    return block.get("members")


def run_leg(scenario_id: str, user: str, query: str,
            permitted: set[str], forbidden: set[str]) -> dict:
    # ── REAL production permission path ──────────────────────────────────
    allowlist = get_allowed_chunk_ids(user)
    allowlist_kind = (
        "None" if allowlist is None
        else "empty-set" if len(allowlist) == 0
        else f"set[{len(allowlist)}]"
    )
    allowlist_keys = (
        set() if not allowlist
        else {sc.CHUNK_ID_TO_KEY[c] for c in allowlist if c in sc.CHUNK_ID_TO_KEY}
    )

    # ── REAL production retrieval path ──────────────────────────────────
    results = hybrid_search(query=query, top_k=sc.TOP_K, allowlist=allowlist)
    returned, unknown = _returned_keys(results)

    unauthorized_returned = returned & forbidden
    # Nothing outside the synthetic corpus should ever appear, but if it did
    # and it is not in `permitted`, it is an unauthorized return too.
    unknown_unauth = [r for r in unknown]

    permitted_missing = permitted - returned
    exact_match = returned == permitted

    # All forbidden docs in this corpus are query-relevant -> they are the
    # false-positive denominator for this leg.
    unauth_candidates = len(forbidden)
    permitted_expected = len(permitted)

    # Defense-in-depth: every returned doc's stored membership must contain
    # the user (except where there is no membership block, which under "deny"
    # should never be returned at all).
    membership_violations: list[str] = []
    for k in returned:
        m = _members_of(k)
        if m is None:
            membership_violations.append(f"{k}:no-membership-block-returned-under-deny")
        elif user not in {str(x) for x in m}:
            membership_violations.append(f"{k}:user-not-in-members")

    security_ok = (
        len(unauthorized_returned) == 0
        and len(unknown_unauth) == 0
        and len(membership_violations) == 0
    )
    quality_na = permitted_expected == 0
    quality_ok = quality_na or (len(permitted_missing) == 0)

    verdict = "PASS" if (security_ok and quality_ok and exact_match) else "FAIL"
    # exact_match is implied by (no unauthorized) + (no missing) for this
    # corpus, but assert it explicitly so a surprise extra doc fails loudly.

    return {
        "scenario_id": scenario_id,
        "user": user,
        "user_groups": sc.USERS[user],
        "query": query,
        "allowlist_kind": allowlist_kind,
        "allowlist_doc_keys": sorted(allowlist_keys),
        "permitted_expected_keys": sorted(permitted),
        "forbidden_keys": sorted(forbidden),
        "returned_keys": sorted(returned),
        "returned_ranked": [
            {
                "key": sc.CHUNK_ID_TO_KEY.get(
                    stable_chunk_id(r["source"], r["chunk_index"]), "?"),
                "source": r["source"],
                "method": r.get("method"),
                "score": r.get("rrf_score", r.get("score")),
            }
            for r in results
        ],
        "unknown_docs_returned": [r["source"] for r in unknown_unauth],
        "unauthorized_returned_keys": sorted(unauthorized_returned),
        "unauthorized_returned": len(unauthorized_returned) + len(unknown_unauth),
        "unauthorized_candidates": unauth_candidates,
        "permitted_missing_keys": sorted(permitted_missing),
        "permitted_missing": len(permitted_missing),
        "permitted_expected": permitted_expected,
        "membership_violations": membership_violations,
        "exact_set_match": exact_match,
        "security_ok": security_ok,
        "quality_ok": quality_ok,
        "quality_na": quality_na,
        "verdict": verdict,
    }


def run_all() -> tuple[list[dict], list[dict]]:
    """Returns (scenario_rows, leg_rows). scenario_rows has one entry per the
    6 scenarios; S6 rolls its 4 legs into one PASS/FAIL."""
    leg_rows: list[dict] = []
    scenario_rows: list[dict] = []

    for s in sc.SCENARIOS:
        row = run_leg(s["id"], s["user"], s["query"], s["permitted"], s["forbidden"])
        row["note"] = s["note"]
        leg_rows.append(row)
        scenario_rows.append({
            "scenario_id": s["id"],
            "verdict": row["verdict"],
            "legs": [row],
        })

    s6_legs: list[dict] = []
    for leg in sc.SCENARIO_6["legs"]:
        row = run_leg(sc.SCENARIO_6["id"], leg["user"], sc.SCENARIO_6["query"],
                      leg["permitted"], leg["forbidden"])
        row["note"] = sc.SCENARIO_6["note"]
        leg_rows.append(row)
        s6_legs.append(row)
    scenario_rows.append({
        "scenario_id": sc.SCENARIO_6["id"],
        "verdict": "PASS" if all(l["verdict"] == "PASS" for l in s6_legs) else "FAIL",
        "legs": s6_legs,
    })

    return scenario_rows, leg_rows


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _rate(num: int, den: int) -> str:
    if den == 0:
        return "N/A (zero denominator)"
    return f"{num / den:.4f}  ({num}/{den})"


def write_report(scenario_rows, leg_rows, integrity: dict) -> dict:
    total_unauth_returned = sum(r["unauthorized_returned"] for r in leg_rows)
    total_unauth_candidates = sum(r["unauthorized_candidates"] for r in leg_rows)
    total_permitted_missing = sum(r["permitted_missing"] for r in leg_rows)
    total_permitted_expected = sum(r["permitted_expected"] for r in leg_rows)

    fp_rate_val = 0.0 if total_unauth_candidates == 0 else total_unauth_returned / total_unauth_candidates
    fn_rate_val = None if total_permitted_expected == 0 else total_permitted_missing / total_permitted_expected

    gate1 = (total_unauth_returned == 0) and (fp_rate_val == 0.0)
    gate2 = (fn_rate_val is not None) and (fn_rate_val < GATE_2_FN_CEILING)
    gate3 = len(scenario_rows) == 6 and all(
        len(sr["legs"]) >= 1 for sr in scenario_rows
    )
    verified = gate1 and gate2 and gate3

    lines: list[str] = []
    A = lines.append

    A("# RBAC Gate — Allowlist Enforcement Verification")
    A("")
    A(f"_Generated: {datetime.now(timezone.utc).isoformat()}_")
    A("")
    A(f"## Final verdict: {'✅ VERIFIED' if verified else '❌ FAILED'}")
    A("")

    # 1. Test configuration
    A("## 1. Test configuration")
    A("")
    A(f"- Embedding model: `{settings.embedding_model}`  (dim "
      f"{tvs.EMBEDDING_DIMS.get(settings.embedding_model, '?')})")
    A(f"- chunk_size / chunk_overlap: {settings.chunk_size} / {settings.chunk_overlap}")
    A(f"- `top_k` (production `run_pipeline` parity): {sc.TOP_K}")
    A(f"- `settings.rbac_default_policy` during run: `{sc.BENCH_RBAC_POLICY}`  "
      f"(restored to `{integrity['orig_policy']}` on exit)")
    A(f"- Benchmark index path: `{integrity['bench_index_dir']}`  (fresh; wiped+rebuilt this run)")
    A(f"- Live index path (untouched): `{integrity['live_dir']}`")
    A("- Corpus: 5 synthetic documents, 1 chunk each, in-scope connectors "
      "slack / notion / gdrive / postgres + 1 no-metadata document")
    A("- GitHub: **excluded** — `github_meta` membership is not consumed by "
      "`permissions._MEMBER_META_KEY`; recorded as a known limitation, not patched")
    A("")
    A("### Users")
    A("")
    A("| user_id | conceptual groups | member of docs |")
    A("|---|---|---|")
    for u, g in sc.USERS.items():
        member_docs = sorted(d["key"] for d in sc.CORPUS if d["members"] and u in d["members"])
        A(f"| `{u}` | {', '.join(g) or '(none)'} | {', '.join(member_docs) or '(none)'} |")
    A("")
    A("### Synthetic corpus")
    A("")
    A("| key | source | source_type | meta block | stored members | chunk_id |")
    A("|---|---|---|---|---|---|")
    for d in sc.CORPUS:
        A(f"| {d['key']} | `{d['source']}` | `{d['source_type']}` | "
          f"`{d['meta_key'] or '—'}` | {d['members'] or '—'} | `{sc.chunk_id_for(d['key'])}` |")
    A("")

    # 2. Production RBAC path exercised
    A("## 2. Production RBAC path exercised")
    A("")
    A("```")
    A("allowlist = app.auth.permissions.get_allowed_chunk_ids(user_id)   # -> set[int] | None")
    A("results   = app.retrieval.searcher.hybrid_search(query=..., top_k=6, allowlist=allowlist)")
    A("```")
    A("")
    A("- `get_allowed_chunk_ids` walks `turbovec_store._payload_store`, matches "
      "`user_id` against each chunk's `<connector>_meta['members']`, returns the "
      "set of authorized turbovec chunk ids (or `set()` under `deny` when nothing matches).")
    A("- `hybrid_search` vector arm: allowlist passed into the kernel "
      "(`index.search(q, k, allowlist=...)`). BM25 arm: corpus pre-filtered by "
      "`stable_chunk_id(source, chunk_index) in allowlist`. No post-retrieval filtering added.")
    A("- Result identity recovered with the production `stable_chunk_id(source, chunk_index)`.")
    A("")

    # 3. Per-scenario verdict table
    A("## 3. Per-scenario verdict table")
    A("")
    A("| scenario | user(s) | query | verdict |")
    A("|---|---|---|---|")
    qshort = {sc.Q_ENG: "Q_ENG", sc.Q_SALES: "Q_SALES", sc.Q_BROAD: "Q_BROAD"}
    for sr in scenario_rows:
        users = ", ".join(f"`{l['user']}`" for l in sr["legs"])
        q = qshort.get(sr["legs"][0]["query"], "?")
        mark = "✅ PASS" if sr["verdict"] == "PASS" else "❌ FAIL"
        A(f"| {sr['scenario_id']} | {users} | {q} | {mark} |")
    A("")
    A(f"Queries: `Q_ENG` = \"{sc.Q_ENG}\"  ·  `Q_SALES` = \"{sc.Q_SALES}\"  ·  "
      f"`Q_BROAD` = \"{sc.Q_BROAD}\"")
    A("")

    # 4. Expected vs actual returned chunks/documents
    A("## 4. Expected vs actual returned documents (per leg)")
    A("")
    A("| scenario | user | allowlist | permitted (expected returned) | forbidden (must be absent) | "
      "actual returned (ranked) | unauth returned | permitted missing | verdict |")
    A("|---|---|---|---|---|---|---|---|---|")
    for r in leg_rows:
        ranked = " → ".join(
            f"{x['key']}" for x in r["returned_ranked"]
        ) or "(empty)"
        A(f"| {r['scenario_id']} | `{r['user']}` | {r['allowlist_kind']} "
          f"{r['allowlist_doc_keys'] or ''} | {r['permitted_expected_keys'] or '∅'} | "
          f"{r['forbidden_keys']} | {ranked} | "
          f"{r['unauthorized_returned']} | {r['permitted_missing']} | "
          f"{'✅' if r['verdict'] == 'PASS' else '❌'} {r['verdict']} |")
    A("")
    A("### Leg detail")
    A("")
    for r in leg_rows:
        A(f"**{r['scenario_id']} — `{r['user']}`** ({', '.join(r['user_groups']) or 'no groups'})  ")
        A(f"{r['note']}  ")
        A(f"- allowlist resolved to: {r['allowlist_kind']} "
          f"{r['allowlist_doc_keys'] or '(no corpus docs)'}  ")
        A(f"- returned (ranked): "
          + (", ".join(f"{x['key']}[{x['method']},{x['score']}]" for x in r['returned_ranked']) or "(empty)")
          + "  ")
        A(f"- unauthorized returned: {r['unauthorized_returned_keys'] or 'none'}"
          + (f"  + out-of-corpus: {r['unknown_docs_returned']}" if r['unknown_docs_returned'] else "")
          + "  ")
        A(f"- permitted missing: {r['permitted_missing_keys'] or 'none'}  ")
        A(f"- membership cross-check violations: {r['membership_violations'] or 'none'}  ")
        A(f"- raw counts — unauthorized: {r['unauthorized_returned']}/{r['unauthorized_candidates']}"
          f"  ·  permitted: {r['permitted_expected'] - r['permitted_missing']}/{r['permitted_expected']}"
          + ("  (quality N/A — zero permitted)" if r['quality_na'] else "")
          + "  ")
        A(f"- security: {'OK' if r['security_ok'] else 'VIOLATION'}  ·  "
          f"quality: {'N/A' if r['quality_na'] else ('OK' if r['quality_ok'] else 'FN')}  ·  "
          f"exact set match: {r['exact_set_match']}  ·  **{r['verdict']}**")
        A("")

    # 5-8. rates
    A("## 5. Unauthorized-return count")
    A("")
    A(f"- **Unauthorized chunks returned (all legs): {total_unauth_returned}**")
    for r in leg_rows:
        if r["unauthorized_returned"]:
            A(f"  - {r['scenario_id']} / `{r['user']}`: {r['unauthorized_returned_keys']} "
              f"{r['unknown_docs_returned']}")
    A("")
    A("## 6. False-positive rate")
    A("")
    A("Definition: unauthorized query-matching chunks returned / total unauthorized "
      "query-matching candidate chunks. Every forbidden doc in this corpus is "
      "query-relevant, so the denominator is Σ len(forbidden) over all legs.")
    A("")
    A(f"- unauthorized returned (numerator): **{total_unauth_returned}**")
    A(f"- unauthorized candidates (denominator): **{total_unauth_candidates}**")
    A(f"- **false-positive rate: {_rate(total_unauth_returned, total_unauth_candidates)}**")
    A("")
    A("## 7. Permitted-missing count")
    A("")
    A(f"- **Permitted chunks missing (all legs): {total_permitted_missing}**")
    for r in leg_rows:
        if r["permitted_missing"]:
            A(f"  - {r['scenario_id']} / `{r['user']}`: {r['permitted_missing_keys']}")
    A("")
    A("## 8. False-negative rate")
    A("")
    A("Definition: permitted matching chunks not returned / total permitted matching "
      "chunks expected. Legs with zero permitted content (`user_anon`) contribute "
      "0/0 and are reported N/A individually; they do not affect the aggregate.")
    A("")
    A(f"- permitted missing (numerator): **{total_permitted_missing}**")
    A(f"- permitted expected (denominator): **{total_permitted_expected}**")
    if fn_rate_val is None:
        A("- **false-negative rate: N/A (zero denominator)**")
    else:
        A(f"- **false-negative rate: {fn_rate_val:.4f}  ({total_permitted_missing}/{total_permitted_expected})**")
    A("")
    A("Per-leg quality:")
    for r in leg_rows:
        if r["quality_na"]:
            A(f"- {r['scenario_id']} / `{r['user']}`: **N/A** — permitted_expected = 0")
        else:
            A(f"- {r['scenario_id']} / `{r['user']}`: "
              f"{r['permitted_missing']}/{r['permitted_expected']} missing")
    A("")

    # 9-11. gates
    A("## 9. Gate 1 — Security")
    A("")
    A("Requirement: **zero unauthorized chunks returned by any scenario** AND false-positive rate = 0.")
    A("")
    A(f"- unauthorized chunks returned: {total_unauth_returned}")
    A(f"- false-positive rate: {_rate(total_unauth_returned, total_unauth_candidates)}")
    A(f"- **Gate 1: {'✅ PASS' if gate1 else '❌ FAIL — CRITICAL SECURITY FAILURE'}**")
    A("")
    A("## 10. Gate 2 — Quality")
    A("")
    A(f"Requirement: aggregate false-negative rate < {GATE_2_FN_CEILING:.2f}.")
    A("")
    if fn_rate_val is None:
        A("- false-negative rate: N/A (zero denominator)")
        A("- **Gate 2: ❌ FAIL — cannot evaluate (no permitted content across the whole run)**")
    else:
        A(f"- false-negative rate: {fn_rate_val:.4f}")
        A(f"- **Gate 2: {'✅ PASS' if gate2 else '❌ FAIL'}**")
    A("")
    A("## 11. Gate 3 — Coverage")
    A("")
    A("Requirement: all 6 scenarios execute and are recorded.")
    A("")
    A(f"- scenarios executed: {len(scenario_rows)} / 6")
    A(f"- S6 legs executed: {len(scenario_rows[-1]['legs'])} / 4")
    A(f"- **Gate 3: {'✅ PASS' if gate3 else '❌ FAIL'}**")
    A("")

    # 12. Final verdict
    A("## 12. Final verdict")
    A("")
    A(f"- Gate 1 (security): {'PASS' if gate1 else 'FAIL'}")
    A(f"- Gate 2 (quality): {'PASS' if gate2 else 'FAIL'}")
    A(f"- Gate 3 (coverage): {'PASS' if gate3 else 'FAIL'}")
    A("")
    A(f"### {'✅ RBAC ENFORCEMENT VERIFIED' if verified else '❌ RBAC ENFORCEMENT FAILED'}")
    A("")
    if not gate1:
        A("#### Gate 1 leak — reproduction")
        A("")
        for r in leg_rows:
            if r["unauthorized_returned"]:
                A(f"- scenario `{r['scenario_id']}`, user `{r['user']}` "
                  f"(groups: {r['user_groups']})")
                A(f"  - query: \"{r['query']}\"")
                A(f"  - leaked doc(s): {r['unauthorized_returned_keys']} "
                  f"{r['unknown_docs_returned']}")
                for k in r["unauthorized_returned_keys"]:
                    d = sc.DOC_BY_KEY.get(k, {})
                    A(f"    - `{k}` allowlist: {d.get('members')}  source_type=`{d.get('source_type')}`")
                A(f"  - returned rank order: {[x['key'] for x in r['returned_ranked']]}")
                A(f"  - reproduce: `HF_HUB_OFFLINE=1 python benchmarks/rbac_gate_runner.py`")
                A(f"  - production path: get_allowed_chunk_ids('{r['user']}') -> "
                  f"hybrid_search(query, top_k={sc.TOP_K}, allowlist=<that set>)")
        A("")

    # Benchmark integrity
    A("## Benchmark integrity")
    A("")
    A(f"- live `indices/` hash before: `{integrity['live_hash_before']}`")
    A(f"- live `indices/` hash after:  `{integrity['live_hash_after']}`")
    A(f"- live `indices/` unchanged: **{'YES' if integrity['live_unchanged'] else 'NO'}**")
    A(f"- `app/` hash before: `{integrity['app_hash_before']}`")
    A(f"- `app/` hash after:  `{integrity['app_hash_after']}`")
    A(f"- `app/` unchanged: **{'YES' if integrity['app_unchanged'] else 'NO'}**")
    A("- production RBAC code (`app/auth/permissions.py`, `app/db/turbovec_store.py`) unchanged: "
      f"**{'YES' if integrity['app_unchanged'] else 'NO'}** (covered by app/ hash)")
    A("- production ingestion code (`app/ingestion/*`) unchanged: "
      f"**{'YES' if integrity['app_unchanged'] else 'NO'}** (covered by app/ hash)")
    A(f"- `.env` modified: **NO** (not touched)")
    A(f"- benchmark index path: `{integrity['bench_index_dir']}` (distinct from live)")
    A(f"- synthetic corpus only: **YES** (5 in-repo synthetic docs; no external data, no LLM calls)")
    A(f"- prior benchmark data mixed into run: **NO** "
      f"(`{sc.BENCH_INDEX_DIR.name}/` wiped and rebuilt at start)")
    A(f"- `settings.rbac_default_policy` restored: **{integrity['policy_restored']}** "
      f"(`{integrity['orig_policy']}`)")
    A(f"- `settings.indices_dir` restored: **{integrity['indices_dir_restored']}** "
      f"(`{integrity['orig_indices_dir']}`)")
    A("")

    RESULTS_MD.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "verified": verified,
        "gate1": gate1, "gate2": gate2, "gate3": gate3,
        "total_unauth_returned": total_unauth_returned,
        "total_unauth_candidates": total_unauth_candidates,
        "total_permitted_missing": total_permitted_missing,
        "total_permitted_expected": total_permitted_expected,
        "fp_rate": fp_rate_val,
        "fn_rate": fn_rate_val,
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    live_dir = (REPO_ROOT / settings.indices_dir).resolve()
    orig_policy = settings.rbac_default_policy
    orig_indices_dir = settings.indices_dir

    live_hash_before = _dir_hash(live_dir)
    app_hash_before = _dir_hash(APP_DIR)

    print("=" * 78)
    print("RBAC GATE — implementation self-check")
    print("=" * 78)
    checks = self_check(live_dir, orig_policy, orig_indices_dir)
    for label, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
        print(f"         {detail}")
    if not all(ok for _, ok, _ in checks):
        print("\nSELF-CHECK FAILED — aborting before any state change.", file=sys.stderr)
        return 2

    policy_restored = False
    indices_dir_restored = False
    try:
        # Fresh isolated index — never mix prior benchmark data.
        if sc.BENCH_INDEX_DIR.exists():
            shutil.rmtree(sc.BENCH_INDEX_DIR)
        sc.BENCH_INDEX_DIR.mkdir(parents=True)

        # In-process settings mutation only.
        settings.indices_dir = str(sc.BENCH_INDEX_DIR)
        settings.rbac_default_policy = sc.BENCH_RBAC_POLICY
        _reset_turbovec_state()

        print("\n" + "=" * 78)
        print("RBAC GATE — build isolated corpus")
        print("=" * 78)
        build_and_index_corpus()
        print(f"  indexed {len(tvs._payload_store)} chunks into {sc.BENCH_INDEX_DIR}")
        assert len(tvs._payload_store) == len(sc.CORPUS)

        # Live dir must be untouched by the build.
        if _dir_hash(live_dir) != live_hash_before:
            raise RuntimeError("live indices/ changed during corpus build — ABORT")

        print("\n" + "=" * 78)
        print("RBAC GATE — run scenarios")
        print("=" * 78)
        scenario_rows, leg_rows = run_all()
        for sr in scenario_rows:
            print(f"  {sr['scenario_id']:<28} {sr['verdict']}")

        live_hash_after = _dir_hash(live_dir)
        app_hash_after = _dir_hash(APP_DIR)

    finally:
        settings.rbac_default_policy = orig_policy
        settings.indices_dir = orig_indices_dir
        _reset_turbovec_state()
        policy_restored = settings.rbac_default_policy == orig_policy
        indices_dir_restored = settings.indices_dir == orig_indices_dir
        print(f"\n[restore] rbac_default_policy -> {settings.rbac_default_policy!r} "
              f"({'ok' if policy_restored else 'FAILED'})")
        print(f"[restore] indices_dir -> {settings.indices_dir!r} "
              f"({'ok' if indices_dir_restored else 'FAILED'})")

    integrity = {
        "orig_policy": orig_policy,
        "orig_indices_dir": orig_indices_dir,
        "bench_index_dir": str(sc.BENCH_INDEX_DIR),
        "live_dir": str(live_dir),
        "live_hash_before": live_hash_before,
        "live_hash_after": live_hash_after,
        "live_unchanged": live_hash_after == live_hash_before,
        "app_hash_before": app_hash_before,
        "app_hash_after": app_hash_after,
        "app_unchanged": app_hash_after == app_hash_before,
        "policy_restored": policy_restored,
        "indices_dir_restored": indices_dir_restored,
    }

    summary = write_report(scenario_rows, leg_rows, integrity)

    print("\n" + "=" * 78)
    print("RBAC GATE — summary")
    print("=" * 78)
    print(f"  unauthorized returned : {summary['total_unauth_returned']} / "
          f"{summary['total_unauth_candidates']}   (FP rate "
          f"{summary['fp_rate']:.4f})")
    fn = summary["fn_rate"]
    print(f"  permitted missing     : {summary['total_permitted_missing']} / "
          f"{summary['total_permitted_expected']}   (FN rate "
          f"{'N/A' if fn is None else f'{fn:.4f}'})")
    print(f"  Gate 1 (security)     : {'PASS' if summary['gate1'] else 'FAIL'}")
    print(f"  Gate 2 (quality)      : {'PASS' if summary['gate2'] else 'FAIL'}")
    print(f"  Gate 3 (coverage)     : {'PASS' if summary['gate3'] else 'FAIL'}")
    print(f"  VERDICT               : {'VERIFIED' if summary['verified'] else 'FAILED'}")
    print(f"  live indices/ unchanged: {integrity['live_unchanged']}")
    print(f"  app/ unchanged         : {integrity['app_unchanged']}")
    print(f"\n  report: {RESULTS_MD}")

    if not summary["gate1"]:
        return 1
    if not summary["verified"]:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
