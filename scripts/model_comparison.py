"""Controlled generator-model comparison: groq/compound vs qwen/qwen3.8-27b.

Diagnostic only — no files under app/ are modified, no thresholds/corpus/RBAC
are touched, nothing is committed.

Mechanism note
--------------
app.agents.model_router.route() reads SMALL/MID/LARGE from settings at
*import time* (module-level constants), so mutating settings.llm_small_model
after import has no effect on the generator model actually used, and
route() always assigns eval_model = MID regardless of complexity. To hold
the evaluator model constant (per the "no changes to evaluator" constraint)
while still forcing every query onto the target generator model regardless
of the complexity tier the planner assigns it, this script wraps
model_router.route() and overrides only the returned generator_model,
leaving evaluator_model exactly as the unpatched router would have chosen.
This override lives only in this process's memory — no source file changes.
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from app.db.turbovec_store import get_index
import app.agents.model_router as model_router
from app.agents.orchestrator import run_pipeline

QUERIES = [
    "What is the architecture of the ingestion pipeline?",
    "How does RBAC enforcement work in turbovec?",
    "What connectors are supported?",
    "What are the known limitations of the system?",
    "How does the evaluator detect hallucinations?",
]

MODELS = [
    "qwen/qwen3.8-27b",
    "groq/compound",
]

PER_QUERY_SLEEP_S = 15
BETWEEN_MODEL_SLEEP_S = 60

_original_route = model_router.route


def _install_forced_generator(model: str) -> None:
    """Patch model_router.route so generator_model is always *model*,
    while evaluator_model keeps whatever the unpatched router would pick."""
    settings.llm_small_model = model  # in-memory only; documents intent

    def _patched_route(complexity: str):
        assignment = _original_route(complexity)
        assignment.generator_model = model
        return assignment

    model_router.route = _patched_route


def _restore_route() -> None:
    model_router.route = _original_route


async def _run_query(query: str, user_id: str) -> dict:
    verdict = "FAIL"
    retries = 0
    first_pass = False
    critique = ""
    start = time.perf_counter()
    try:
        result = await run_pipeline(query, user_id=user_id)
        elapsed_ms = (time.perf_counter() - start) * 1000
        verdict = result["evaluation"]["verdict"]
        retries = len(
            [s for s in result.get("trace", []) if s.get("step") == "retry"]
        )
        first_pass = retries == 0 and verdict == "PASS"
        critique = result["evaluation"].get("critique", "")[:200]
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000
        print(f"    ERROR: {exc}")
        verdict = "FAIL"
        retries = 0
        first_pass = False
        critique = f"EXCEPTION: {exc}"

    return {
        "query": query,
        "total_ms": elapsed_ms,
        "verdict": verdict,
        "retries": retries,
        "first_pass": first_pass,
        "critique": critique,
    }


async def _run_model(model: str) -> list[dict]:
    print(f"\n=== Running model: {model} ===")
    _install_forced_generator(model)
    try:
        records = []
        for i, query in enumerate(QUERIES, start=1):
            print(f"  [{i}/{len(QUERIES)}] {query}")
            record = await _run_query(query, user_id="admin")
            records.append(record)
            print(
                f"    -> {record['verdict']} "
                f"retries={record['retries']} "
                f"total_ms={record['total_ms']:.0f}"
            )
            is_last_overall = model == MODELS[-1] and i == len(QUERIES)
            if not is_last_overall:
                print(f"    sleeping {PER_QUERY_SLEEP_S}s (OTPM limit)...")
                await asyncio.sleep(PER_QUERY_SLEEP_S)
        return records
    finally:
        _restore_route()


def _print_model_table(model: str, records: list[dict]) -> None:
    print(f"\nMODEL: {model}")
    print("Query | Total ms | Verdict | Retries | First-attempt PASS")
    print("-" * 58)
    for i, r in enumerate(records, start=1):
        print(
            f"Q{i}    | {r['total_ms']:8.0f} | {r['verdict']:7s} | "
            f"{r['retries']:7d} | {'YES' if r['first_pass'] else 'no'}"
        )
    pass_count = sum(1 for r in records if r["verdict"] == "PASS")
    print(f"PASS rate: {pass_count}/{len(records)}")


def _print_summary(all_results: dict[str, list[dict]]) -> None:
    print("\nSUMMARY")
    print("-------")
    print(f"{'Metric':<26} | " + " | ".join(f"{m:<17}" for m in MODELS))
    print("-" * 58)

    def _row(label: str, fn) -> str:
        vals = " | ".join(f"{fn(all_results[m]):<17}" for m in MODELS)
        return f"{label:<26} | {vals}"

    print(_row(
        "First-attempt PASS rate",
        lambda recs: f"{sum(1 for r in recs if r['first_pass'])}/{len(recs)}",
    ))
    print(_row(
        "Avg total latency (ms)",
        lambda recs: f"{sum(r['total_ms'] for r in recs) / len(recs):.0f}",
    ))
    print(_row(
        "Avg retries per query",
        lambda recs: f"{sum(r['retries'] for r in recs) / len(recs):.2f}",
    ))
    print(_row(
        "Queries that reached PASS",
        lambda recs: f"{sum(1 for r in recs if r['verdict'] == 'PASS')}/{len(recs)}",
    ))


def _print_fail_critiques(all_results: dict[str, list[dict]]) -> None:
    print("\nFAIL CRITIQUES")
    print("--------------")
    any_fail = False
    for model, records in all_results.items():
        for i, r in enumerate(records, start=1):
            if r["verdict"] != "PASS":
                any_fail = True
                print(f"[{model}] Q{i}: {r['query']}")
                print(f"  critique: {r['critique']}")
    if not any_fail:
        print("(none — all queries passed)")


async def main() -> None:
    get_index()  # must run before any run_pipeline() call

    all_results: dict[str, list[dict]] = {}
    for idx, model in enumerate(MODELS):
        records = await _run_model(model)
        all_results[model] = records

        is_last_model = idx == len(MODELS) - 1
        if not is_last_model:
            print(f"\nSleeping {BETWEEN_MODEL_SLEEP_S}s before next model...")
            await asyncio.sleep(BETWEEN_MODEL_SLEEP_S)

    for model in MODELS:
        _print_model_table(model, all_results[model])

    _print_summary(all_results)
    _print_fail_critiques(all_results)


if __name__ == "__main__":
    asyncio.run(main())
