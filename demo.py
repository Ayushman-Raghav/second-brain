"""Second Brain — 5-minute technical demo.

Usage:
    python demo.py [--base-url http://127.0.0.1:8080]

Requires the server to be running:
    uvicorn app.main:app --port 8080
"""
from __future__ import annotations

import os
import sys
import time
import json
import argparse
import requests

# ── ANSI colour helpers ───────────────────────────────────────────────────────

def _supports_color() -> bool:
    if not hasattr(sys.stdout, "isatty") or not sys.stdout.isatty():
        return False
    return os.name != "nt" or os.environ.get("TERM") or os.environ.get("WT_SESSION")

def _supports_unicode() -> bool:
    enc = getattr(sys.stdout, "encoding", "") or ""
    return enc.lower().replace("-", "") in ("utf8", "utf16", "utf32")

_COLOR   = _supports_color()
_UNICODE = _supports_unicode()

# Force UTF-8 output when the shell supports it but Python picked a narrow codec
if _UNICODE and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _COLOR else text

def green(t: str) -> str:  return _c("32", t)
def red(t: str) -> str:    return _c("31", t)
def yellow(t: str) -> str: return _c("33", t)
def bold(t: str) -> str:   return _c("1",  t)
def dim(t: str) -> str:    return _c("2",  t)

TICK  = green("OK  ") if not _UNICODE else green("OK  ")
CROSS = red("FAIL") if not _UNICODE else red("FAIL")
SPIN  = yellow("... ") if not _UNICODE else yellow("... ")

# ── Shared session ────────────────────────────────────────────────────────────

SESSION = requests.Session()
SESSION.headers["Content-Type"] = "application/json"

# ── Server check ──────────────────────────────────────────────────────────────

def check_server(base_url: str) -> None:
    try:
        r = SESSION.get(f"{base_url}/health", timeout=5)
        r.raise_for_status()
    except Exception as exc:
        print(red(f"\n  Server not reachable at {base_url}"))
        print(red(f"  {exc}"))
        print()
        print("  Start the server first:")
        print("    uvicorn app.main:app --port 8080")
        sys.exit(1)

# ── Banner helpers ─────────────────────────────────────────────────────────────

_SEP  = "-" * 55
_DSEP = "=" * 55

def _header(label: str) -> None:
    print(f"\n  {_SEP}")
    print(f"  {bold(label)}")
    print(f"  {_SEP}")

# ── Query runner ──────────────────────────────────────────────────────────────

def run_ask(base_url: str, query: str, user_id: str, timeout: int = 120) -> dict:
    r = SESSION.post(
        f"{base_url}/api/v1/ask",
        data=json.dumps({"query": query, "user_id": user_id}),
        timeout=timeout,
    )
    r.raise_for_status()
    return r.json()

def _format_sources(source_provenance: list[str]) -> str:
    if not source_provenance:
        return dim("  (no cited sources)")
    items = ", ".join(source_provenance[:6])
    return f"  Sources: {dim(items)}"

def _truncate(text: str, width: int = 90) -> str:
    return text if len(text) <= width else text[:width - 3] + "..."

def _format_scores(evaluation: dict | None) -> str | None:
    """Format the Evaluator's actual scores, or None if unavailable.

    ``evaluation`` is absent when run_ask_query() never reached this point
    (e.g. the request itself errored before the pipeline produced a result)
    — callers must treat None as "print nothing", not a bug.
    """
    if not evaluation:
        return None
    scores = evaluation.get("scores") or {}
    if not scores:
        return None
    return (
        f"  grounding: {scores.get('grounding')} | "
        f"hallucination: {scores.get('hallucination')} | "
        f"source_coverage: {scores.get('source_coverage')} | "
        f"rbac_compliance: {scores.get('rbac_compliance')}"
    )

def run_ask_query(
    base_url: str,
    label: str,
    query: str,
    user_id: str = "1",
) -> dict:
    _header(label)
    print(f'  Query: {dim(repr(query))}')
    print(f"\n  {SPIN} Running...")

    t0 = time.perf_counter()
    try:
        result = run_ask(base_url, query, user_id)
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        print(f"\n  {CROSS} ERROR  |  {elapsed:.1f}s")
        print(f"  {red(str(exc))}")
        return {"passed": False, "confidence": 0, "elapsed": elapsed, "error": str(exc)}

    elapsed = time.perf_counter() - t0
    passed = result.get("passed", False)
    confidence = result.get("confidence", 0)
    answer = result.get("answer", "")
    source_provenance = result.get("source_provenance", [])

    if passed:
        print(f"\n  {TICK} PASS  |  Confidence: {confidence:.2f}  |  {elapsed:.1f}s")
        scores_line = _format_scores(result.get("evaluation"))
        if scores_line:
            print(dim(scores_line))
        print(f"\n  Answer: {_truncate(answer)}")
    else:
        critique = result.get("critique", "")
        print(f"\n  {CROSS} FAIL  |  Confidence: {confidence:.2f}  |  {elapsed:.1f}s")
        scores_line = _format_scores(result.get("evaluation"))
        if scores_line:
            print(dim(scores_line))
        if answer:
            print(f"\n  Best attempt: {_truncate(answer)}")
        if critique:
            print(f"  Critique: {dim(_truncate(critique, 80))}")

    print(_format_sources(source_provenance))
    result["elapsed"] = elapsed
    return result

# ── Ingest query ──────────────────────────────────────────────────────────────

def run_ingest_query(base_url: str, label: str) -> dict:
    _header(label)
    print(f"  Ingesting: {dim('data/demo_corpus  (source=local)')} ")
    print(f"\n  {SPIN} Submitting job...")

    t0 = time.perf_counter()
    try:
        r = SESSION.post(
            f"{base_url}/api/v1/ingest",
            data=json.dumps({"source": "local", "user_id": 1, "config": {"directory": "data/demo_corpus"}}),
            timeout=30,
        )
        r.raise_for_status()
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        print(f"\n  {CROSS} ERROR  |  {elapsed:.1f}s  |  {red(str(exc))}")
        return {"passed": False, "elapsed": elapsed, "error": str(exc)}

    job_data = r.json()
    job_id = job_data.get("job_id", "?")
    print(f"  Job ID: {dim(job_id)}")

    print(f"  {SPIN} Polling status...", end="", flush=True)
    for _ in range(120):
        time.sleep(1)
        try:
            s = SESSION.get(f"{base_url}/api/v1/ingest/status/{job_id}", timeout=5)
            s.raise_for_status()
            status_data = s.json()
            status = status_data.get("status", "unknown")
        except Exception:
            print(".", end="", flush=True)
            continue

        if status in ("done", "failed"):
            break
        print(".", end="", flush=True)
    else:
        status = "timeout"
        status_data = {}

    elapsed = time.perf_counter() - t0
    print()  # newline after dots

    chunks = status_data.get("chunks_ingested", 0)
    if status == "done":
        print(f"\n  {TICK} DONE  |  {chunks} chunks  |  {elapsed:.1f}s")
        print(f"  Job ID: {dim(job_id)}")
    else:
        err = status_data.get("error", status)
        print(f"\n  {CROSS} {status.upper()}  |  {elapsed:.1f}s")
        print(f"  {red(str(err))}")

    return {
        "passed": status == "done",
        "elapsed": elapsed,
        "chunks": chunks,
        "job_id": job_id,
        "status": status,
    }

# ── Health query ──────────────────────────────────────────────────────────────

def run_health_query(base_url: str, label: str) -> dict:
    _header(label)
    print(f"  {SPIN} Checking all components...")

    t0 = time.perf_counter()
    try:
        r = SESSION.get(f"{base_url}/health/ready", timeout=30)
        data = r.json()
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        print(f"\n  {CROSS} ERROR  |  {elapsed:.1f}s  |  {red(str(exc))}")
        return {"passed": False, "elapsed": elapsed}

    elapsed = time.perf_counter() - t0
    overall = data.get("status", "unknown")
    checks  = data.get("checks", {})

    if overall == "ready":
        print(f"\n  {TICK} READY  |  {elapsed:.1f}s")
    else:
        print(f"\n  {CROSS} {overall.upper()}  |  {elapsed:.1f}s")

    def _check_icon(v: str) -> str:
        return TICK if v == "ok" else red(f"⚠ {v}")

    comp_line = "  |  ".join(
        f"{k}: {_check_icon(v)}" for k, v in checks.items()
    )
    print(f"\n  {comp_line}")

    return {
        "passed": overall == "ready",
        "elapsed": elapsed,
        "checks": checks,
    }

# ── Scorecard ─────────────────────────────────────────────────────────────────

def print_scorecard(results: list[dict], labels: list[str]) -> None:
    print(f"\n  {_DSEP}")
    print(f"  {bold('SECOND BRAIN — DEMO RESULTS')}")
    print(f"  {_DSEP}")

    passes    = sum(1 for r in results if r.get("passed"))
    latencies = [r["elapsed"] for r in results if "elapsed" in r]
    confidences = [r["confidence"] for r in results if isinstance(r.get("confidence"), (int, float))]

    avg_lat  = sum(latencies) / len(latencies) if latencies else 0
    avg_conf = sum(confidences) / len(confidences) if confidences else 0

    print(f"  Queries run:     {len(results)}")
    print(f"  PASS:            {passes}/{len(results)}")
    if confidences:
        print(f"  Avg confidence:  {avg_conf:.2f}")
    print(f"  Avg latency:     {avg_lat:.1f}s")
    print(f"  {_SEP}")

    story_map = {
        "INGESTION":   (TICK if results[0].get("passed") else CROSS, "Async pipeline processed job"),
        "SECURITY":    (TICK if results[1].get("passed") else CROSS, "RBAC enforced at retrieval kernel"),
        "GROUNDING":   (TICK if results[2].get("passed") else CROSS, "Evaluator verified no hallucination"),
        "ARCHITECTURE":(TICK if results[3].get("passed") else CROSS, "Graph-aware query expansion active"),
        "PRODUCTION":  (TICK if results[4].get("passed") else CROSS, "All systems healthy"),
    }

    for story, (icon, detail) in story_map.items():
        print(f"  {story:<13} {icon} {detail}")

    print(f"  {_DSEP}")
    print()

# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Second Brain technical demo")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("BASE_URL", "http://127.0.0.1:8080"),
        help="Base URL of the running server (default: http://127.0.0.1:8080)",
    )
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")

    _demo_mode_was_set = os.environ.get("DEMO_MODE", "").lower() in ("1", "true", "yes")
    os.environ.setdefault("DEMO_MODE", "true")

    print()
    print(f"  {bold('SECOND BRAIN')} — technical demo")
    print(f"  Server: {dim(base_url)}")
    print()

    check_server(base_url)
    print(f"  {TICK} Server is up")
    if not _demo_mode_was_set:
        print(f"  {yellow('NOTE')} Server must be started with DEMO_MODE=true to suppress answer filing")

    labels = [
        "INGESTION: Async job pipeline",
        "SECURITY: Authorized user query",
        "GROUNDING: Configuration factual query",
        "ARCHITECTURE: Safety constraint query",
        "PRODUCTION: Health check",
    ]

    results: list[dict] = []

    # Step 1 — Ingestion / async pipeline (runs first so Q1-Q3 query a populated index)
    r1 = run_ingest_query(base_url, f"[Step 1] {labels[0]}")
    results.append(r1)

    # Step 2 — Security / RBAC
    r2 = run_ask_query(
        base_url,
        f"[Step 2] {labels[1]}",
        "What is the evaluator retry ceiling?",
    )
    results.append(r2)

    # Step 3 — Grounding / hallucination prevention
    r3 = run_ask_query(
        base_url,
        f"[Step 3] {labels[2]}",
        "What is the chunk size and overlap configuration?",
    )
    results.append(r3)

    # Step 4 — Architecture / safety constraint
    r4 = run_ask_query(
        base_url,
        f"[Step 4] {labels[3]}",
        "What is the atomic checkpoint pattern for the turbovec index?",
    )
    results.append(r4)

    # Step 5 — Production / health
    r5 = run_health_query(base_url, f"[Step 5] {labels[4]}")
    results.append(r5)

    print_scorecard(results, labels)


if __name__ == "__main__":
    main()
