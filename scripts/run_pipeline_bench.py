"""Run the 114 EnterpriseRAG-Bench Confluence questions through POST /api/v1/ask.

Appends one JSON line per question to --output and skips question_ids already
there, so an interrupted run resumes where it stopped. document_ids come from
the response's `source_provenance` (dsid_ sources of the chunks the answer
cited — uncited retrieved chunks are not returned by /ask).

Requires the server already running with DEMO_MODE=true so answers are not
filed back into the live index.
"""
import argparse, json, time, traceback
from pathlib import Path

import pandas as pd
import requests

PARQUET = r"C:\Users\ragha\.cache\huggingface\hub\datasets--onyx-dot-app--EnterpriseRAG-Bench\snapshots\69916e31c68aa5963c00248fd7f0bc12d04fd235\data\questions\test.parquet"
TIMEOUT_S = 300


def ask(server: str, question: str, user_id: str) -> dict:
    """Return the answer fields for one question; never raises."""
    rec = {"answer": "", "document_ids": [], "passed": False, "error": None}
    try:
        resp = requests.post(
            f"{server}/api/v1/ask",
            json={"query": question, "user_id": user_id, "benchmark_mode": True},
            timeout=TIMEOUT_S,
        )
        if resp.status_code != 200:
            rec["error"] = f"http_{resp.status_code}"
            return rec
        body = resp.json()
        rec["answer"] = body.get("answer", "")
        rec["document_ids"] = [s for s in body.get("source_provenance") or [] if str(s).startswith("dsid_")]
        rec["passed"] = body.get("passed")  # None means evaluator skipped
    except requests.exceptions.Timeout:
        rec["error"] = "timeout"
    except ValueError:  # requests' JSONDecodeError subclasses ValueError
        rec["error"] = "json_parse"
    except Exception as e:
        traceback.print_exc()
        rec["error"] = str(e)
    return rec


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--server", default="http://localhost:8000")
    p.add_argument("--output", default="benchmarks/results/pipeline_bench_results.jsonl")
    p.add_argument("--sleep", type=float, default=90)
    p.add_argument("--limit", type=int, default=None, help="run only the first N questions")
    p.add_argument("--user-id", default="bench_user")
    args = p.parse_args()

    df = pd.read_parquet(PARQUET)
    # source_types loads as numpy arrays, so .str on the raw column is all-NaN
    df = df[df["source_types"].astype(str).str.contains("confluence", na=False)]
    if args.limit:
        df = df.head(args.limit)
    total = len(df)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with out.open(encoding="utf-8") as f:
            done = {json.loads(line)["question_id"] for line in f if line.strip()}
    todo = df[~df["question_id"].isin(done)]
    print(f"{total} questions, {len(done & set(df['question_id']))} already done, {len(todo)} to run")

    for i, row in enumerate(todo.itertuples(), start=total - len(todo) + 1):
        start = time.monotonic()
        rec = ask(args.server, row.question, args.user_id)
        elapsed = round(time.monotonic() - start, 1)
        line = {
            "question_id": row.question_id,
            "question": row.question,
            "question_type": row.question_type,
            "answer": rec["answer"],
            "document_ids": rec["document_ids"],
            "passed": rec["passed"],
            "elapsed_s": elapsed,
            "error": rec["error"],
        }
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
        print(f"[{i}/{total}] {row.question_id} | type={row.question_type} | elapsed={elapsed}s | "
              f"passed={rec['passed']} | docs={len(rec['document_ids'])} | error={rec['error']}", flush=True)
        if i < total:
            time.sleep(args.sleep)

    ids = set(df["question_id"])
    with out.open(encoding="utf-8") as f:
        recs = [r for r in map(json.loads, filter(str.strip, f)) if r["question_id"] in ids]
    ok = [r for r in recs if r["error"] is None]
    passed = sum(r["passed"] is True for r in ok)
    failed = sum(r["passed"] is False for r in ok)
    avg = sum(r["elapsed_s"] for r in recs) / len(recs) if recs else 0.0
    print("=== DONE ===")
    print(f"Total: {len(recs)} | Answered: {len(ok)} | Errors: {len(recs) - len(ok)} | "
          f"Pass: {passed} | Fail: {failed} | Not evaluated: {len(ok) - passed - failed} | Avg elapsed: {avg:.1f}s")


if __name__ == "__main__":
    main()
