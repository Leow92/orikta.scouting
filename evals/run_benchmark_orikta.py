# evals/run_benchmark_orikta.py
#
# Run the benchmark questions through the local orikta pipeline — the FULL
# product path (guardrails → gates → rewriter → router → tools → answer
# layer) via the HTTP API — and record verbatim answers + arm metadata
# for grading.
#
#   .venv/bin/python evals/run_benchmark_orikta.py [--base http://127.0.0.1:8000]
#
# Prerequisites:
#   - local server running on :8000 (start: .venv/bin/uvicorn server:app --port 8000)
#   - owner credentials in .env (QA_USER/QA_PASSWORD) — the anonymous trial
#     quota (5/day) cannot absorb 17 questions
# Output:
#   evals/benchmark_answers/{run_id}/orikta.json
#
# Benchmark-day discipline: run this the same day the ground truth is
# (re)captured; the answers file records timestamps for the protocol.

from __future__ import annotations
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

QUESTIONS_PATH = REPO / "evals" / "benchmark_v2_draft.json"


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True
        ).strip()
    except Exception:
        return "unknown"


def _login(base: str) -> requests.Session:
    """Owner session — bypasses the anonymous trial quota."""
    from dotenv import load_dotenv
    load_dotenv(REPO / ".env")
    import os
    user = os.getenv("QA_USER")
    password = os.getenv("QA_PASSWORD")
    if not user or not password:
        sys.exit("QA_USER/QA_PASSWORD not set (.env)")
    s = requests.Session()
    r = s.post(f"{base}/api/login", json={"user": user, "password": password},
               timeout=15)
    r.raise_for_status()
    return s


def _run_question(session: requests.Session, base: str, question: str) -> dict:
    """One question through the SSE pipeline; verbatim answer + metadata."""
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    t0 = time.perf_counter()
    answer_parts: list[str] = []
    logs: list[str] = []
    result: dict | None = None
    error: str | None = None

    with session.post(f"{base}/api/chat",
                      json={"message": question}, stream=True,
                      timeout=180) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines(decode_unicode=True):
            line = (line or "").strip()
            if not line.startswith("data: "):
                continue
            try:
                ev = json.loads(line[6:])
            except json.JSONDecodeError:
                continue
            et = ev.get("type")
            if et == "answer_delta":
                answer_parts.append(ev.get("text") or "")
            elif et == "progress":
                for lg in ev.get("logs") or []:
                    logs.append(lg.get("message", ""))
            elif et == "result":
                result = ev
            elif et == "error":
                error = ev.get("detail") or str(ev)

    finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    latency = round(time.perf_counter() - t0, 1)
    # verbatim answer: prefer the streamed deltas (exactly what the user saw)
    answer = "".join(answer_parts) or (result or {}).get("answer", "")
    return {
        "answer": answer,
        "started_at": started_at,
        "finished_at": finished_at,
        "latency_s": latency,
        "mode": (result or {}).get("mode"),
        "logs": logs,
        "error": error,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    args = ap.parse_args()

    data = json.loads(QUESTIONS_PATH.read_text())
    questions = [q for q in data["questions"]]
    run_id = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S")
    out_dir = REPO / "evals" / "benchmark_answers" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    session = _login(args.base)
    print(f"orikta arm — {len(questions)} questions → {out_dir}")

    records = []
    for q in questions:
        print(f"  [{q['id']}] ", end="", flush=True)
        rec = _run_question(session, args.base, q["question"])
        rec.update({"id": q["id"], "category": q["category"],
                    "lang": q["lang"], "question": q["question"]})
        records.append(rec)
        status = "ERROR" if rec["error"] else f"{rec['latency_s']}s"
        print(status)

    out = {
        "benchmark": data["benchmark"],
        "arm": "orikta",
        "arm_metadata": {
            "system": "orikta.scouting",
            "git_sha": _git_sha(),
            "entrypoint": f"{args.base}/api/chat (full pipeline)",
            "tools": "live API-football",
            "run_started": records[0]["started_at"] if records else None,
            "run_finished": records[-1]["finished_at"] if records else None,
        },
        "answers": records,
    }
    out_path = out_dir / "orikta.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(f"\n{len(records)} answers → {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
