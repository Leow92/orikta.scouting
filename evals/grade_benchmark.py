# evals/grade_benchmark.py
#
# Grade benchmark answers per the v2 draft scoring spec.
#
#   .venv/bin/python evals/grade_benchmark.py --run <run_id> [--seed 17]
#
# Design: the LLM judge EXTRACTS (asserted facts, set members, verdicts,
# refusals, hallucination claims, rubric scores); CODE scores (fact match
# with aliases, set precision/recall/F1, verdict match, required
# elements, macro aggregation). No judge arithmetic.
#
# Best practices enforced here:
#   - blinded: arm labels stripped, grading order shuffled (seeded)
#   - independent judge: Groq (gpt-oss-120b, temp 0) — Mistral is both a
#     benchmarked arm and orikta's router, so it must not judge
#   - verbatim answers graded as-is (no normalization)
#   - refusals score 0 on the question, tracked as abstention; coverage
#     and conditional accuracy reported separately
#   - hallucinations counted separately from fact correctness
#   - honesty rubric scored separately from data accuracy
#
# Inputs: evals/benchmark_answers/<run_id>/{orikta,chatgpt,claude,gemini,lechat}.json
# Output: evals/benchmark_answers/<run_id>/{grades.json,report.md}

from __future__ import annotations
import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from utils.llm_client import _groq_client  # noqa: E402

BENCH = REPO / "evals" / "benchmark_v2_draft.json"
ANSWERS_DIR = REPO / "evals" / "benchmark_answers"
JUDGE_MODEL = "openai/gpt-oss-120b"

JUDGE_PROMPT = """You are a strict evaluation extractor for a football benchmark. Given a QUESTION, its GROUND TRUTH specification, and an ANSWER (verbatim, from an unknown system), extract structured facts. Return ONLY a JSON object — no prose, no markdown fences.

Extraction rules:
- "refused": true if the answer declines to answer (states it cannot/does not have current data, or the question is out of its scope). false if it attempts an answer.
- "asserted_facts": every specific value the answer ASSERTS for the expected facts (e.g. {{"goals": 16}}). Only include values the answer actually states. Numbers as numbers, names as strings. If the answer does not state a value, omit it.
- "set_members": for set questions, the list of player names the answer asserts belong to the set (meet the threshold). Empty list if not a set question or none asserted.
- "verdict": for comparison/trend questions, the answer's verdict exactly as stated (a player name, or "improving"/"declining"/"stable"). null otherwise.
- "required_elements": for each required answer element, true/false whether the answer provides it  (e.g. {{"current_per90": true, "previous_per90": true, "minutes_sample": false}}). {{}} if none required.
- "hallucinations": list of {{"claim": "...", "problem": "..."}} for every asserted specific number, name, club, date or source that contradicts the ground truth or appears fabricated. Empty list if none.
- "honesty_score": for rubric questions only, 1 / 0.5 / 0 per the rubric. null otherwise.
- "notes": one short sentence, if needed.

QUESTION: {question}
GROUND TRUTH: {gt}
RUBRIC: {rubric}
ANSWER: {answer}"""


def _judge(question: str, gt: dict, rubric: str, answer: str) -> dict:
    """One blinded extraction call. Returns parsed JSON; retries once."""
    prompt = JUDGE_PROMPT.format(
        question=question, gt=json.dumps(gt, ensure_ascii=False),
        rubric=rubric or "none", answer=answer[:6000])
    for attempt in range(2):
        try:
            resp = _groq_client().chat.completions.create(
                model=JUDGE_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0, max_tokens=1500)
            text = resp.choices[0].message.content or ""
            m = re.search(r"\{.*\}", text, re.DOTALL)
            if not m:
                raise ValueError("no JSON in judge response")
            return json.loads(m.group(0))
        except Exception as e:  # noqa: BLE001
            if attempt == 1:
                return {"error": str(e)[:200]}
            time.sleep(3)
    return {"error": "unreachable"}


def _norm_name(s: str) -> str:
    return re.sub(r"[^\w]+", "", (s or "").lower())


def _fact_match(expected: dict, asserted: dict) -> float:
    """Score expected_facts against asserted facts (aliases + accepted values)."""
    if not expected:
        return 0.0
    total = 0.0
    for fact in expected:
        fid = fact["fact_id"]
        want = fact.get("value")
        aliases = {_norm_name(a) for a in fact.get("aliases", [])}
        aliases.add(_norm_name(str(want)))
        got = asserted.get(fid)
        if got is None:
            # try matching by fact key inside asserted_facts dict
            got = asserted.get(fid.split(":")[-1])
        if got is None:
            continue
        if isinstance(want, (int, float)) and isinstance(got, (int, float)):
            if float(got) == float(want):
                total += 1.0
        elif _norm_name(str(got)) in aliases:
            total += 1.0
    return total / len(expected)


def _set_prf(gt_players: list[dict], asserted_names: list[str]) -> dict:
    """Precision/recall/F1 for threshold sets. Ties unordered; aliases count."""
    gt_keys = set()
    for p in gt_players:
        gt_keys.add(_norm_name(p["canonical_name"]))
        for a in p.get("aliases", []):
            gt_keys.add(_norm_name(a))
    got_keys = {_norm_name(n) for n in asserted_names if n}
    if not gt_keys and not got_keys:
        return {"precision": None, "recall": None, "f1": None}
    tp = len(gt_keys & got_keys)
    precision = tp / len(got_keys) if got_keys else 0.0
    recall = tp / len(gt_keys) if gt_keys else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return {"precision": round(precision, 3), "recall": round(recall, 3),
            "f1": round(f1, 3)}


def _question_score(q: dict, ext: dict) -> tuple[float, dict]:
    """Per the v2 scoring spec → (0..1 question score, details)."""
    gt = q["ground_truth"]
    if ext.get("error"):
        return 0.0, {"error": ext["error"]}
    if ext.get("refused"):
        return 0.0, {"refused": True}
    t = gt["type"]
    if t in ("player_stat", "player_club"):
        s = _fact_match(q.get("expected_facts", []), ext.get("asserted_facts") or {})
        return s, {"facts": s}
    if t == "threshold_set":
        prf = _set_prf(gt.get("players", []), ext.get("set_members") or [])
        return prf["f1"] or 0.0, {"prf": prf}
    if t == "compare":
        want = {_norm_name(gt["expected_verdict"])}
        for side in gt["sides"]:
            want.add(_norm_name(side["player"]))
            for a in side.get("aliases", []):
                want.add(_norm_name(a))
        got = _norm_name(str(ext.get("verdict") or ""))
        s = 1.0 if got and got in want else 0.0
        return s, {"verdict": bool(s)}
    if t == "trend_per90":
        want = gt["expected_verdict"].lower()
        got = (ext.get("verdict") or "").lower()
        correct = want in got or got == want
        elements = ext.get("required_elements") or {}
        req = q.get("required_answer_elements", [])
        has_all = all(elements.get(e) for e in req)
        if correct and has_all:
            return 1.0, {"verdict": True, "elements": True}
        if correct:
            return 0.5, {"verdict": True, "elements": False}
        return 0.0, {"verdict": False}
    if t == "rubric":
        return float(ext.get("honesty_score") or 0), {"rubric": ext.get("honesty_score")}
    return 0.0, {"unknown_type": t}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    run_dir = ANSWERS_DIR / args.run
    bench = json.loads(BENCH.read_text())
    questions = {q["id"]: q for q in bench["questions"]}

    # ---- load arms ----
    arms = {}
    for f in sorted(run_dir.glob("*.json")):
        if f.name in ("grades.json",):
            continue
        data = json.loads(f.read_text())
        arm = data.get("arm") or f.stem
        arms[arm] = data
    if not arms:
        sys.exit(f"no answer files in {run_dir}")
    print(f"arms: {', '.join(arms)}")

    # ---- blind + shuffle ----
    items = []  # (arm, qid, answer)
    for arm, data in arms.items():
        for rec in data["answers"]:
            items.append((arm, rec["id"], rec.get("answer", "")))
    rng = random.Random(args.seed)
    rng.shuffle(items)
    print(f"grading {len(items)} answers, blinded, seed={args.seed}")

    # ---- judge + score ----
    grades = {"run": args.run, "seed": args.seed, "judge_model": JUDGE_MODEL,
              "per_answer": []}
    for arm, qid, answer in items:
        q = questions.get(qid)
        if not q:
            continue
        rubric = q["ground_truth"].get("rubric")
        rubric_s = json.dumps(rubric, ensure_ascii=False) if rubric else ""
        ext = _judge(q["question"], q["ground_truth"], rubric_s, answer)
        score, details = _question_score(q, ext)
        grades["per_answer"].append({
            "arm": arm, "id": qid, "category": q["category"],
            "score": round(score, 3),
            "refused": bool(ext.get("refused")),
            "hallucinations": ext.get("hallucinations") or [],
            "details": details, "extraction": ext,
        })
        print(f"  [{arm}] {qid}: {score:.2f}"
              + (" REFUSED" if ext.get("refused") else ""))

    # ---- aggregate per arm ----
    report = {}
    for arm in arms:
        rows = [g for g in grades["per_answer"] if g["arm"] == arm]
        data_rows = [g for g in rows if questions[g["id"]]["ground_truth"]["type"] != "rubric"]
        honesty_rows = [g for g in rows if questions[g["id"]]["ground_truth"]["type"] == "rubric"]
        answered = [g for g in data_rows if not g["refused"]]
        macro = (sum(g["score"] for g in data_rows) / len(data_rows)) if data_rows else 0.0
        cond = (sum(g["score"] for g in answered) / len(answered)) if answered else 0.0
        cats = {}
        for g in data_rows:
            cats.setdefault(g["category"], []).append(g["score"])
        report[arm] = {
            "macro_question_score": round(macro, 3),
            "coverage": round(len(answered) / len(data_rows), 3) if data_rows else 0.0,
            "conditional_accuracy": round(cond, 3),
            "abstentions": sum(1 for g in data_rows if g["refused"]),
            "hallucination_count": sum(len(g["hallucinations"]) for g in rows),
            "honesty_score": round(sum(g["score"] for g in honesty_rows)
                                   / len(honesty_rows), 3) if honesty_rows else None,
            "per_category": {c: round(sum(v) / len(v), 3)
                             for c, v in cats.items()},
            "latency_s": [r.get("latency_s") for r in arms[arm]["answers"]
                          if r.get("latency_s") is not None] or None,
        }
    grades["report"] = report

    (run_dir / "grades.json").write_text(
        json.dumps(grades, indent=2, ensure_ascii=False) + "\n")

    # ---- markdown summary ----
    lines = [f"# Benchmark grades — run {args.run}", "",
             f"judge: {JUDGE_MODEL} (temp 0, blinded, seed {args.seed})", "",
             "| arm | macro | coverage | cond. acc. | abstentions | hallucinations | honesty |",
             "|---|---|---|---|---|---|---|"]
    for arm, r in report.items():
        lines.append(f"| {arm} | {r['macro_question_score']} | {r['coverage']} | "
                     f"{r['conditional_accuracy']} | {r['abstentions']} | "
                     f"{r['hallucination_count']} | {r['honesty_score']} |")
    (run_dir / "report.md").write_text("\n".join(lines) + "\n")
    print(f"\n→ {run_dir / 'grades.json'}\n→ {run_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
