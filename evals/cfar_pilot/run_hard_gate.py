# evals/cfar_pilot/run_hard_gate.py
#
# HARD-CASE GATE — the second gate before any full dataset labeling.
#
# Scores datasets/dev_hard.json (78 hard + 12 ambiguous review cases,
# labeled BEFORE scoring, excluded from calibration and held-out) and
# reports:
#   · top-1 accuracy + confusion matrix, per boundary pair and language
#   · winning probability on correct vs incorrect predictions
#   · runner-up probability mass + saturated-score rate
#   · confidently-wrong cases (incorrect with winner ≥ 0.90)
#   · STOP check: incorrect predictions near certainty (winner ≥ 0.98)
#     mean cfar cannot abstain on them — prompt/scoring redesign required
#   · ambiguous review group: Jev's behavior, informational only
#
# Run:  cd evals/cfar_pilot && TYPESAFE_API_KEY=... python -m run_hard_gate

from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path

from jev_client import score_queries
from tool_options import TOOLS

_HERE = Path(__file__).parent
_HARD = _HERE / "datasets" / "dev_hard.json"
_ARTIFACTS = _HERE / "artifacts"

BOUNDARY_PAIRS = [("analyze", "trend"), ("analyze", "compare"),
                  ("analyze", "similar"), ("similar", "discover"),
                  ("discover", "shortlist")]
_SATURATED = 0.98          # winner at/above this = saturated score
_CONFIDENT_WRONG = 0.90    # incorrect winner at/above this = confident error


def _dist(vals: list[float]) -> str:
    if not vals:
        return "n=0"
    return (f"n={len(vals)} min={min(vals):.3f} "
            f"med={statistics.median(vals):.3f} max={max(vals):.3f}")


def main() -> None:
    cases = json.loads(_HARD.read_text())
    # label commitment: the dataset file hash, recorded before scoring
    label_hash = hashlib.sha256(_HARD.read_bytes()).hexdigest()[:16]

    hard = [c for c in cases if c["group"] == "hard"]
    amb = [c for c in cases if c["group"] == "ambiguous"]
    queries = [c["case"] for c in hard] + [c["case"] for c in amb]

    print(f"label commitment: dev_hard.json sha256={label_hash} "
          f"({len(hard)} hard, {len(amb)} ambiguous)")
    print(f"scoring {len(queries)} queries via hosted Jev…\n")
    dists = score_queries(queries)
    hard_d = dists[:len(hard)]
    amb_d = dists[len(hard):]

    expected = [c["expected_tool"] for c in hard]
    langs = [c["language"] for c in hard]
    preds = [max(d, key=d.get) for d in hard_d]
    winners = [max(d.values()) for d in hard_d]
    runners = [sorted(d.values())[-2] for d in hard_d]
    ok = [p == e for p, e in zip(preds, expected)]

    # ---- accuracy + confusion ---------------------------------------- #
    n_ok = sum(ok)
    print(f"top-1 accuracy (hard): {n_ok}/{len(hard)} ({n_ok/len(hard):.1%})")
    print("\nconfusion matrix (rows = expected, cols = predicted):")
    w = 9
    print(" " * (w + 2) + "".join(t[:w].rjust(w + 1) for t in TOOLS))
    for exp in TOOLS:
        row = [sum(1 for e, p in zip(expected, preds)
                   if e == exp and p == t) for t in TOOLS]
        print(exp[:w].ljust(w + 2) + "".join(str(c).rjust(w + 1) for c in row))

    # ---- per language ------------------------------------------------- #
    print("\nper language:")
    for lg in ("en", "fr"):
        idx = [i for i, l in enumerate(langs) if l == lg]
        k = sum(ok[i] for i in idx)
        print(f"  {lg}: {k}/{len(idx)} ({k/len(idx):.1%})")

    # ---- per boundary pair -------------------------------------------- #
    print("\nper boundary pair (errors in both directions):")
    for a, b in BOUNDARY_PAIRS:
        idx = [i for i, (e, p) in enumerate(zip(expected, preds))
               if e == a and p == b or e == b and p == a]
        status = "clean" if not idx else f"{len(idx)} error(s)"
        print(f"  {a} ↔ {b}: {status}")
        for i in idx:
            print(f"    {expected[i]}→{preds[i]}: {hard[i]['case']!r}")

    # ---- winning probability: correct vs incorrect --------------------- #
    win_ok = [winners[i] for i in range(len(hard)) if ok[i]]
    win_ko = [winners[i] for i in range(len(hard)) if not ok[i]]
    print(f"\nwinning probability, correct:   {_dist(win_ok)}")
    print(f"winning probability, incorrect: {_dist(win_ko) if win_ko else 'none'}")

    # ---- runner-up mass + saturation ----------------------------------- #
    print(f"\nrunner-up probability (all): {_dist(runners)}")
    sat = sum(1 for w_ in winners if w_ >= _SATURATED)
    print(f"saturated scores (winner ≥ {_SATURATED}): {sat}/{len(hard)} "
          f"({sat/len(hard):.1%})")

    # ---- confidently wrong --------------------------------------------- #
    cw = [i for i in range(len(hard)) if not ok[i] and winners[i] >= _CONFIDENT_WRONG]
    print(f"\nconfidently wrong (incorrect, winner ≥ {_CONFIDENT_WRONG}): {len(cw)}")
    for i in cw:
        print(f"  expected={expected[i]} predicted={preds[i]} "
              f"winner={winners[i]:.3f}: {hard[i]['case']!r}")

    # ---- STOP check ------------------------------------------------------ #
    near_certain_wrong = [i for i in range(len(hard))
                          if not ok[i] and winners[i] >= _SATURATED]
    if near_certain_wrong:
        print("\n*** STOP: incorrect predictions with probability ≥ "
              f"{_SATURATED} — cfar cannot abstain on confident errors. "
              "Redesign the prompt or scoring approach before continuing. ***")
        for i in near_certain_wrong:
            print(f"  {hard[i]['case']!r} → {preds[i]} ({winners[i]:.3f})")
    else:
        print(f"\nSTOP check: no incorrect prediction ≥ {_SATURATED} — "
              "errors are abstainable in principle.")

    # ---- ambiguous review group (informational) -------------------------- #
    print("\nambiguous review group (no accuracy judgment):")
    for c, d in zip(amb, amb_d):
        top = max(d, key=d.get)
        print(f"  {c['case']!r}")
        print(f"    → {top} {d[top]:.3f}  (runner-up "
              f"{sorted(d, key=d.get)[-2]} "
              f"{sorted(d.values())[-2]:.3f})")

    # ---- artifact --------------------------------------------------------- #
    _ARTIFACTS.mkdir(exist_ok=True)
    (_ARTIFACTS / "hard_gate_report.json").write_text(json.dumps({
        "label_commitment_sha256": label_hash,
        "accuracy": n_ok / len(hard),
        "per_case": [
            {"case": c["case"], "group": c["group"],
             "expected": c["expected_tool"], "predicted": p,
             "winner": win, "runner_up": ru, "distribution": d}
            for c, p, win, ru, d in zip(hard, preds, winners, runners, hard_d)
        ],
        "ambiguous": [
            {"case": c["case"], "distribution": d}
            for c, d in zip(amb, amb_d)
        ],
    }, indent=2, ensure_ascii=False))
    print("\nartifact: artifacts/hard_gate_report.json")


if __name__ == "__main__":
    main()
