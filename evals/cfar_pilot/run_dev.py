# evals/cfar_pilot/run_dev.py
#
# Development-set smoke test — the GATE before any full dataset labeling.
#
# Scores the 60 dev queries through the hosted Jev channel and prints:
#   · argmax accuracy (overall + per tool)
#   · the full confusion matrix
#   · per-tool score distributions (H1 = own cases, H0 = all others)
#   · explicit boundary-pair errors
#
# Dev queries are ONLY for API smoke tests, prompt debugging and score
# inspection — they are excluded from calibration and held-out splits.
#
# Run:  cd evals/cfar_pilot && TYPESAFE_API_KEY=... python -m run_dev

from __future__ import annotations

import json
import statistics
from pathlib import Path

from jev_client import score_queries
from tool_options import TOOLS

_HERE = Path(__file__).parent
_DEV = _HERE / "datasets" / "dev.json"
_ARTIFACTS = _HERE / "artifacts"

BOUNDARY_PAIRS = [("analyze", "trend"), ("analyze", "compare"),
                  ("similar", "discover"), ("discover", "shortlist")]


def _fmt_dist(vals: list[float]) -> str:
    if not vals:
        return "n=0"
    q = statistics.quantiles(vals, n=4) if len(vals) >= 4 else [min(vals), max(vals)]
    return (f"n={len(vals)} min={min(vals):.3f} q25={q[0]:.3f} "
            f"med={statistics.median(vals):.3f} q75={q[2]:.3f} max={max(vals):.3f}")


def main() -> None:
    cases = json.loads(_DEV.read_text())
    queries = [c["case"] for c in cases]
    expected = [c["expected_tool"] for c in cases]

    print(f"scoring {len(queries)} dev queries via hosted Jev "
          "(cache-first)…")
    dists = score_queries(queries)
    print("model pin: OK (any mismatch would have raised)\n")

    preds = [max(d, key=d.get) for d in dists]

    # ---- accuracy -------------------------------------------------- #
    correct = sum(p == e for p, e in zip(preds, expected))
    print(f"argmax accuracy: {correct}/{len(cases)} "
          f"({correct / len(cases):.1%})\n")

    # ---- confusion matrix ------------------------------------------ #
    print("confusion matrix (rows = expected, cols = predicted):")
    w = max(9, *(len(t) for t in TOOLS))
    print(" " * (w + 2) + "".join(t[:w].rjust(w + 1) for t in TOOLS))
    for exp in TOOLS:
        row = [sum(1 for e, p in zip(expected, preds)
                   if e == exp and p == t) for t in TOOLS]
        print(exp[:w].ljust(w + 2) + "".join(str(c).rjust(w + 1) for c in row))
    print()

    # ---- per-tool score distributions ------------------------------- #
    print("per-tool score distributions:")
    for t in TOOLS:
        h1 = [d[t] for d, e in zip(dists, expected) if e == t]
        h0 = [d[t] for d, e in zip(dists, expected) if e != t]
        print(f"  {t}:")
        print(f"    H1 (own)  {_fmt_dist(h1)}")
        print(f"    H0 (rest) {_fmt_dist(h0)}")
    print()

    # ---- boundary-pair errors --------------------------------------- #
    print("boundary-pair errors:")
    n_err = 0
    for a, b in BOUNDARY_PAIRS:
        for c, p in zip(cases, preds):
            if c["expected_tool"] == a and p == b:
                n_err += 1
                print(f"  {a}→{b}: {c['case']!r}")
            elif c["expected_tool"] == b and p == a:
                n_err += 1
                print(f"  {b}→{a}: {c['case']!r}")
    if not n_err:
        print("  none")

    # ---- artifact (gitignored) -------------------------------------- #
    _ARTIFACTS.mkdir(exist_ok=True)
    (_ARTIFACTS / "dev_report.json").write_text(json.dumps({
        "accuracy": correct / len(cases),
        "per_case": [
            {"case": c["case"], "expected": e, "predicted": p,
             "distribution": d}
            for c, e, p, d in zip(cases, expected, preds, dists)
        ],
    }, indent=2, ensure_ascii=False))
    print(f"\nartifact: artifacts/dev_report.json")


if __name__ == "__main__":
    main()
