# evals/run_rewrite_eval.py
#
# Rewrite-fidelity eval for the follow-up rewriter — blind A/B across
# models on the labeled cases in rewrite_fidelity_cases.json.
#
# Blind by construction: scoring is deterministic against the `expected`
# gold question (normalized exact match + verbatim name coverage); the
# model identity never enters scoring.  Per-case results are written to
# rewrite_fidelity_results/<model>.json for side-by-side diffing.
#
# The `needs_rewrite` labels double as calibration data for the disabled
# rewrite_skip gate: feed this file through evals/gate_datasets.py +
# evals/calibrate_gates.py to recalibrate it with measured data.
#
# Usage:
#   python evals/run_rewrite_eval.py \
#       --models ministral-8b-latest,ministral-14b-latest,mistral-small-2603
#
# Requires MISTRAL_API_KEY.  Estimated cost per model per pass:
# ~40 cases x ~1.2k input + ~100 output tokens — well under $0.01.

from __future__ import annotations
import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prompts.render import render                    # noqa: E402
from utils.rewriter import (                         # noqa: E402
    REWRITE_PROMPT,
    _conversation_block,
    _guess_language,
    _parse_rewrite_output,
)

CASES_PATH = Path(__file__).resolve().parent / "rewrite_fidelity_cases.json"
RESULTS_DIR = Path(__file__).resolve().parent / "rewrite_fidelity_results"


def load_cases(path: Path = CASES_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["cases"]


def normalize(text: str) -> str:
    """Loose normalization for exact-match: whitespace, French spacing
    before punctuation, surrounding quotes, sentence-final punctuation,
    case.  Name-form violations are caught separately (case-sensitive
    `names` check), so lowering here is safe."""
    s = (text or "").strip().strip('"').strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s+([?!.,;:])", r"\1", s)
    return s.rstrip("?.!").strip().lower()


def _names_resolved(question: str | None, names: list[str]) -> bool:
    """Every gold name must appear verbatim AND un-expanded: an invented
    initial before the name ("A. Haaland" for canonical "Haaland", or
    "A. Cherki" / "A. R. Cherki" for canonical "R. Cherki") fails the
    check, mirroring the prompt's verbatim-name rule."""
    if question is None:
        return False
    for n in names:
        if not re.search(rf"(?<![A-Za-z.]){re.escape(n)}", question):
            return False
        m = re.match(r"^([A-Z])\.\s*(.+)$", n)       # canonical "R. Cherki"
        if m:
            initial, surname = m.group(1), m.group(2)
            # a DIFFERENT initial before the surname ("A. Cherki")
            if re.search(rf"(?<![A-Za-z.])(?!{initial}\.)[A-Z]\.\s*"
                         rf"{re.escape(surname)}", question):
                return False
        # an extra initial before the full name ("A. R. Cherki" or "A. Haaland")
        if re.search(rf"\b[A-Z]\.\s*{re.escape(n)}", question):
            return False
    return True


def score_case(case: dict, output_raw: str) -> dict:
    """Score one model output against its gold expected question."""
    question, structured = _parse_rewrite_output(output_raw)
    error = (output_raw or "").startswith("⚠️")
    exact = (
        question is not None
        and normalize(question) == normalize(case["expected"])
    )
    names_ok = _names_resolved(question, case.get("names", []))
    return {
        "id": case["id"],
        "category": case["category"],
        "language": case["language"],
        "expected": case["expected"],
        "output_raw": output_raw,
        "parsed": question,
        "json_contract": structured,
        "error": error,
        "exact": exact,
        "names_resolved": names_ok,
    }


def summarize(results: list[dict]) -> dict:
    n = len(results)
    by_cat: dict[str, dict] = {}
    for r in results:
        c = by_cat.setdefault(r["category"], {"n": 0, "exact": 0, "names": 0})
        c["n"] += 1
        c["exact"] += int(r["exact"])
        c["names"] += int(r["names_resolved"])
    return {
        "n": n,
        "exact_rate": sum(r["exact"] for r in results) / n if n else 0.0,
        "names_rate": sum(r["names_resolved"] for r in results) / n if n else 0.0,
        "json_contract_rate": (
            sum(r["json_contract"] for r in results) / n if n else 0.0
        ),
        "errors": sum(r["error"] for r in results),
        "by_category": by_cat,
    }


def run_model(model: str, cases: list[dict]) -> list[dict]:
    """Run every case through one model.  Import inside the function so
    tests can monkeypatch utils.llm_client.llm_chat."""
    from utils.llm_client import llm_chat

    out = []
    for case in cases:
        prompt = render(
            REWRITE_PROMPT,
            conversation=_conversation_block(case["conversation"]),
            query=case["followup"],
        )
        t0 = time.perf_counter()
        raw = llm_chat(
            prompt,
            language=_guess_language(case["followup"]),
            model=model,
            temperature=0,
            kind="rewriter",
            json_mode=True,
        )
        scored = score_case(case, raw)
        scored["latency_ms"] = round((time.perf_counter() - t0) * 1000)
        out.append(scored)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="ministral-8b-latest",
                        help="comma-separated model IDs to compare")
    parser.add_argument("--cases", type=Path, default=CASES_PATH)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    import os
    if not os.getenv("MISTRAL_API_KEY"):
        sys.exit("MISTRAL_API_KEY not set — the eval calls the live API.")

    cases = load_cases(args.cases)
    args.out.mkdir(parents=True, exist_ok=True)

    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        print(f"\n=== {model} — {len(cases)} cases ===")
        results = run_model(model, cases)
        summary = summarize(results)
        out_path = args.out / f"{model.replace('/', '_')}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"model": model, "summary": summary,
                       "results": results}, f, ensure_ascii=False, indent=2)
        print(f"exact          : {summary['exact_rate']:.1%}")
        print(f"names resolved : {summary['names_rate']:.1%}")
        print(f"json contract  : {summary['json_contract_rate']:.1%}")
        print(f"api errors     : {summary['errors']}")
        for cat, c in sorted(summary["by_category"].items()):
            print(f"  {cat:<20} exact {c['exact']}/{c['n']}")
        print(f"results: {out_path}")
        for r in results:
            if not r["exact"]:
                print(f"  MISS {r['id']}: expected={r['expected']!r} "
                      f"got={r['parsed']!r}")


if __name__ == "__main__":
    main()
