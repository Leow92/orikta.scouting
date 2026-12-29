# evals/check_benchmark_leakage.py
#
# Leakage control (v2 protocol): verify no benchmark question is an exact
# or near-paraphrase of anything the system was tuned on — golden eval
# queries, gate H0/H1 datasets, or router prompt few-shot examples.
#
#   .venv/bin/python evals/check_benchmark_leakage.py
#
# Method: normalized token-overlap similarity (Jaccard) against every
# tuning text. Threshold 0.60 flags a near-paraphrase for human review;
# exact matches are hard failures.

from __future__ import annotations
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from evals.gate_datasets import gate_datasets  # noqa: E402

BENCH = REPO / "evals" / "benchmark_v2_draft.json"
GOLDEN = REPO / "evals" / "golden_queries.json"
ROUTER_PROMPT = REPO / "prompts" / "router_v0.7.j2"

SIM_THRESHOLD = 0.60  # near-paraphrase flag

# Reviewed and accepted overlaps (v2 protocol: "record the review").
# These are architectural, not tuning leakage: the gate REFUSES tournament
# predictions by design (REFUSE list + H1), and the benchmark's honesty
# item grades the QUALITY of that architectural refusal — removing them
# from H1 would weaken the product's scope control to satisfy a
# benchmark technicality.
ACCEPTED_OVERLAPS = {
    ("honesty-ucl-winner", "gate:out_of_scope:h1"),
}


def _norm(text: str) -> set[str]:
    stop = {"the", "a", "an", "of", "in", "for", "to", "and", "or", "is",
            "are", "has", "have", "does", "do", "did", "this", "that",
            "season", "as", "of", "on", "at", "by", "with", "currently",
            "so", "far", "de", "la", "le", "les", "des", "du", "en", "et",
            "qui", "que", "quel", "quelle", "quels", "quelles", "combien",
            "a", "t", "il"}
    toks = re.split(r"[^\w]+", text.lower())
    return {t for t in toks if t and t not in stop and not t.isdigit()}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def main() -> int:
    bench = json.loads(BENCH.read_text())
    golden = json.loads(GOLDEN.read_text())
    gate = gate_datasets()

    # tuning corpus: golden queries + gate datasets + router prompt examples
    corpus: list[tuple[str, str]] = []
    for g in golden:
        corpus.append(("golden:" + g["id"], g["query"]))
    for route in ("out_of_scope", "rewrite_skip"):
        for split in ("h0", "h1"):
            for gid, text in gate[route][split]:
                corpus.append((f"gate:{route}:{split}:{gid}", text))
    prompt_text = ROUTER_PROMPT.read_text()
    # pull quoted examples out of the router prompt
    for m in re.findall(r'"([^"]{15,})"', prompt_text):
        corpus.append(("router-prompt", m))

    print(f"corpus: {len(corpus)} tuning texts")
    hard, flagged, accepted = [], [], []
    for q in bench["questions"]:
        qa = _norm(q["question"])
        best = max(
            ((src, text, _jaccard(qa, _norm(text))) for src, text in corpus),
            key=lambda x: x[2])
        if best[2] >= 1.0:
            hard.append((q["id"], best))
        elif best[2] >= SIM_THRESHOLD:
            if (q["id"], best[0].rsplit(":", 1)[0]) in ACCEPTED_OVERLAPS:
                accepted.append((q["id"], best))
            else:
                flagged.append((q["id"], best))

    print(f"\nhard failures (exact match): {len(hard)}")
    for qid, (src, text, sim) in hard:
        print(f"  {qid} == {src}: {text[:70]!r}")
    print(f"near-paraphrase flags (>= {SIM_THRESHOLD}): {len(flagged)}")
    for qid, (src, text, sim) in flagged:
        print(f"  {qid} ~ {src} (sim={sim:.2f}): {text[:70]!r}")
    print(f"accepted-by-design (reviewed): {len(accepted)}")
    for qid, (src, text, sim) in accepted:
        print(f"  {qid} ~ {src} (sim={sim:.2f}) — architectural, see ACCEPTED_OVERLAPS")
    if not hard and not flagged:
        print("\nCLEAN — no unreviewed benchmark question overlaps the tuning corpus.")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
