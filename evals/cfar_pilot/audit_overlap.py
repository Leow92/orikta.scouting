# evals/cfar_pilot/audit_overlap.py
#
# Prompt-example overlap audit (pre-freeze, blocking).
#
# Flags any calibration/held-out case that instantiates an example quoted
# in the canonical scorer prompt or the production router prompt — such
# cases are answer-revealing and must be reworded or excluded before the
# freeze.  Exit code 1 if flags are found.

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

_HERE = Path(__file__).parent
_PROMPTS = _HERE / "prompts"
_REPO_PROMPTS = _HERE.parent.parent / "prompts"

# players appearing in prompt examples — replaced by X during
# normalization so "Is Bellingham good enough for a CL side?" matches
# the template "Is X good enough for a CL side?"
_EXAMPLE_PLAYERS = [
    "Bellingham", "Mbappe", "Mbappé", "Yamal", "Cherki", "Doué", "Doue",
    "Désiré", "Pedri", "Khusanov", "Tarkowski", "Jacquet", "Richards",
    "Acheampong", "Saliba", "Rayan",
]


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower()
    for p in _EXAMPLE_PLAYERS:
        s = s.replace(p.lower(), "x")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return " ".join(s.split())


def _extract_examples(text: str) -> set[str]:
    """Quoted strings treated as example templates.  The single-quote
    pattern uses a lookbehind so apostrophes inside words ("who's")
    don't open a quote; only strings with ≥3 words qualify — bare
    entity names ("Premier League") are not query templates."""
    out = set()
    for m in re.findall(r"(?<![A-Za-zÀ-ÿ])'([^']{8,})'", text):
        out.add(_norm(m))
    for m in re.findall(r'"([^"]{8,})"', text):
        out.add(_norm(m))
    return {e for e in out if len(e.split()) >= 3}


def collect_prompt_examples() -> set[str]:
    examples: set[str] = set()
    scorer = json.loads((_PROMPTS / "tool_router_v0.1.json").read_text())
    examples |= _extract_examples(scorer["instructions"])
    examples |= _extract_examples(" ".join(scorer["criteria"].values()))
    router = (_REPO_PROMPTS / "router_v0.4.j2").read_text()
    examples |= _extract_examples(router)
    return {e for e in examples if len(e) >= 8}


def _case_players(cases: list[dict]) -> list[str]:
    """Player names carried by the dataset itself (expected_args)."""
    out = []
    for c in cases:
        for p in (c.get("expected_args") or {}).get("players", []) or []:
            out.append(p)
    return out


def audit(cases: list[dict], examples: set[str]) -> list[dict]:
    # dataset players are normalized to X too, so a case instantiating a
    # prompt template ("Compare A vs B" ≈ "Compare X vs Y") is caught
    players = _case_players(cases)
    flagged = []
    for c in cases:
        n = _norm(c["case"])
        for p in players:
            n = n.replace(_norm(p), "x")
        n = " ".join(n.split())
        for ex in examples:
            if len(ex) >= 12 and (ex in n or n in ex):
                flagged.append({"case": c["case"], "matched_example": ex})
                break
    return flagged


def main() -> None:
    examples = collect_prompt_examples()
    print(f"prompt examples extracted: {len(examples)}")

    all_flags: list[dict] = []
    for name in ("calibration.json", "heldout.json"):
        p = _HERE / "datasets" / name
        if not p.exists():
            continue
        cases = json.loads(p.read_text())
        flags = audit(cases, examples)
        print(f"{name}: {len(cases)} cases, {len(flags)} overlap flag(s)")
        for f in flags:
            print(f"  FLAG: {f['case']!r} ≈ prompt example "
                  f"{f['matched_example']!r}")
        all_flags += flags

    if all_flags:
        raise SystemExit(
            f"\n{len(all_flags)} overlap flag(s) — reword or exclude these "
            "cases before freezing.")
    print("overlap audit: clean")


if __name__ == "__main__":
    main()
