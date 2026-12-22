# evals/cfar_pilot/audit_datasets.py
#
# Slot-normalized template + shingle near-duplicate audit across ALL
# dataset sets.  Replaces the tranche-1 audit that returned "clean" while
# the adjudication confirmed contamination.  Blocks every class found in
# review 3c01ea5:
#
#   · player-normalized template pairs across splits   (C22/H22 class)
#   · same-player same-intent overlap across splits    (C25/H21 class)
#   · dev/dev_hard template reuse                      (C22↔dev:22 class)
#   · league/position/count slot swaps                 (C41/H41 class)
#   · prompt-template variants                         (C42/C44 class)
#
# Near-duplicate checks apply to dev, dev_hard and review reference sets
# — not just exact matches (the tranche-1 gap).  The ONE documented
# exemption: the review set intentionally reuses the dev_hard ambiguous
# cases as a persistent diagnostic set; those pairs are skipped and
# recorded, never silently.
#
# Thresholds are triage heuristics: every flagged pair lands in the
# manual-review artifact.  The freeze refuses while any pair is
# unresolved.

from __future__ import annotations

import difflib
import json
import re
import unicodedata
from pathlib import Path

_HERE = Path(__file__).parent
_DATASETS = _HERE / "datasets"
_PROMPTS = _HERE / "prompts"
_REPO_PROMPTS = _HERE.parent.parent / "prompts"
_ARTIFACTS = _HERE / "artifacts"

# cross-split near-dup triage thresholds (adjudication review values)
X_SPLIT_SM, X_SPLIT_JAC = 0.70, 0.55
# vs dev/dev_hard/review reference sets — stricter
REF_SM, REF_JAC = 0.78, 0.65

_LEAGUES = [
    "champions league", "ligue des champions", "premier league",
    "la liga", "ligue 1", "bundesliga", "serie a", "big five", "big 5",
    "jupiler pro league", "championnat anglais", "championnat",
    "league",
]
_POSITIONS = [
    "defensive midfielder", "milieu defensif", "milieu défensif",
    "milieu offensif", "offensive midfielder", "center back",
    "centre back", "defenseur central", "défenseur central",
    "left back", "left-back", "right back", "right-back",
    "goalkeeper", "gardien", "winger", "ailleur", "ailiers",
    "striker", "attaquant", "attaquants", "midfielder", "milieu",
    "milieux", "defender", "defenseur", "défenseur", "lateral",
    "latéraux", "latéral", "buteur", "buteurs", "passeur", "passeurs",
    "ailiers gauches", "back",
]
_NUM_RE = [
    (re.compile(r"\bu\s?2\d\b", re.I), "N"),
    (re.compile(r"\bunder \d+\b", re.I), "N"),
    (re.compile(r"\b(top|les|le|de)\s+\d+\b", re.I), "N1"),
    (re.compile(r"\b\d{1,2}\b"), "N"),
]


def _fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def norm(text: str, players: list[str] | None = None) -> str:
    """Slot normalization: players→P, leagues→L, positions→S, numbers→N.
    This is what makes 'Qui est le meilleur entre A et B ?' collide with
    'Qui est le meilleur entre C et D ?' — the C22/H22 class.
    The final regex must KEEP the uppercase slot markers (P/L/S/N):
    stripping them would delete entities instead of slotting them, which
    inflates SequenceMatcher ratios between unrelated short queries."""
    s = _fold(text)
    for p in sorted(players or [], key=len, reverse=True):
        s = s.replace(_fold(p), "P")
    for lg in sorted(_LEAGUES, key=len, reverse=True):
        s = s.replace(lg, " L ")
    for pos in sorted(_POSITIONS, key=len, reverse=True):
        s = s.replace(pos, " S ")
    for rx, rep in _NUM_RE:
        s = rx.sub(rep, s)
    s = re.sub(r"[^a-z0-9PLSN ]+", " ", s)
    return " ".join(s.split())


def shingles(text: str, n: int = 2) -> set[str]:
    w = norm(text).split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def seq_ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


# ------------------------------------------------------------------ #
# Loading                                                             #
# ------------------------------------------------------------------ #
def _players_of(cases: list[dict]) -> list[str]:
    out = []
    for c in cases:
        out += (c.get("expected_args") or {}).get("players", []) or []
    return out


def load_sets() -> dict[str, list[dict]]:
    sets = {}
    for name in ("calibration", "heldout", "dev", "dev_hard",
                 "review_missing_context"):
        p = _DATASETS / f"{name}.json"
        if p.exists():
            sets[name] = json.loads(p.read_text())
    return sets


# ------------------------------------------------------------------ #
# Prompt templates                                                     #
# ------------------------------------------------------------------ #
def prompt_templates() -> set[str]:
    """Slot-normalized query templates quoted in the scorer prompt and
    the production router prompt (≥3 words — bare entity names are not
    templates)."""
    out: set[str] = set()

    def extract(text: str) -> None:
        for m in re.findall(r"(?<![A-Za-z])'([^']{8,})'", text):
            out.add(m)
        for m in re.findall(r'"([^"]{8,})"', text):
            out.add(m)

    scorer = json.loads((_PROMPTS / "tool_router_v0.1.json").read_text())
    extract(scorer["instructions"])
    extract(" ".join(scorer["criteria"].values()))
    extract((_REPO_PROMPTS / "router_v0.4.j2").read_text())
    example_players = ["Bellingham", "Mbappe", "Mbappé", "Yamal",
                       "Cherki", "Doué", "Doue", "Pedri", "Rayan",
                       "Khusanov", "Tarkowski", "Jacquet", "Richards",
                       "Acheampong", "Saliba", "Désiré"]
    return {norm(t, example_players) for t in out
            if len(norm(t, example_players).split()) >= 3}


# ------------------------------------------------------------------ #
# The audit                                                            #
# ------------------------------------------------------------------ #
def run(write_artifact: bool = True,
        sets: dict[str, list[dict]] | None = None) -> dict:
    """`sets` lets tests inject synthetic reproductions of the
    adjudication counterexamples; production always loads from disk."""
    sets = sets if sets is not None else load_sets()
    cal, held = sets.get("calibration", []), sets.get("heldout", [])
    refs = {k: v for k, v in sets.items()
            if k not in ("calibration", "heldout")}
    all_players = _players_of(cal) + _players_of(held)

    def ncase(c: dict) -> str:
        return norm(c["case"], all_players + _players_of([c]))

    findings: list[dict] = []

    def flag(kind: str, a_set: str, a: dict, b_set: str, b: dict,
             detail: str) -> None:
        findings.append({
            "kind": kind, "a_set": a_set, "a": a.get("case", a),
            "b_set": b_set, "b": b.get("case", b), "detail": detail,
        })

    # 1 — exact normalized duplicates within cal ∪ held
    seen: dict[str, tuple] = {}
    for sname, cases in (("calibration", cal), ("heldout", held)):
        for c in cases:
            n = ncase(c)
            if n in seen:
                flag("exact-template", seen[n][0], seen[n][1],
                     sname, c, n)
            seen[n] = (sname, c)

    # 2 — same-player same-tool overlap across splits (C25/H21 class)
    by_key: dict[tuple, tuple] = {}
    for sname, cases in (("calibration", cal), ("heldout", held)):
        for c in cases:
            pl = tuple(sorted(_fold(p) for p in
                              (c.get("expected_args") or {}).get("players", []) or []))
            if not pl:
                continue
            k = (pl, c["expected_tool"])
            if k in by_key and by_key[k][0] != sname:
                flag("same-player-intent", by_key[k][0], by_key[k][1],
                     sname, c, f"players={pl} tool={c['expected_tool']}")
            by_key[k] = (sname, c)

    # 3 — near-duplicates: cross-split and vs reference sets.
    # Thresholds apply PER METRIC: seq on slot-normalized text catches
    # template variants (C22/H22, C41/H41); shingle jaccard on literal
    # words catches shared boilerplate.  max(seq, jac) against the
    # lower threshold would collapse the two into one over-sensitive
    # gate — the original tranche-1 mistake.
    def pair_metrics(a: dict, b: dict) -> tuple[float, float]:
        na, nb = ncase(a), ncase(b)
        return (seq_ratio(na, nb),
                jaccard(shingles(a["case"]), shingles(b["case"])))

    for ca in cal:
        for cb in held:
            sm, jac = pair_metrics(ca, cb)
            if sm >= X_SPLIT_SM or jac >= X_SPLIT_JAC:
                flag("near-dup-cross-split", "calibration", ca,
                     "heldout", cb, f"seq={sm:.2f} jac={jac:.2f}")
    for sname, cases in (("calibration", cal), ("heldout", held)):
        for c in cases:
            for rname, rcases in refs.items():
                for rc in rcases:
                    # documented exemption: review reuses dev_hard
                    if {sname, rname} == {"review_missing_context",
                                          "dev_hard"}:
                        continue
                    sm, jac = pair_metrics(c, rc)
                    if sm >= REF_SM or jac >= REF_JAC:
                        flag("near-dup-reference", sname, c,
                             rname, rc, f"seq={sm:.2f} jac={jac:.2f}")

    # 4 — prompt-template variants (slot-normalized)
    templates = prompt_templates()
    for sname, cases in (("calibration", cal), ("heldout", held)):
        for c in cases:
            n = ncase(c)
            for t in templates:
                if (t in n or n in t) and len(t.split()) >= 3:
                    flag("prompt-template", sname, c, "prompt", {"case": t},
                         t)
                    break

    # documented intentional reuse, recorded never silent
    reuse = []
    if "review_missing_context" in refs and "dev_hard" in refs:
        devhard_n = {norm(c["case"]) for c in refs["dev_hard"]}
        for rc in refs["review_missing_context"]:
            if norm(rc["case"]) in devhard_n:
                reuse.append(rc["case"])

    report = {
        "findings": findings,
        "intentional_reuse_review_of_devhard": reuse,
        "note": "review_missing_context intentionally persists the "
                "dev_hard ambiguous cases as a diagnostic set — not "
                "independent held-out evidence.",
        "thresholds": {"cross_split": [X_SPLIT_SM, X_SPLIT_JAC],
                       "reference": [REF_SM, REF_JAC]},
    }
    if write_artifact:
        _ARTIFACTS.mkdir(exist_ok=True)
        (_ARTIFACTS / "audit_datasets.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main() -> None:
    report = run()
    print(f"findings: {len(report['findings'])}")
    for f in report["findings"]:
        print(f"  [{f['kind']}] {f['a_set']}: {f['a']!r}")
        print(f"      vs {f['b_set']}: {f['b']!r}  ({f['detail']})")
    print(f"intentional review↔dev_hard reuse: "
          f"{len(report['intentional_reuse_review_of_devhard'])} (documented)")
    if report["findings"]:
        raise SystemExit("\nBLOCKING: resolve every finding (reword, "
                         "exclude, or document) before freezing.")
    print("audit: clean")


if __name__ == "__main__":
    main()
