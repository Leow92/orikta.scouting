# evals/cfar_pilot/audit_datasets.py
#
# Slot-normalized template + shingle near-duplicate audit across ALL
# dataset sets.  Blocks every contamination class from the adjudication
# rounds (3c01ea5 and fc39a3c4):
#
#   · player-normalized template pairs across splits     (C22/H22 class)
#   · same-player same-tool overlap across splits        (C25/H21 class)
#       — PARTIAL overlap: any shared player, not the full tuple
#         (C26/H27 Kalimuendo class, round 2)
#   · same-player same-tool overlap vs dev/dev_hard/review
#                                                         (H04/H28/H37
#                                                         class, round 2)
#   · dev/dev_hard template reuse                        (C22↔dev:22 class)
#   · league/position/count slot swaps                    (C41/H41 class)
#   · prompt-example variants — QUERY examples only      (C42/C44 class;
#         translation hints like "défenseurs centraux" → "center back"
#         are NOT query examples, round 2)
#   · mirrored split design — row-aligned tool/stratum/
#     language/boundary patterns vs a within-marginal permutation null
#                                                         (round 2,
#                                                         blocking finding 1)
#   · template-cluster overlap across splits + required cluster IDs
#                                                         (round 2)
#   · within-split near-duplicates                        (round 2)
#
# Normalization uses Unicode-aware word boundaries and longest-match
# ordering: 'Rice' must not corrupt 'price', 'Son' must not corrupt
# 'season', 'Raya' must not corrupt 'Rayan' (round 2, blocking finding 2).
#
# The ONE documented exemption: the review set intentionally reuses
# the dev_hard ambiguous cases as a persistent diagnostic set; those
# pairs are skipped and recorded, never silently.
#
# Thresholds are triage heuristics: every flagged pair lands in the
# manual-review artifact.  The freeze refuses while any pair is
# unresolved.  Literal similarity does NOT establish semantic
# disjointness — the cluster and mirroring checks carry the semantic
# load; the adjudicator carries the rest.

from __future__ import annotations

import difflib
import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path

_HERE = Path(__file__).parent
_DATASETS = _HERE / "datasets"
_PROMPTS = _HERE / "prompts"
_REPO_PROMPTS = _HERE.parent.parent / "prompts"
_ARTIFACTS = _HERE / "artifacts"

# cross-split / within-split near-dup triage thresholds
X_SPLIT_SM, X_SPLIT_JAC = 0.70, 0.55
# vs dev/dev_hard/review reference sets — stricter
REF_SM, REF_JAC = 0.78, 0.65
# mirrored-design permutation check
MIRROR_PERMS, MIRROR_SEED, MIRROR_Q = 2000, 20241222, 0.99

_LEAGUES = [
    "champions league", "ligue des champions", "premier league",
    "la liga", "ligue 1", "bundesliga", "serie a", "big five", "big 5",
    "jupiler pro league", "championnat anglais", "championnat",
    "league",
]
# singular + plural surface forms; longest-match ordering makes
# 'defensive midfielder' win over 'midfielder', 'defenseurs centraux'
# over 'defenseurs'.
_POSITIONS = [
    "defensive midfielder", "defensive midfielders",
    "milieu defensif", "milieux defensifs",
    "milieu offensif", "milieux offensifs",
    "offensive midfielder", "offensive midfielders",
    "attacking midfielder", "attacking midfielders",
    "center back", "center backs", "centre back", "centre backs",
    "defenseur central", "defenseurs centraux",
    "arriere central", "arrieres centraux",
    "left back", "left backs", "left-back", "left-backs",
    "right back", "right backs", "right-back", "right-backs",
    "goalkeeper", "goalkeepers", "gardien", "gardiens",
    "winger", "wingers", "ailleur", "ailleurs",
    "striker", "strikers", "attaquant", "attaquants",
    "midfielder", "midfielders", "milieu", "milieux",
    "defender", "defenders", "defenseur", "defenseurs",
    "lateral", "lateraux", "buteur", "buteurs",
    "passeur", "passeurs", "keeper", "keepers",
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


def _slot(s: str, names: list[str], marker: str) -> str:
    """Longest-first, word-boundary-safe entity slotting.  Raw substring
    replacement corrupted real cases — 'Rice' ate 'price', 'Son' ate
    'season', 'Raya' ate 'Rayan' (round 2, blocking finding 2)."""
    folded = sorted({_fold(n) for n in names if _fold(n).strip()},
                    key=len, reverse=True)
    for n in folded:
        s = re.sub(rf"(?<!\w){re.escape(n)}(?!\w)", marker, s)
    return s


def norm(text: str, players: list[str] | None = None) -> str:
    """Slot normalization: players→P, leagues→L, positions→S, numbers→N.
    This is what makes 'Qui est le meilleur entre A et B ?' collide with
    'Qui est le meilleur entre C et D ?' — the C22/H22 class.
    The final regex must KEEP the uppercase slot markers (P/L/S/N):
    stripping them would delete entities instead of slotting them, which
    inflates SequenceMatcher ratios between unrelated short queries."""
    s = _fold(text)
    s = _slot(s, players or [], "P")
    s = _slot(s, _LEAGUES, " L ")
    s = _slot(s, _POSITIONS, " S ")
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


def _player_set(c: dict) -> set[str]:
    return {_fold(p) for p in
            (c.get("expected_args") or {}).get("players", []) or []
            if _fold(p).strip()}


def load_sets() -> dict[str, list[dict]]:
    sets = {}
    for name in ("calibration", "heldout", "dev", "dev_hard",
                 "review_missing_context"):
        p = _DATASETS / f"{name}.json"
        if p.exists():
            sets[name] = json.loads(p.read_text())
    return sets


# ------------------------------------------------------------------ #
# Prompt query examples                                               #
# ------------------------------------------------------------------ #
def prompt_query_examples() -> set[str]:
    """Actual QUERY examples quoted in the scorer prompt and the
    production router prompt — nothing else.  Translation hints
    ("défenseurs centraux" → "center back") are followed by a quoted
    string after the arrow and are NOT queries; format/jailbreak
    fragments are not followed by a routing arrow at all."""
    out: set[str] = set()

    scorer = json.loads((_PROMPTS / "tool_router_v0.2.json").read_text())
    for text in [scorer["instructions"]] + list(scorer["criteria"].values()):
        out |= set(re.findall(r"'([^']{8,})'", text))

    router = (_REPO_PROMPTS / "router_v0.4.j2").read_text()
    for m in re.finditer(r'"([^"\n]{8,})"\s*→\s*(?!["\'])', router):
        out.add(m.group(1))

    example_players = ["Bellingham", "Mbappe", "Mbappé", "Yamal",
                       "Cherki", "Doué", "Doue", "Pedri", "Rayan",
                       "Khusanov", "Tarkowski", "Jacquet", "Richards",
                       "Acheampong", "Saliba", "Désiré", "Kanté",
                       "Kante", "Haaland"]
    return {norm(t, example_players) for t in out
            if len(norm(t, example_players).split()) >= 3}


# ------------------------------------------------------------------ #
# The audit                                                           #
# ------------------------------------------------------------------ #
def run(write_artifact: bool = True,
        sets: dict[str, list[dict]] | None = None) -> dict:
    """`sets` lets tests inject synthetic reproductions of the
    adjudication counterexamples and the rejected-dataset negative
    control; production always loads from disk."""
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

    # 2 — same-player same-tool overlap across splits — PARTIAL:
    # any shared player flags (C26/H27 Kalimuendo class)
    for c in cal:
        if not _player_set(c):
            continue
        for h in held:
            if h["expected_tool"] != c["expected_tool"]:
                continue
            shared = _player_set(c) & _player_set(h)
            if shared:
                flag("same-player-intent", "calibration", c,
                     "heldout", h,
                     f"shared={sorted(shared)} "
                     f"tool={c['expected_tool']}")

    # 3 — same-player same-tool overlap vs reference sets
    #     (H04 Lautaro / H28 Osimhen / H37 Rodri class)
    for sname, cases in (("calibration", cal), ("heldout", held)):
        for c in cases:
            if not _player_set(c):
                continue
            for rname, rcases in refs.items():
                for rc in rcases:
                    if rc.get("expected_tool") != c["expected_tool"]:
                        continue
                    shared = _player_set(c) & _player_set(rc)
                    if shared:
                        flag("ref-player-overlap", sname, c,
                             rname, rc,
                             f"shared={sorted(shared)} "
                             f"tool={c['expected_tool']}")

    # 4 — near-duplicates: cross-split, within-split, vs references.
    # Thresholds apply PER METRIC: seq on slot-normalized text catches
    # template variants (C22/H22, C41/H41); shingle jaccard on literal
    # words catches shared boilerplate.  max(seq, jac) against the
    # lower threshold would collapse the two into one over-sensitive
    # gate — the original tranche-1 mistake.
    def pair_metrics(a: dict, b: dict) -> tuple[float, float]:
        na, nb = ncase(a), ncase(b)
        return (seq_ratio(na, nb),
                jaccard(shingles(a["case"]), shingles(b["case"])))

    def near_check(pairs: list[tuple[str, dict, str, dict]], kind: str,
                   sm_t: float, jac_t: float) -> None:
        for sa, a, sb, b in pairs:
            sm, jac = pair_metrics(a, b)
            if sm >= sm_t or jac >= jac_t:
                flag(kind, sa, a, sb, b, f"seq={sm:.2f} jac={jac:.2f}")

    near_check([("calibration", ca, "heldout", cb)
                for ca in cal for cb in held],
               "near-dup-cross-split", X_SPLIT_SM, X_SPLIT_JAC)
    near_check([("calibration", cal[i], "calibration", cal[j])
                for i in range(len(cal))
                for j in range(i + 1, len(cal))],
               "near-dup-within-split", X_SPLIT_SM, X_SPLIT_JAC)
    near_check([("heldout", held[i], "heldout", held[j])
                for i in range(len(held))
                for j in range(i + 1, len(held))],
               "near-dup-within-split", X_SPLIT_SM, X_SPLIT_JAC)
    ref_pairs = []
    for sname, cases in (("calibration", cal), ("heldout", held)):
        for c in cases:
            for rname, rcases in refs.items():
                for rc in rcases:
                    # documented exemption: review reuses dev_hard
                    if {sname, rname} == {"review_missing_context",
                                          "dev_hard"}:
                        continue
                    ref_pairs.append((sname, c, rname, rc))
    near_check(ref_pairs, "near-dup-reference", REF_SM, REF_JAC)

    # 5 — prompt-query-example variants (slot-normalized containment)
    templates = prompt_query_examples()
    for sname, cases in (("calibration", cal), ("heldout", held)):
        for c in cases:
            n = ncase(c)
            for t in templates:
                if (t in n or n in t) and len(t.split()) >= 3:
                    flag("prompt-template", sname, c, "prompt",
                         {"case": t}, t)
                    break

    # 6 — mirrored split design: row-aligned tool/stratum/language/
    #     boundary patterns vs a within-marginal permutation null
    mirror = None
    if cal and held:
        def _key(c: dict) -> tuple:
            return (c.get("expected_tool"), c.get("stratum"),
                    c.get("language"), c.get("boundary"))

        n = min(len(cal), len(held))
        obs = sum(1 for i in range(n) if _key(cal[i]) == _key(held[i]))
        obs_tool = sum(1 for i in range(n)
                       if cal[i].get("expected_tool")
                       == held[i].get("expected_tool"))
        rng = random.Random(MIRROR_SEED)
        idx = list(range(len(held)))
        null, null_tool = [], []
        for _ in range(MIRROR_PERMS):
            rng.shuffle(idx)
            null.append(sum(1 for i in range(n)
                            if _key(cal[i]) == _key(held[idx[i]])))
            null_tool.append(sum(1 for i in range(n)
                                 if cal[i].get("expected_tool")
                                 == held[idx[i]].get("expected_tool")))
        null_s = sorted(null)
        q = null_s[min(len(null_s) - 1, int(MIRROR_Q * len(null_s)))]
        q_tool = sorted(null_tool)[
            min(len(null_tool) - 1, int(MIRROR_Q * len(null_tool)))]
        mirror = {
            "observed_tuple_matches": obs,
            "observed_tool_matches": obs_tool,
            "null_tuple_mean": sum(null) / len(null),
            "null_tuple_q99": q,
            "null_tool_mean": sum(null_tool) / len(null_tool),
            "null_tool_q99": q_tool,
            "perms": MIRROR_PERMS,
        }
        if obs > q:
            flag("mirrored-design", "calibration", cal[0], "heldout",
                 held[0],
                 f"row-aligned design fields: {obs}/{n} matches "
                 f"(null q99={q})")
        if obs_tool > q_tool:
            flag("mirrored-design-tool", "calibration", cal[0],
                 "heldout", held[0],
                 f"row-aligned tools: {obs_tool}/{n} matches "
                 f"(null q99={q_tool})")

    # 7 — template clusters: required IDs, disjoint across splits
    cluster_sizes: dict[str, dict[str, int]] = {}
    for sname, cases in (("calibration", cal), ("heldout", held)):
        cluster_sizes[sname] = {}
        for c in cases:
            cl = c.get("cluster")
            if not cl:
                flag("cluster-missing", sname, c, "protocol", {},
                     "every case must carry a template-cluster ID")
                continue
            cluster_sizes[sname][cl] = \
                cluster_sizes[sname].get(cl, 0) + 1
    cal_cl = set(cluster_sizes.get("calibration", {}))
    held_cl = set(cluster_sizes.get("heldout", {}))
    for cl in sorted(cal_cl & held_cl):
        flag("cluster-overlap", "calibration", {"case": cl},
             "heldout", {"case": cl},
             "template cluster appears in both splits")

    # 8 — candidate pairs (owner-ratified audit rule, round 3.1):
    #    cross-split slot-normalized seq in [0.55, 0.70) — NON-blocking,
    #    but every reported pair requires a recorded owner disposition
    #    before freeze (the reviewer's semantic-sibling veto is dropped;
    #    this band is the falsifiable replacement)
    candidate_pairs = []
    for i, ca in enumerate(cal):
        for j, cb in enumerate(held):
            sm, jac = pair_metrics(ca, cb)
            if 0.55 <= sm < X_SPLIT_SM and jac < X_SPLIT_JAC:
                candidate_pairs.append({
                    "pair_id": hashlib.sha256(
                        (ca["case"] + "||" + cb["case"]).encode()
                    ).hexdigest()[:16],
                    "label": f"C{i + 1}xH{j + 1}",
                    "seq": round(sm, 4), "jac": round(jac, 4),
                    "calibration_case": ca["case"],
                    "heldout_case": cb["case"]})
    candidate_pairs.sort(key=lambda p: (-p["seq"], p["label"]))

    # 9 — reuse vs the REJECTED round-2 datasets (negative-control
    #    fixture): exact normalized reuses and candidate-band matches
    #    are REPORTED (non-blocking) for owner disposition; exact
    #    reuses block freeze without a disposition.  A match against
    #    the OTHER split's rejected file marks a split migration.
    rejected_reuse = []
    _rej_dir = _HERE.parent.parent / "tests" / "fixtures" / \
        "cfar_rejected_round2"
    if _rej_dir.exists():
        rej = {}
        for rname in ("calibration", "heldout"):
            rp = _rej_dir / f"{rname}.json"
            if rp.exists():
                rej[rname] = json.loads(rp.read_text())
        for sname, cases in (("calibration", cal), ("heldout", held)):
            for i, c in enumerate(cases):
                for rname, rcases in rej.items():
                    for j, rc in enumerate(rcases):
                        nc = norm(c["case"], _players_of([c, rc]))
                        nr = norm(rc["case"], _players_of([c, rc]))
                        sm = seq_ratio(nc, nr)
                        exact = nc == nr
                        if not exact and sm < 0.55:
                            continue
                        rejected_label = (f"R-{rname[:4]}{j + 1}")
                        current_label = (("C" if sname == "calibration"
                                         else "H") + str(i + 1))
                        rejected_set = ("calibration"
                                       if rname == "calibration"
                                       else "heldout")
                        rejected_reuse.append({
                            "reuse_id": hashlib.sha256(
                                (c["case"] + "||" + rc["case"]).encode()
                            ).hexdigest()[:16],
                            "label": f"{current_label}~{rejected_label}",
                            "current_set": sname,
                            "current_case": c["case"],
                            "rejected_set": rejected_set,
                            "rejected_case": rc["case"],
                            "exact": exact,
                            "seq": round(sm, 4),
                            "migration": sname != rejected_set,
                        })
        rejected_reuse.sort(key=lambda r: (not r["exact"],
                                           -r["seq"], r["label"]))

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
        "candidate_pairs": candidate_pairs,
        "rejected_reuse": rejected_reuse,
        "note": "review_missing_context intentionally persists the "
                "dev_hard ambiguous cases as a diagnostic set — not "
                "independent held-out evidence.",
        "thresholds": {"cross_split": [X_SPLIT_SM, X_SPLIT_JAC],
                       "reference": [REF_SM, REF_JAC],
                       "mirror_q": MIRROR_Q},
        "mirroring": mirror,
        "cluster_sizes": cluster_sizes,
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
    if m := report.get("mirroring"):
        print(f"mirroring: tuple {m['observed_tuple_matches']} "
              f"(null q99 {m['null_tuple_q99']}), "
              f"tool {m['observed_tool_matches']} "
              f"(null q99 {m['null_tool_q99']})")
    print(f"intentional review↔dev_hard reuse: "
          f"{len(report['intentional_reuse_review_of_devhard'])} (documented)")
    cand = report.get("candidate_pairs", [])
    print(f"candidate pairs (seq [0.55, 0.70), NON-blocking, owner "
          f"disposition required before freeze): {len(cand)}")
    for p in cand:
        print(f"  [{p['label']}] seq={p['seq']:.2f} "
              f"{p['calibration_case']!r} × {p['heldout_case']!r}")
    rej = report.get("rejected_reuse", [])
    n_exact = sum(1 for r in rej if r["exact"])
    print(f"rejected-round-2 reuse: {len(rej)} reported "
          f"({n_exact} exact — disposition required before freeze)")
    for r in rej:
        mig = " MIGRATION" if r["migration"] else ""
        kind = "EXACT" if r["exact"] else f"seq={r['seq']:.2f}"
        print(f"  [{r['label']}] {kind}{mig} "
              f"{r['current_case']!r} ~ {r['rejected_case']!r}")
    if report["findings"]:
        raise SystemExit("\nBLOCKING: resolve every finding (reword, "
                         "exclude, or document) before freezing.")
    print("audit: clean")
    return report


if __name__ == "__main__":
    main()
