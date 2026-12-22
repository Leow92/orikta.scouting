# evals/cfar_pilot/freeze_splits.py
#
# Freeze protocol (after adjudication, before ANY scoring).
#
# Runs the blocking checks — prompt-example overlap audit, exact and
# near-duplicate split disjointness — then writes
# artifacts/freeze_manifest.json with the hashes that run_pilot.py
# verifies before it agrees to score anything.
#
# Run:  cd evals/cfar_pilot && python -m freeze_splits

from __future__ import annotations

import hashlib
import json
import unicodedata
from pathlib import Path

import audit_overlap

_HERE = Path(__file__).parent
_DATASETS = _HERE / "datasets"
_ARTIFACTS = _HERE / "artifacts"

# dev / review sets must stay disjoint from calibration + held-out too
_REFERENCE_SETS = ["dev.json", "dev_hard.json", "review_missing_context.json"]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join(s.lower().split())


_STOPWORDS = {"the", "a", "an", "of", "in", "for", "to", "my", "me",
              "les", "la", "le", "de", "des", "du", "et", "à", "au",
              "aux", "en", "pour", "que", "qui", "est", "ce", "c'est"}


def _near_key(c: dict) -> tuple:
    """Near-duplicate key: (sorted player names, expected_tool, intent
    class, token signature).  The token signature (first 4 significant
    words of the normalized case) separates nameless cases — shortlist
    views and discover searches share no player names, so the phrasing
    itself must differentiate them."""
    args = c.get("expected_args") or {}
    players = tuple(sorted(a.lower() for a in args.get("players", [])))
    words = [w for w in _norm(c["case"]).split() if w not in _STOPWORDS]
    return (players, c.get("expected_tool"), c.get("stratum"),
            tuple(words[:4]))


def main() -> None:
    cal_p = _DATASETS / "calibration.json"
    held_p = _DATASETS / "heldout.json"
    for p in (cal_p, held_p):
        if not p.exists():
            raise SystemExit(f"missing dataset: {p}")

    cal = json.loads(cal_p.read_text())
    held = json.loads(held_p.read_text())

    # ---- blocking check 1: prompt-example overlap -------------------- #
    examples = audit_overlap.collect_prompt_examples()
    for name, cases in (("calibration", cal), ("heldout", held)):
        flags = audit_overlap.audit(cases, examples)
        if flags:
            for f in flags:
                print(f"OVERLAP in {name}: {f['case']!r}")
            raise SystemExit("overlap audit failed — reword or exclude")

    # ---- blocking check 2: exact duplicates --------------------------- #
    seen: dict[str, str] = {}
    for name, cases in (("calibration", cal), ("heldout", held)):
        for c in cases:
            n = _norm(c["case"])
            if n in seen:
                raise SystemExit(
                    f"exact duplicate across splits: {c['case']!r} "
                    f"(also in {seen[n]})")
            seen[n] = name

    # ---- blocking check 3: near-duplicate split disjointness ---------- #
    near_seen: dict[tuple, str] = {}
    for name, cases in (("calibration", cal), ("heldout", held)):
        for c in cases:
            k = _near_key(c)
            if k in near_seen and near_seen[k] != name:
                raise SystemExit(
                    f"near-duplicate across splits: {c['case']!r} "
                    f"(key {k} also in {near_seen[k]})")
            near_seen[k] = name

    # ---- reference-set disjointness (exact) --------------------------- #
    for ref in _REFERENCE_SETS:
        p = _DATASETS / ref
        if not p.exists():
            continue
        for c in json.loads(p.read_text()):
            n = _norm(c["case"])
            if n in seen:
                raise SystemExit(
                    f"case reuses a dev/review query: {c['case']!r}")

    # ---- freeze manifest ---------------------------------------------- #
    from tool_options import JEV_MODEL, prompt_hash

    manifest = {
        "jev_model": JEV_MODEL,
        "scorer_prompt_sha256": prompt_hash(),
        "labeling_guide_sha256": _sha(_HERE / "LABELING_GUIDE.md")[:16],
        "dataset_protocol_sha256": _sha(_HERE / "DATASET_PROTOCOL.md")[:16],
        "calibration_sha256": _sha(cal_p),
        "heldout_sha256": _sha(held_p),
        "target_pfa": {t: 0.05 for t in
                       ["analyze", "compare", "similar", "discover",
                        "shortlist", "trend"]},
        "assignments": {
            "calibration": [
                {"case": c["case"], "sha256": hashlib.sha256(
                    c["case"].encode()).hexdigest()[:16]} for c in cal],
            "heldout": [
                {"case": c["case"], "sha256": hashlib.sha256(
                    c["case"].encode()).hexdigest()[:16]} for c in held],
        },
    }
    _ARTIFACTS.mkdir(exist_ok=True)
    out = _ARTIFACTS / "freeze_manifest.json"
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"checks passed — freeze manifest written: {out}")
    print(f"  calibration: {len(cal)} cases")
    print(f"  heldout:      {len(held)} cases")


if __name__ == "__main__":
    main()
