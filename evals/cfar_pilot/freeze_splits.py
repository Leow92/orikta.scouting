# evals/cfar_pilot/freeze_splits.py
#
# Freeze protocol (after adjudication, before ANY scoring).
#
# Runs the blocking dataset audit — audit_datasets.run(), which covers
# every contamination class from the adjudication: slot-normalized
# template pairs, same-player same-tool overlaps, near-duplicates
# across splits AND vs the dev/dev_hard/review reference sets, and
# prompt-template variants — then writes artifacts/freeze_manifest.json
# with the hashes that run_pilot.py verifies before it scores anything.
#
# The old inline checks (exact-dup, 4-word token keys, audit_overlap
# prompt scan) were replaced wholesale: they returned "clean" on the
# tranche-1 datasets the adjudication rejected (review 3c01ea5).
#
# Freeze governance (round-2 fc39a3c4 blocker: the pilot cannot freeze
# itself).  Freezing is REFUSED unless, in this order:
#   1. ADJUDICATION.md's Status line no longer says "resubmission" —
#      the owner flips it when adjudicating this package;
#   2. artifacts/owner_approval.json exists — created by the OWNER —
#      and its adjudication_sha256 matches the CURRENT ADJUDICATION.md,
#      so an approval cannot be reused across adjudication edits.
# The manifest records the approval artifact's own hash, which
# run_pilot._verify_freeze pins at scoring time.
#
# Run:  cd evals/cfar_pilot && python -m freeze_splits

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import audit_datasets
from tool_options import JEV_MODEL, TOOLS, prompt_hash

_HERE = Path(__file__).parent
_DATASETS = _HERE / "datasets"
_ARTIFACTS = _HERE / "artifacts"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _adjudication_status(adjudication_p: Path) -> str:
    """The Status line of ADJUDICATION.md.  The owner flips it from
    'resubmission' to 'approved' when adjudicating this package."""
    m = re.search(r"\*\*Status:\s*([^.]+)", adjudication_p.read_text())
    return m.group(1).strip().lower() if m else ""


def _require_owner_approval(adjudication_p: Path) -> dict:
    """Round-2 blocker: the pilot cannot freeze itself.  Freezing
    requires an owner-approval artifact — artifacts/owner_approval.json,
    created by the OWNER — whose adjudication_sha256 matches the
    CURRENT ADJUDICATION.md, so an approval cannot be reused across
    adjudication edits."""
    approval_p = _ARTIFACTS / "owner_approval.json"
    if not approval_p.exists():
        raise SystemExit(
            "no owner approval — the owner must create "
            "artifacts/owner_approval.json (approved_by, "
            "adjudication_sha256) after adjudicating; the pilot "
            "cannot freeze itself")
    approval = json.loads(approval_p.read_text())
    for key in ("approved_by", "adjudication_sha256"):
        if not approval.get(key):
            raise SystemExit(f"owner approval missing {key!r}")
    if approval["adjudication_sha256"] != _sha(adjudication_p)[:16]:
        raise SystemExit(
            "owner approval is stale — it references a different "
            "ADJUDICATION.md than the current file; the owner must "
            "re-approve the final document")
    return approval


def build_manifest() -> dict:
    """The freeze manifest run_pilot._verify_freeze() checks.  Split
    from main() so tests can prove the two agree without freezing."""
    cal_p = _DATASETS / "calibration.json"
    held_p = _DATASETS / "heldout.json"
    adjudication_p = _HERE / "ADJUDICATION.md"
    for p in (cal_p, held_p, adjudication_p,
              _HERE / "LABELING_GUIDE.md", _HERE / "DATASET_PROTOCOL.md",
              _HERE / "ANALYSIS_PLAN.md"):
        if not p.exists():
            raise SystemExit(f"missing artifact: {p}")

    cal = json.loads(cal_p.read_text())
    held = json.loads(held_p.read_text())
    return {
        "jev_model": JEV_MODEL,
        "scorer_prompt_sha256": prompt_hash(),
        "labeling_guide_sha256": _sha(_HERE / "LABELING_GUIDE.md")[:16],
        "dataset_protocol_sha256": _sha(_HERE / "DATASET_PROTOCOL.md")[:16],
        "analysis_plan_sha256": _sha(_HERE / "ANALYSIS_PLAN.md")[:16],
        "adjudication_sha256": _sha(adjudication_p)[:16],
        "calibration_sha256": _sha(cal_p)[:16],
        "heldout_sha256": _sha(held_p)[:16],
        "target_pfa": {t: 0.05 for t in TOOLS},
        "assignments": {
            "calibration": [
                {"case": c["case"], "sha256": hashlib.sha256(
                    c["case"].encode()).hexdigest()[:16]} for c in cal],
            "heldout": [
                {"case": c["case"], "sha256": hashlib.sha256(
                    c["case"].encode()).hexdigest()[:16]} for c in held],
        },
    }


def main() -> None:
    # ---- governance gates (round-2 blocker: no self-freeze) ---------- #
    adjudication_p = _HERE / "ADJUDICATION.md"
    status = _adjudication_status(adjudication_p)
    if "resubmission" in status:
        raise SystemExit(
            f"ADJUDICATION.md status is {status!r} — freezing is "
            "refused until the owner adjudicates this package, flips "
            "the status, and creates the owner-approval artifact")
    approval = _require_owner_approval(adjudication_p)

    # ---- blocking check: the dataset audit ---------------------------- #
    # Prints the full report and raises SystemExit on any unresolved
    # finding; writes artifacts/audit_datasets.json either way.
    audit_datasets.main()

    # ---- freeze manifest ---------------------------------------------- #
    manifest = build_manifest()
    manifest["owner_approval_sha256"] = _sha(
        _ARTIFACTS / "owner_approval.json")[:16]
    manifest["owner_approved_by"] = approval["approved_by"]
    _ARTIFACTS.mkdir(exist_ok=True)
    out = _ARTIFACTS / "freeze_manifest.json"
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"checks passed — freeze manifest written: {out}")
    print(f"  calibration: {len(manifest['assignments']['calibration'])} "
          "cases")
    print(f"  heldout:      {len(manifest['assignments']['heldout'])} "
          "cases")


if __name__ == "__main__":
    main()
