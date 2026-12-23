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
from tool_options import (ADAPTER_VERSION, JEV_MODEL, TOOLS,
                          prompt_hash)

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


def _assert_heldout_caches_clean(
        heldout: list[dict] | None = None,
        roots: dict[str, Path] | None = None,
        extra_identities: set | None = None) -> dict:
    """Round-3.1 backlog item 6: freeze-time cache attestation — no
    held-out query may have a cache entry in EITHER root (the
    confirmatory cache/ or the exploration cache_exploration/),
    under any known (adapter, prompt-sha) identity.  Cache filenames
    are key hashes, so the check computes each held-out query's key
    under every recorded identity and looks for the file."""
    if heldout is None:
        heldout = json.loads(
            (_DATASETS / "heldout.json").read_text())
    identities = {("tool-router-v0.1", "fa85a77704456dee"),
                  (ADAPTER_VERSION, prompt_hash())}
    ledger_p = _ARTIFACTS / "exploration" / "ledger.json"
    if ledger_p.exists():
        ledger = json.loads(ledger_p.read_text())
        for p in ledger.get("passes", {}).values():
            if p.get("prompt_sha"):
                identities.add((ADAPTER_VERSION, p["prompt_sha"]))
    identities |= (extra_identities or set())
    roots = roots or {"cache": _HERE / "cache",
                      "cache_exploration":
                          _HERE / "cache_exploration"}
    found = []
    for q in {c["case"] for c in heldout}:
        for adapter, psha in sorted(identities):
            key = hashlib.sha256(
                f"{JEV_MODEL}|{adapter}|{psha}|{q}".encode()
            ).hexdigest()
            for root_name, root in roots.items():
                if (root / f"{key}.json").exists():
                    found.append({"root": root_name, "query": q,
                                  "prompt_sha": psha})
    if found:
        raise SystemExit(
            f"freeze refused: {len(found)} held-out query cache "
            "entr(ies) found — held-out must never have been scored "
            "in either root")
    return {"checked_roots": sorted(roots),
            "identities_checked": len(identities),
            "heldout_queries": len(heldout),
            "heldout_entries_found": 0}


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
        "review_set_sha256": _sha(
            _DATASETS / "review_missing_context.json")[:16],
        "audit_code_sha256": _sha(_HERE / "audit_datasets.py")[:16],
        "runner_code_sha256": _sha(_HERE / "run_pilot.py")[:16],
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
    # Returns the report so the disposition gate below can reuse it.
    report = audit_datasets.main()

    # ---- owner dispositions (owner-ratified audit rule, round 3.1) --- #
    # Every reported candidate pair (cross-split seq in [0.55, 0.70))
    # and every EXACT rejected-round-2 reuse requires a recorded owner
    # disposition in artifacts/candidate_dispositions.json before the
    # freeze can be written.  Near reuses are reported for review but
    # do not block.
    disp_p = _ARTIFACTS / "candidate_dispositions.json"
    if not disp_p.exists():
        raise SystemExit(
            "no candidate dispositions — the owner must record a "
            "disposition for every reported candidate pair and exact "
            "rejected-round-2 reuse in "
            "artifacts/candidate_dispositions.json "
            "({pair_id/reuse_id: {disposition, decided_by, date}})")
    disp = json.loads(disp_p.read_text()).get("dispositions", {})
    need = {p["pair_id"]: p["label"]
            for p in report.get("candidate_pairs", [])}
    need.update({r["reuse_id"]: r["label"]
                 for r in report.get("rejected_reuse", [])
                 if r["exact"]})
    missing = [lbl for pid, lbl in need.items() if pid not in disp]
    if missing:
        raise SystemExit(
            f"{len(missing)} reported pair(s) lack owner dispositions "
            f"({', '.join(sorted(missing)[:5])}"
            f"{'…' if len(missing) > 5 else ''}) — record them in "
            "artifacts/candidate_dispositions.json before freezing")

    # ---- freeze manifest ---------------------------------------------- #
    manifest = build_manifest()
    # ---- freeze-time cache attestation (round-3.1 backlog item 6) --- #
    manifest["cache_attestation"] = _assert_heldout_caches_clean()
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
