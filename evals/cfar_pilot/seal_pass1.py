# evals/cfar_pilot/seal_pass1.py
#
# Sealed pass-1 bundle (owner item 2, 2026-12-23): preserve the
# as-run prompt, snapshot manifest, generator, accepted report, and
# attempt ledger so the accepted pass-1 report remains independently
# verifiable even as the live tree moves on (prompt v0.2; the live
# report generator refuses prompt drift BY DESIGN).  The bundle is
# hash-internal: verify_sealed.py recomputes every hash without
# needing the live tree.
#
# Run:  cd evals/cfar_pilot && python -m seal_pass1

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

_HERE = Path(__file__).parent
_EXP = _HERE / "artifacts" / "exploration"
_BUNDLE = _EXP / "sealed_pass1"

# (bundle name, source path) — everything the accepted report rests on
_FILES = {
    "tool_router_v0.1.json": _HERE / "prompts" / "tool_router_v0.1.json",
    "snapshot_98370dfb1387fc37.json":
        _EXP / "snapshots" / "98370dfb1387fc37.json",
    "report_pass1_offline.py": _HERE / "report_pass1_offline.py",
    "pass_1_report.json": _EXP / "pass_1_report.json",
    "attempts.jsonl": _EXP / "attempts.jsonl",
    "ledger.json": _EXP / "ledger.json",
    "incident_log.jsonl": _EXP / "incident_log.jsonl",
}

PROMPT_SHA_V1 = "fa85a77704456dee"
SNAP_SHA_V1 = "98370dfb1387fc37"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    _BUNDLE.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, src in _FILES.items():
        if not src.exists():
            raise SystemExit(f"cannot seal — source missing: {src}")
        shutil.copy2(src, _BUNDLE / name)
        files[name] = _sha256(_BUNDLE / name)

    report = json.loads((_BUNDLE / "pass_1_report.json").read_text())
    if (report.get("offline_report_authorization") != "accepted"
            or report.get("prompt_sha") != PROMPT_SHA_V1
            or report.get("snapshot_sha") != SNAP_SHA_V1):
        raise SystemExit("refusing to seal: the report is not the "
                         "accepted, pinned pass-1 record")
    prompt_sha = _sha256(_BUNDLE / "tool_router_v0.1.json")[:16]
    if prompt_sha != PROMPT_SHA_V1:
        raise SystemExit("refusing to seal: prompt copy drifted")

    manifest = {
        "sealed_at": datetime.now(timezone.utc).isoformat(),
        "purpose": (
            "sealed pass-1 bundle: the accepted offline report must "
            "remain independently verifiable while the live tree "
            "moves on (prompt v0.2; the live generator refuses "
            "prompt drift by design).  verify_sealed.py recomputes "
            "every hash below against the bundle contents and "
            "cross-checks the live report/ledger artifacts."),
        "pinned": {
            "prompt_sha256_16": PROMPT_SHA_V1,
            "adapter_version": "tool-router-v0.1",
            "snapshot_sha256_16": SNAP_SHA_V1,
            "model": report["model"],
            "report_sha256": files["pass_1_report.json"],
            "attempts_sha256": files["attempts.jsonl"],
        },
        "files": files,
        "notes": [
            "the as-run EXPLORATION_PROTOCOL.md / run_exploration.py "
            "/ tool_options.py / dataset hashes are pinned inside "
            "snapshot_98370dfb1387fc37.json (the snapshot manifest "
            "is the authoritative as-run input record)",
            "full REGENERATION additionally requires a tree matching "
            "those snapshot input hashes; this bundle makes the "
            "accepted report independently VERIFIABLE (hashes, "
            "generator, prompt, ledger) without regeneration",
            "incident_log.jsonl is sealed as the pass-1 terminal "
            "state (last record: report_accepted); the live log may "
            "grow for later passes without invalidating this seal",
        ],
    }
    (_BUNDLE / "sealed_manifest.json").write_text(
        json.dumps(manifest, indent=2))

    verifier = '''#!/usr/bin/env python3
"""Verify the sealed pass-1 bundle: recompute every file hash against
sealed_manifest.json, check the pinned values, and cross-check the
LIVE report/attempt/ledger artifacts still match the sealed copies.
Run from anywhere:  python3 verify_sealed.py
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
LIVE = HERE.parent.parent.parent   # evals/cfar_pilot
man = json.loads((HERE / "sealed_manifest.json").read_text())

fail = 0
for name, want in man["files"].items():
    p = HERE / name
    if not p.exists():
        print(f"FAIL missing: {name}"); fail += 1; continue
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    if got != want:
        print(f"FAIL hash: {name}"); fail += 1
    else:
        print(f"ok   {name}")

rep = json.loads((HERE / "pass_1_report.json").read_text())
p = man["pinned"]
for k, want in [("prompt_sha", p["prompt_sha256_16"]),
                ("snapshot_sha", p["snapshot_sha256_16"]),
                ("model", p["model"])]:
    if rep.get(k) != want:
        print(f"FAIL report field {k}"); fail += 1
if rep.get("offline_report_authorization") != "accepted":
    print("FAIL report not accepted"); fail += 1

for name, live in [("pass_1_report.json",
                    LIVE / "artifacts/exploration/pass_1_report.json"),
                   ("attempts.jsonl",
                    LIVE / "artifacts/exploration/attempts.jsonl"),
                   ("ledger.json",
                    LIVE / "artifacts/exploration/ledger.json")]:
    if not live.exists():
        print(f"WARN live artifact absent: {live}")
        continue
    got = hashlib.sha256(live.read_bytes()).hexdigest()
    sealed = man["files"][name]
    if got != sealed:
        print(f"FAIL live artifact drifted from seal: {name}"); fail += 1
    else:
        print(f"ok   live matches seal: {name}")

print("SEALED BUNDLE: VERIFIED" if not fail
      else f"SEALED BUNDLE: {fail} FAILURE(S)")
sys.exit(1 if fail else 0)
'''
    (_BUNDLE / "verify_sealed.py").write_text(verifier)

    print(f"sealed pass-1 bundle: {_BUNDLE}")
    for name, h in files.items():
        print(f"  {name}: {h[:16]}…")
    print(f"  sealed_manifest.json + verify_sealed.py written")
    print("run: python3 artifacts/exploration/sealed_pass1/"
          "verify_sealed.py")


if __name__ == "__main__":
    main()
