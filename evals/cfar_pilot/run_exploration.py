# evals/cfar_pilot/run_exploration.py
#
# EXPLORATION TRACK — prompt iteration and threshold behavior
# (EXPLORATION_PROTOCOL.md v2).  Mechanically enforces the protocol;
# nothing here freezes anything, scores held-out data, or touches
# production routing.
#
# Owner requirements implemented here (pre-pass-1):
#   · INPUT ALLOWLIST — calibration(60) + dev(60) + dev_hard hard
#     rows(78) = 198 queries.  The 12 dev_hard "ambiguous" rows ARE
#     the review set and are EXCLUDED (scoring them would score the
#     review set).  The allowlist is asserted disjoint from heldout
#     and review case texts before anything runs.
#   · SEPARATE EXPLORATION CACHE ROOT — the shared confirmatory
#     cache is never read or written.  Warmth is MEASURED (expected
#     misses recorded before the first hosted call), never assumed.
#   · HELD-OUT GUARD — pre/post-run checks that no held-out query
#     has an exploration cache entry under ANY recorded prompt
#     version, plus a post-run scan of the per-attempt query log
#     (the log is the primary proof: cache filenames are hashes and
#     cannot show what was scored under earlier prompts).
#   · PERSISTENT LEDGER — artifacts/exploration/ledger.json survives
#     across processes; EVERY HTTP attempt is counted including
#     retries; a PRE-ATTEMPT hard stop enforces the pass cap, the
#     whole-track ceiling, and the 500-attempt checkpoint.
#   · INPUT SNAPSHOT — protocol + datasets + runner + client code +
#     cfar version hashed before the first call; each pass records
#     (snapshot, prompt) so prompt versions are compared only
#     within the same snapshot.
#   · PASS AUTHORIZATION — pass 1 is capped at 250 attempts (cold
#     198 + retry headroom); every later pass requires an explicit
#     owner authorization artifact bound to the CURRENT prompt sha,
#     snapshot sha, attempt cap, retry allowance, pricing rates,
#     and a USD spending ceiling (owner, 2026-12-23).  No artifact,
#     no calls; the ceiling is enforced pre-attempt.
#
# Run:  cd evals/cfar_pilot && TYPESAFE_API_KEY=... python -m run_exploration

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import requests

import cfar
import cfar.exceptions
from jev_client import (ENDPOINT, JevError, _validate_probs)
from run_pilot import (BOUNDARY_PAIRS, SCORER_IDENTITY, _clopper_pearson,
                       _split_routes)
from tool_options import (ADAPTER_VERSION, CRITERIA, INSTRUCTIONS, JEV_MODEL,
                          TOOLS, canonical_prompt_content, prompt_hash)

_HERE = Path(__file__).parent
_DATASETS = _HERE / "datasets"
_EXP_CACHE = _HERE / "cache_exploration"          # separate root
_EXP_DIR = _HERE / "artifacts" / "exploration"

PASS1_CAP_ATTEMPTS = 250        # owner authorization v2: pass 1 only
TRACK_CAP_ATTEMPTS = 1500       # whole-track ceiling (post-checkpoint)
CHECKPOINT_AT = 500             # requires owner approval artifact
_MAX_RETRIES = 3
_TIMEOUT_S = 30
TARGET_PFAS = (0.02, 0.05, 0.10)   # 0.05 PROPOSED; 0.02/0.10 sensitivity

# owner supplies pricing to get USD estimates; until then the pass
# cap IS the spending ceiling
PRICING = {"usd_per_1k_input_tokens": None,
           "usd_per_1k_output_tokens": None}


# ------------------------------------------------------------------ #
# Input allowlist — 198 queries, review duplicates excluded           #
# ------------------------------------------------------------------ #
def _load_allowlist() -> list[tuple[str, dict]]:
    cal = json.loads((_DATASETS / "calibration.json").read_text())
    dev = json.loads((_DATASETS / "dev.json").read_text())
    dh = json.loads((_DATASETS / "dev_hard.json").read_text())
    review = json.loads(
        (_DATASETS / "review_missing_context.json").read_text())

    hard = [c for c in dh if c.get("group") == "hard"]
    amb_texts = {c["case"] for c in dh if c.get("group") == "ambiguous"}
    rev_texts = {c["case"] for c in review}
    # the 12 ambiguous rows ARE the review set — scoring them would
    # score the review set (owner requirement); they are excluded
    if amb_texts != rev_texts:
        raise SystemExit("dev_hard ambiguous rows no longer match the "
                          "review set — re-derive the allowlist rule")

    out = ([("calibration", c) for c in cal]
           + [("dev", c) for c in dev]
           + [("dev_hard", c) for c in hard])
    if not (len(cal) == 60 and len(dev) == 60 and len(hard) == 78
            and len(out) == 198):
        raise SystemExit(f"allowlist size drift: cal={len(cal)} "
                         f"dev={len(dev)} hard={len(hard)}")
    texts = {c["case"] for _, c in out}
    if len(texts) != 198:
        raise SystemExit("allowlist queries are not unique")
    if texts & {c["case"] for c in json.loads(
            (_DATASETS / "heldout.json").read_text())}:
        raise SystemExit("allowlist overlaps heldout")
    if texts & rev_texts:
        raise SystemExit("allowlist overlaps the review set")
    return out


def _heldout_review_queries() -> tuple[set[str], set[str]]:
    held = {c["case"] for c in json.loads(
        (_DATASETS / "heldout.json").read_text())}
    rev = {c["case"] for c in json.loads(
        (_DATASETS / "review_missing_context.json").read_text())}
    return held, rev


# ------------------------------------------------------------------ #
# Exploration cache — separate root, same key formula                 #
# ------------------------------------------------------------------ #
def _exp_cache_path(query: str, prompt_sha: str | None = None,
                    adapter: str | None = None) -> Path:
    # `adapter` lets historical readers address caches written under
    # an older prompt version (e.g. pass 1 ran under tool-router-v0.1
    # while the live tree has moved on).
    psha = prompt_sha or prompt_hash()
    key = hashlib.sha256(
        f"{JEV_MODEL}|{adapter or ADAPTER_VERSION}|{psha}|{query}".encode()
    ).hexdigest()
    return _EXP_CACHE / f"{key}.json"


# ------------------------------------------------------------------ #
# Persistent ledger — every HTTP attempt counted                      #
# ------------------------------------------------------------------ #
def _ledger_path() -> Path:
    return _EXP_DIR / "ledger.json"


def _attempts_path() -> Path:
    return _EXP_DIR / "attempts.jsonl"


def _new_ledger() -> dict:
    return {"track_cap_attempts": TRACK_CAP_ATTEMPTS,
            "checkpoint_at": CHECKPOINT_AT,
            "attempts_total": 0,
            "passes": {}}


def _load_ledger() -> dict:
    p = _ledger_path()
    return json.loads(p.read_text()) if p.exists() else _new_ledger()


def _save_ledger(state: dict) -> None:
    _EXP_DIR.mkdir(parents=True, exist_ok=True)
    tmp = _ledger_path().with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(_ledger_path())


def _append_attempt(rec: dict) -> None:
    _EXP_DIR.mkdir(parents=True, exist_ok=True)
    with _attempts_path().open("a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _reserve_attempt(state: dict, pass_id: str) -> None:
    """PRE-ATTEMPT hard stop: pass cap, whole-track ceiling, and
    checkpoint are checked BEFORE the request is sent; the
    reservation is persisted immediately so a crash cannot
    undercount."""
    total = state["attempts_total"]
    if total >= state["track_cap_attempts"]:
        raise SystemExit(f"track ceiling reached: {total} attempts — "
                         "further passes require owner authorization")
    if (total >= state["checkpoint_at"]
            and not (_EXP_DIR / "checkpoint_approval.json").exists()):
        raise SystemExit("checkpoint reached — the owner must create "
                         "artifacts/exploration/checkpoint_approval.json "
                         "before any further call")
    p = state["passes"][pass_id]
    if p["attempts"] >= p["cap_attempts"]:
        raise SystemExit(f"pass {pass_id} cap reached: {p['attempts']} of "
                         f"{p['cap_attempts']} attempts — stop and report")
    ceiling = p.get("usd_ceiling")
    if ceiling is not None and p.get("usd_spent", 0.0) >= ceiling:
        raise SystemExit(f"pass {pass_id} USD ceiling reached: "
                         f"${p.get('usd_spent', 0.0):.2f} of "
                         f"${ceiling:.2f} — stop and report")
    p["attempts"] += 1
    state["attempts_total"] += 1
    _save_ledger(state)


def _authorize_pass(pass_id: int, prompt_sha: str | None = None,
                    snapshot_sha: str | None = None) -> dict:
    """Pass 1 is capped at 250 attempts (owner authorization v2,
    historical).  Every later pass requires an explicit owner
    artifact (owner requirements, 2026-12-23) bound to the CURRENT
    prompt sha, snapshot sha, attempt cap, retry allowance, pricing
    rates, and USD spending ceiling.  Returns the validated auth
    record; any missing or stale field refuses BEFORE any call."""
    if pass_id == 1:
        return {"pass": 1, "cap_attempts": PASS1_CAP_ATTEMPTS,
                "approved_by": "owner authorization v2 (historical)"}
    p = _EXP_DIR / "pass_authorization.json"
    if not p.exists():
        raise SystemExit(
            f"pass {pass_id} requires owner authorization — create "
            "artifacts/exploration/pass_authorization.json "
            "(pass, approved_by, cap_attempts, retry_allowance, "
            "prompt_sha256_16, snapshot_sha256_16, pricing, usd_ceiling)")
    auth = json.loads(p.read_text())
    if auth.get("pass") != pass_id:
        raise SystemExit("pass authorization artifact is for another "
                         "pass — refusing")
    if not auth.get("approved_by"):
        raise SystemExit("pass authorization artifact is invalid or "
                         "stale: approved_by missing")
    if not auth.get("cap_attempts") or auth["cap_attempts"] <= 0:
        raise SystemExit("pass authorization artifact is invalid or "
                         "stale: cap_attempts missing")
    if auth.get("retry_allowance") is None or auth["retry_allowance"] < 0:
        raise SystemExit("pass authorization artifact is invalid or "
                         "stale: retry_allowance missing")
    if prompt_sha and auth.get("prompt_sha256_16") != prompt_sha:
        raise SystemExit("pass authorization artifact is not bound to "
                         f"the current prompt {prompt_sha} — refusing")
    if (snapshot_sha
            and auth.get("snapshot_sha256_16") != snapshot_sha):
        raise SystemExit("pass authorization artifact is not bound to "
                         f"the current snapshot {snapshot_sha} — "
                         "refusing")
    pricing = auth.get("pricing") or {}
    for k in ("usd_per_1k_input_tokens", "usd_per_1k_output_tokens"):
        if not pricing.get(k) or pricing[k] <= 0:
            raise SystemExit("pass authorization artifact is invalid "
                             f"or stale: pricing.{k} missing")
    if not auth.get("usd_ceiling") or auth["usd_ceiling"] <= 0:
        raise SystemExit("pass authorization artifact is invalid or "
                         "stale: usd_ceiling missing")
    return auth


def _resolve_pass(state: dict, current_prompt_sha: str,
                  current_snapshot_sha: str | None = None) -> tuple[str, dict]:
    """Next pass, or RESUME a crashed pass (same prompt AND same
    snapshot only — either changing mid-pass starts a new pass
    instead)."""
    passes = state["passes"]
    if not passes:
        return "1", _authorize_pass(1)
    last = str(max(int(k) for k in passes))
    if passes[last].get("status") == "running":
        if passes[last]["prompt_sha"] != current_prompt_sha:
            raise SystemExit("prompt changed while a pass is running — "
                             "the running pass must be completed or "
                             "abandoned first")
        if (current_snapshot_sha
                and passes[last].get("snapshot_sha") != current_snapshot_sha):
            raise SystemExit("snapshot changed while a pass is running — "
                             "the running pass must be completed or "
                             "abandoned first")
        return last, passes[last]
    nxt = int(last) + 1
    return str(nxt), _authorize_pass(nxt, current_prompt_sha,
                                     current_snapshot_sha)


# ------------------------------------------------------------------ #
# Input snapshot — prompt versions compare within a snapshot only      #
# ------------------------------------------------------------------ #
def _snapshot_hashes() -> dict:
    files = {
        "EXPLORATION_PROTOCOL.md": _HERE / "EXPLORATION_PROTOCOL.md",
        "PASS2_ANALYSIS_PLAN.md": _HERE / "PASS2_ANALYSIS_PLAN.md",
        "datasets/calibration.json": _DATASETS / "calibration.json",
        "datasets/dev.json": _DATASETS / "dev.json",
        "datasets/dev_hard.json": _DATASETS / "dev_hard.json",
        "run_exploration.py": _HERE / "run_exploration.py",
        "jev_client.py": _HERE / "jev_client.py",
        "tool_options.py": _HERE / "tool_options.py",
    }
    out = {k: hashlib.sha256(p.read_bytes()).hexdigest()[:16]
           for k, p in files.items()}
    try:
        out["cfar_version"] = metadata.version("cfar")
    except metadata.PackageNotFoundError:
        out["cfar_version"] = "unknown"
    return out


def _ensure_snapshot() -> str:
    hashes = _snapshot_hashes()
    sha = hashlib.sha256(
        json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    snap_dir = _EXP_DIR / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    p = snap_dir / f"{sha}.json"
    if not p.exists():
        p.write_text(json.dumps({"snapshot_sha256": sha,
                                 "inputs": hashes}, indent=2))
    return sha


# ------------------------------------------------------------------ #
# Held-out guard — cache keys + attempt-log scan                       #
# ------------------------------------------------------------------ #
def _assert_heldout_clean(prompt_shas: list[str],
                          scan_log: bool = True) -> None:
    held, rev = _heldout_review_queries()
    for psha in prompt_shas:
        for q in held:
            if _exp_cache_path(q, psha).exists():
                raise SystemExit(
                    "held-out guard: exploration cache has an entry "
                    f"for a held-out query under prompt {psha}")
    if scan_log:
        p = _attempts_path()
        if p.exists():
            for line in p.read_text().splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("query") in held:
                    raise SystemExit("held-out guard: attempt log "
                                     "contains a held-out query")
                if rec.get("query") in rev:
                    raise SystemExit("held-out guard: attempt log "
                                     "contains a review-set query")


# ------------------------------------------------------------------ #
# Hosted call — ledgered, capped, exploration cache only               #
# ------------------------------------------------------------------ #
def _parse_exp(payload: dict) -> tuple[dict[str, float], int, int]:
    """Model pin + answers.tool.probabilities + usage.  Reuses
    jev_client's probability validation; tokens go to the exploration
    ledger, never to jev_client.usage."""
    model = payload.get("model")
    if model != JEV_MODEL:
        raise JevError(f"model mismatch: response says {model!r}, "
                       f"pinned {JEV_MODEL!r}")
    answers = payload.get("answers")
    if not isinstance(answers, dict) or "tool" not in answers:
        raise JevError("response has no answers.tool")
    ans = answers["tool"]
    if not isinstance(ans, dict) or "probabilities" not in ans:
        raise JevError("answers.tool has no probabilities")
    u = payload.get("usage") or {}
    return (_validate_probs(ans["probabilities"]),
            int(u.get("input_tokens") or 0),
            int(u.get("output_tokens") or 0))


def _cost_usd(in_tok: int, out_tok: int,
              pricing: dict | None = None) -> float | None:
    rates = pricing or PRICING
    if (rates["usd_per_1k_input_tokens"] is None
            or rates["usd_per_1k_output_tokens"] is None):
        return None
    return (in_tok / 1000 * rates["usd_per_1k_input_tokens"]
            + out_tok / 1000 * rates["usd_per_1k_output_tokens"])


def _exp_post(query: str, api_key: str, state: dict, pass_id: str,
              prompt_sha: str, snapshot_sha: str) -> dict[str, float]:
    payload = {"model": JEV_MODEL, "state": query,
               "questions": {"tool": {"type": "choice",
                                       "instructions": INSTRUCTIONS,
                                       "criteria": CRITERIA}}}
    headers = {"Authorization": f"Bearer {api_key}"}
    last_err = ""
    # retry allowance is owner-bound per pass (authorization artifact);
    # pass 1 (historical) used the module default
    allowance = state["passes"][pass_id].get(
        "retry_allowance", _MAX_RETRIES - 1)
    pricing = state["passes"][pass_id].get("pricing") or PRICING
    for attempt in range(allowance + 1):
        _reserve_attempt(state, pass_id)          # pre-attempt stop
        rec = {"ts": datetime.now(timezone.utc).isoformat(),
               "pass": pass_id, "prompt_sha": prompt_sha,
               "snapshot_sha": snapshot_sha, "model": JEV_MODEL,
              "query": query, "attempt": attempt + 1,
               "is_retry": attempt > 0}
        try:
            resp = requests.post(ENDPOINT, json=payload,
                                 headers=headers, timeout=_TIMEOUT_S)
        except requests.RequestException as e:
            last_err = f"transport error: {type(e).__name__}"
            rec.update({"outcome": "retry", "http_status": None,
                        "input_tokens": 0, "output_tokens": 0,
                        "cost_usd": None})
            _append_attempt(rec)
            if attempt + 1 < allowance + 1:
                time.sleep(2.0 ** attempt)
            continue
        if resp.status_code == 200:
            probs, in_tok, out_tok = _parse_exp(resp.json())
            cost = _cost_usd(in_tok, out_tok, pricing)
            rec.update({"outcome": "ok", "http_status": 200,
                        "input_tokens": in_tok, "output_tokens": out_tok,
                        "cost_usd": cost})
            _append_attempt(rec)
            if cost is not None:
                p = state["passes"][pass_id]
                p["usd_spent"] = p.get("usd_spent", 0.0) + cost
                _save_ledger(state)
            return probs
        if resp.status_code in (429, 500, 502, 503, 504):
            last_err = f"HTTP {resp.status_code}"
            rec.update({"outcome": "retry",
                        "http_status": resp.status_code,
                        "input_tokens": 0, "output_tokens": 0,
                        "cost_usd": None})
            _append_attempt(rec)
            if attempt + 1 < allowance + 1:
                time.sleep(min(2.0 ** attempt, 30))
            continue
        rec.update({"outcome": "failed", "http_status": resp.status_code,
                    "input_tokens": 0, "output_tokens": 0,
                    "cost_usd": None})
        _append_attempt(rec)
        raise JevError(f"HTTP {resp.status_code}: {resp.text[:200]}")
    raise JevError(f"exploration call failed after {allowance + 1} "
                   f"attempts: {last_err}")


def _exp_score(queries: list[str], api_key: str, state: dict,
               pass_id: str, prompt_sha: str, snapshot_sha: str,
               allow_texts: set[str]) -> list[dict[str, float]]:
    out: list[dict[str, float]] = []
    for q in queries:
        if q not in allow_texts:
            raise SystemExit(f"query not in the exploration allowlist: "
                             f"{q!r}")
        p = _exp_cache_path(q, prompt_sha)
        if p.exists():
            try:
                out.append(json.loads(p.read_text()))
                continue
            except (json.JSONDecodeError, OSError):
                pass
        probs = _exp_post(q, api_key, state, pass_id, prompt_sha,
                          snapshot_sha)
        _EXP_CACHE.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(probs, sort_keys=True))
        out.append(probs)
    return out


def _exp_scorer(tool: str, by_query: dict[str, dict]):
    def scorer(texts: list[str]) -> list[float]:
        return [by_query[t][tool] for t in texts]
    scorer.__name__ = f"jev_{tool}"
    return scorer


# ------------------------------------------------------------------ #
# Diagnostics — in-sample, labeled as such                            #
# ------------------------------------------------------------------ #
def _coverage_stats(cases: list[dict], dists: list[dict],
                    thresholds: dict[str, float]) -> dict:
    n = len(cases)
    zero = multi = accepted = correct = 0
    for c, d in zip(cases, dists):
        trig = [t for t in TOOLS if d[t] >= thresholds[t]]
        if not trig:
            zero += 1
        elif len(trig) > 1:
            multi += 1
        else:
            accepted += 1
            if trig[0] == c["expected_tool"]:
                correct += 1
    return {"n": n, "coverage": accepted / n,
            "zero_trigger_rate": zero / n,
            "multi_trigger_rate": multi / n,
            "accepted_correctness": (correct / accepted
                                     if accepted else None),
            "joint_correctness": correct / n}


def _route_spread(cal_cases: list[dict],
                 by_query: dict[str, dict]) -> dict:
    """E1 evidence: per-route H1/H0 score spread on the calibration
    split.  A constant H0 (point mass) means cfar cannot estimate a
    PFA-controlled cutoff for that route — a finding to report, not
    a crash."""
    out = {}
    for t in TOOLS:
        h1 = [by_query[c["case"]][t] for c in cal_cases
              if c["expected_tool"] == t]
        h0 = [by_query[c["case"]][t] for c in cal_cases
              if c["expected_tool"] != t]
        out[t] = {"h1_n": len(h1),
                  "h1_min": min(h1) if h1 else None,
                  "h1_max": max(h1) if h1 else None,
                  "h0_n": len(h0),
                  "h0_min": min(h0) if h0 else None,
                  "h0_max": max(h0) if h0 else None,
                  "h0_distinct": len(set(h0)),
                  "h0_constant": bool(h0) and len(set(h0)) == 1}
    return out


def _diagnostics(cases: list[dict], dists: list[dict]) -> dict:
    expected = [c["expected_tool"] for c in cases]
    preds = [max(d, key=d.get) for d in dists]
    winners = [max(d.values()) for d in dists]
    ok = [p == e for p, e in zip(preds, expected)]
    n = len(cases)
    lo, hi = _clopper_pearson(sum(ok), n)
    per_tool = {t: [sum(1 for e, k in zip(expected, ok)
                        if e == t and k),
                    sum(1 for e in expected if e == t)] for t in TOOLS}
    boundary_errors = []
    for a, b in BOUNDARY_PAIRS:
        for c, p, k in zip(cases, preds, ok):
            if k:
                continue
            if c["expected_tool"] == a and p == b:
                boundary_errors.append(f"{a}->{b}: {c['case']}")
            elif c["expected_tool"] == b and p == a:
                boundary_errors.append(f"{b}->{a}: {c['case']}")
    return {"n": n, "argmax_accuracy": sum(ok) / n,
            "ci95": [lo, hi], "ci_width_naive_in_sample": hi - lo,
            "saturated_winner_ge_098": sum(1 for w in winners
                                           if w >= 0.98),
            "confidently_wrong_ge_090": [
                {"case": c["case"], "expected": e, "predicted": p,
                 "winner": w}
                for c, e, p, w, k in zip(cases, expected, preds,
                                          winners, ok)
                if not k and w >= 0.90],
            "per_tool_accuracy": per_tool,
            "boundary_pair_errors": boundary_errors}


# ------------------------------------------------------------------ #
# Main                                                                 #
# ------------------------------------------------------------------ #
def _snapshot_only() -> None:
    """Write the input snapshot and print the values the owner pins
    in pass_authorization.json.  ZERO hosted calls, no API key, no
    authorization required."""
    sha = _ensure_snapshot()
    h = _snapshot_hashes()
    print(f"prompt_sha256_16:    {prompt_hash()}")
    print(f"snapshot_sha256_16: {sha}")
    for k in sorted(h):
        print(f"  {k}: {h[k]}")
    print("snapshot written; zero calls made — pin BOTH sha values in "
          "artifacts/exploration/pass_authorization.json")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--snapshot-only":
        _snapshot_only()
        return
    allowlist = _load_allowlist()
    allow_texts = {c["case"] for _, c in allowlist}
    api_key = os.environ.get("TYPESAFE_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("TYPESAFE_API_KEY is not set in the environment")

    state = _load_ledger()
    prompt_sha = prompt_hash()
    # snapshot FIRST — the authorization artifact binds to it
    snapshot_sha = _ensure_snapshot()
    pass_id, auth = _resolve_pass(state, prompt_sha, snapshot_sha)
    cap = auth["cap_attempts"]

    # pre-run guards: every recorded prompt version + the current one
    recorded = sorted({p.get("prompt_sha") for p in state["passes"].values()
                       if p.get("prompt_sha")} | {prompt_sha})
    _assert_heldout_clean(recorded, scan_log=True)

    # warmth measured, not assumed
    expected_misses = [q for q in sorted(allow_texts)
                       if not _exp_cache_path(q, prompt_sha).exists()]
    print(f"pass {pass_id}: {len(expected_misses)} cache miss(es) "
          f"expected of {len(allow_texts)} allowlisted queries "
          f"(cap {cap} attempts)")

    state["passes"][pass_id] = {
        "cap_attempts": cap, "attempts": 0, "prompt_sha": prompt_sha,
        "snapshot_sha": snapshot_sha, "model": JEV_MODEL,
        "expected_misses": len(expected_misses),
        "retry_allowance": auth.get("retry_allowance"),
        "pricing": auth.get("pricing"),
        "usd_ceiling": auth.get("usd_ceiling"),
        "usd_spent": 0.0,
        "approved_by": auth.get("approved_by"),
        "started": datetime.now(timezone.utc).isoformat(),
        "status": "running"}
    _save_ledger(state)

    queries = [c["case"] for _, c in allowlist]
    dists = _exp_score(queries, api_key, state, pass_id, prompt_sha,
                       snapshot_sha, allow_texts)
    by_query = dict(zip(queries, dists))

    # post-run guard: attempt log is the primary proof
    _assert_heldout_clean([prompt_sha], scan_log=True)

    # ---- E1/E2: cfar calibration at three targets (cache reads) ----- #
    cal_cases = [c for s, c in allowlist if s == "calibration"]
    h0, h1 = _split_routes(cal_cases)
    route_spread = _route_spread(cal_cases, by_query)
    targets = {}
    for target in TARGET_PFAS:
        try:
            evidence = cfar.calibrate_from_texts(
                {t: _exp_scorer(t, by_query) for t in TOOLS},
                h0_texts=h0, h1_texts=h1,
                target_pfa={t: target for t in TOOLS},
                prompts={t: canonical_prompt_content() for t in TOOLS},
                scorer_identity=SCORER_IDENTITY)
        except (cfar.exceptions.ValidationError,
                cfar.exceptions.CalibrationError) as e:
            # E1 finding, not a crash: saturated scores can make a
            # route's H0 a point mass (ValidationError) or starve tail
            # estimation (CalibrationError)
            targets[str(target)] = {"calibratable": False,
                                   "reason": f"{type(e).__name__}: {e}"}
            continue
        mismatches = evidence.manifest.verify_identity(SCORER_IDENTITY,
                                                       strict=True)
        if mismatches:
            raise SystemExit(f"scorer identity mismatch: {mismatches}")
        thresholds = {t: evidence.manifest.routes[t].threshold
                      for t in TOOLS}
        dh_cases = [c for s, c in allowlist if s == "dev_hard"]
        targets[str(target)] = {
            "calibratable": True,
            "thresholds": thresholds,
            "dev_hard": _coverage_stats(
                dh_cases, [by_query[c["case"]] for c in dh_cases],
                thresholds)}

    # ---- diagnostics (in-sample; dev/dev_hard are tuning data) ------ #
    diags = {name: _diagnostics([c for s, c in allowlist if s == name],
                                [by_query[c["case"]]
                                 for s, c in allowlist if s == name])
             for name in ("dev", "dev_hard")}

    attempts = state["passes"][pass_id]["attempts"]
    report = {
        "exploratory": True,
        "pass": int(pass_id),
        "prompt_sha": prompt_sha,
        "snapshot_sha": snapshot_sha,
        "model": JEV_MODEL,
        "allowlist": {"calibration": 60, "dev": 60, "dev_hard": 78,
                      "total": 198},
        "expected_cache_misses": len(expected_misses),
        "attempts_this_pass": attempts,
        "attempts_total_track": state["attempts_total"],
        "targets": targets,
        "route_spread": route_spread,
        "diagnostics": diags,
        "statistics_honesty": ("calibration coverage is in-sample; "
                               "dev/dev_hard are tuning data under "
                               "prompt iteration; tranche-2 sizing uses "
                               "conservative cluster-aware widths"),
        "cost_usd": (None if PRICING["usd_per_1k_input_tokens"] is None
                     else "computed per attempt in attempts.jsonl"),
    }
    (_EXP_DIR / f"pass_{pass_id}_report.json").write_text(
        json.dumps(report, indent=2, default=str))
    state["passes"][pass_id]["status"] = "complete"
    state["passes"][pass_id]["completed"] = \
        datetime.now(timezone.utc).isoformat()
    _save_ledger(state)

    print(f"\npass {pass_id} complete: {attempts} attempt(s), "
          f"{state['attempts_total']} track total")
    for t, v in targets.items():
        if not v.get("calibratable", True):
            print(f"  target {t}: NOT CALIBRATABLE — {v['reason']}")
            continue
        dh = v["dev_hard"]
        print(f"  target {t}: dev_hard coverage "
              f"{dh['coverage']:.1%}, joint {dh['joint_correctness']:.1%}")
    print(f"  dev_hard argmax: {diags['dev_hard']['argmax_accuracy']:.1%} "
          f"(naive in-sample CI width "
          f"{diags['dev_hard']['ci_width_naive_in_sample']:.1%})")
    print("  held-out guard: clean (attempt log scanned)")
    print(f"artifact: artifacts/exploration/pass_{pass_id}_report.json")


if __name__ == "__main__":
    main()
