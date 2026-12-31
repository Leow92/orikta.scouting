# Pre-Pipeline Gates — out_of_scope & rewrite_skip

Two independent gates run **before** the agent pipeline, scored by the Jev
decision model (TypeSafe) and calibrated with [cfar](https://pypi.org/project/cfar/) 0.7.0.

| Gate | Fires when | Effect |
|---|---|---|
| `out_of_scope` | query is not football-player scouting | block before the router loop |
| `rewrite_skip` | a follow-up is already standalone | skip the rewriter LLM call |

**Status:** `rewrite_skip` is **disabled by default** — a production false
positive (a pronoun follow-up like "compare le avec Isak" scored as
standalone) left the reference unresolved and broke the answer, while its
only value was ~0.5s of latency. Follow-ups now always go through the
rewriter (v0.2 returns standalone queries unchanged). Re-enable with
`ORIKTA_REWRITE_SKIP_GATE=1`. `out_of_scope` is live at v0.8
(threshold 0.0491, H1 recall 1.00).

---

## 1. Context & need

**Problem 1 — junk queries.** "Who will win the Champions League?" used to
travel the full pipeline: router LLM turns, a late refusal, ~5s wasted and a
bad UX. The router's own blocked path exists, but it pays for the loop first.

**Problem 2 — rewriter tax.** Every multi-turn message paid a rewriter LLM
call to resolve references — even obviously standalone ones like
"Analyze Saliba". Most follow-ups in practice are standalone; the call is
pure latency and cost.

**Need.** Cheap, calibrated, *statistically justified* go/no-go decisions
before the pipeline — not hand-tuned score cutoffs. A wrong block of a
legitimate query is the costliest error, so the gates must carry an explicit
false-alarm budget and fail open on any infrastructure problem.

---

## 2. Architecture

```
message ── has history? ── yes ──> rewrite_skip gate ── fires ──> skip rewriter
                │                        │ passes
                │                        v
                │                   rewriter (LLM)
                v                        v
            resolved query ──────> out_of_scope gate ── fires ──> block + refusal
                                         │ passes
                                         v
                                    router loop
```

The scope gate runs **on the resolved query**: raw follow-up fragments
("and with 400 minutes") are ambiguous standalone; after rewriting they are not.

| File | Role |
|---|---|
| `prompts/gate_out_of_scope.j2` | scorer instruction (scope) |
| `prompts/gate_rewrite_skip_v0.1.j2` | versioned scorer instruction (rewrite) |
| `utils/jev_client.py` | Jev Noul client — model pinned `jev-1.16.0` |
| `evals/gate_datasets.py` | H0/H1 datasets + global held-out split |
| `evals/calibrate_gates.py` | calibration workflow (cached scoring → calibrate → validate) |
| `config/gate_out_of_scope.json` | cfar manifest — scope threshold |
| `config/gate_rewrite_skip.json` | cfar manifest — rewrite threshold |
| `agents/gates.py` | runtime gates — lazy load, fail-open, direct threshold read |
| `server.py` | pipeline wiring |
| `tests/test_gates.py` | offline tests (synthetic manifests, mocked Jev) |

**Contracts:**
- **Fail-open everywhere.** Missing manifest, missing API key, Jev outage,
  corrupt file → that gate disables itself, pipeline unchanged. One corrupt
  file disables only its own gate.
- **Thresholds are calibrated artifacts**, not config. Each manifest records
  the threshold, the exact prompt, the scorer identity, and calibration
  samples. Runtime warns on prompt drift; a test fails if a template edit
  isn't recalibrated.
- **Independent decisions.** Each gate reads its own
  `manifest.routes[route].threshold` and compares `score >= threshold`.
  (`RuntimeGate.evaluate` is for competing routes — wrong tool here.)

---

## 3. Process

1. **Datasets** (`evals/gate_datasets.py`) — hand-written + template-expanded:
   - `out_of_scope`: ~590 H0 (legit, incl. near-misses: transfer hypotheticals,
     leaderboards, French phrasings, injury replacements, club/nationality
     discovery, playing-style, current form) / 87 H1 (predictions, betting,
     trivia, GOAT debates, jailbreaks)
   - `rewrite_skip`: 406 H0 (pronouns, ellipsis, imperative continuations) /
     82 H1 (fully standalone questions)
   - Held-out assignment: **global sha256 hash-parity** over all texts —
     cross-route overlap is impossible by construction.
2. **Scoring** — Jev Noul returns a calibrated probability in `[0,1]`; that
   is the native score channel cfar calibrates. Scores cached on disk
   (`evals/.gate_scores_cache.json`, gitignored) keyed by
   `sha256(model|prompt|text)` — reruns never re-pay API calls.
3. **Calibration** — per-route PFA budget 2% each (union 3.96% ≤ 5% system
   budget). cfar fits the H0 tail (EVT + Monte Carlo) and sets the cutoff
   that respects the budget.
4. **Held-out validation** — exact Clopper-Pearson CIs; cfar refuses
   calibration/held-out overlap.

**Five iterations, each driven by production false positives:**

| Audit finding | Fix |
|---|---|
| Cross-route text overlap in the held-out split | global hash-parity assignment |
| Raw fragments ("and with 400 minutes") scored as out-of-scope standalone | scope gate moved **after** the rewriter |
| 0.06 probability atom + 0.07–0.16 uncertainty band | grew H0 datasets, few-shot boundary examples, per-route budgets |
| Injury-replacement & club-level queries blocked (v0.2) | new H0 families + instructions |
| Nationality queries blocked (v0.3); form/grade phrasings blocked (v0.4); playing-style blocked (v0.5) | same loop — the honest-uncertainty band shrinks each round |
| Identity/capability queries blocked (v0.6) | identity H0 family + router identity rule |
| Stat-count & club-affiliation queries blocked (v0.7) | 8 H0 entries + 6 template families |
| Market-value queries for named players blocked (v0.8); elliptical correction fragments blocked ("pour le poste de gardien pardon") | market-value H0 cases + 2 template families; correction-refinement rule in the prompt + 2 template families |

**Result (v0.5 snapshot — scope gate has since moved to v0.8, threshold 0.0491, H1 recall 1.00):**

| Route | Threshold | H1 recall (calib) | Held-out exceedances | Verdict |
|---|---|---|---|---|
| `out_of_scope` | 0.0409 | 1.00 | inconclusive-band | inconclusive |
| `rewrite_skip` | 0.0381 | 0.97 | 1/196 = 0.51% [0.01, 2.81] | inconclusive |

H1 recall on held-out: **100% both** — no legitimate query misblocked, no
standalone follow-up wrongly rewritten. "Inconclusive" is a sample-size
verdict (needs ~2× held-out data for conclusive), not a product failure.
Live: junk query blocked in ~0.3s at score 0.990; legit phrasings score
0.01–0.02; junk/injection/trivia score 0.96+ — the separation widens with
every iteration.

---

## 4. What was good — cfar

- **Thresholds with receipts.** EVT tail fitting under an explicit PFA
  budget replaces hand-tuned cutoffs; the manifest is an auditable artifact.
- **Honest verdicts.** "Inconclusive is not validated" with exact
  Clopper-Pearson CIs — it structurally refuses overclaiming.
- **Refuses degenerate calibration.** It rejected constant synthetic scores
  ("scores are constant", "degenerate tail: zero variance").
- **Deterministic reruns.** Recalibration reproduced identical thresholds.
- **Drift-aware by design.** Prompt + scorer identity recorded; runtime
  drift detection is one comparison away.

## 5. What could be improved

- **Conclusive verdicts need ~2× held-out data.** The calibration script is
  cached and re-runnable; growing datasets is the cheap path to "validated".
- **Template clustering.** Held-out texts are siblings of calibration texts
  (template-expanded). Hand-written held-out texts would make the validation
  stricter.
- **DriftMonitor not wired.** cfar ships it; logging production scores on
  labeled benign traffic would catch scorer drift post-deploy.
- **Gate telemetry** is recorded (per-gate kinds, Jev token usage) in the
  admin dashboard — production score drift monitoring is a natural next step.
- **Single-scorer pinning.** Thresholds are only valid for `jev-1.16.0` +
  the exact templates. A model upgrade is a full recalibration — by design,
  but it is a maintenance cost.

---

*To iterate on a gate prompt: copy to `gate_<route>_v0.(N+1).j2`, point
`GATE_TEMPLATES` at it, rerun `evals/calibrate_gates.py`. The drift test
forces that order.*
` at it, rerun `evals/calibrate_gates.py`. The drift test
forces that order.*
