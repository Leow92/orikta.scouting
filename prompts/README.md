# prompts/

Every LLM prompt is a versioned Jinja2 template, rendered through
`render()` in `render.py` (auto-injects `is_fr` from the `language` kwarg).

## Active templates

| Template | Used by | What it does |
|---|---|---|
| `router_v0.5.j2` | `agents/router.py` | Orchestrator system prompt (tool dispatch, routing rules) |
| `answer_v0.3.j2` | `agents/router.py` | Answer layer — direct answer + scaled backing points |
| `rewriter_v0.1.j2` | `utils/rewriter.py` | Follow-up rewriter — references → standalone query |
| `player_summary_v0.3.j2` | `utils/llm_analysis_player.py` | Single-player scouting narrative |
| `comparison_deep_v0.3.j2` | `utils/llm_analysis_comparison.py` | Head-to-head comparison narrative |
| `gate_out_of_scope_v0.4.j2` | `agents/gates.py` | Scope-gate scorer instruction (Jev) |
| `gate_rewrite_skip_v0.1.j2` | `agents/gates.py` | Rewrite-gate scorer instruction (Jev) |
| `_lang_constraint.j2` | included by others | Language constraint partial |

## Versioning rules

- **Bump the version to edit**: copy `X_v0.N.j2` → `X_v0.(N+1).j2`, point the
  caller at the new file. Never edit an active template in place when the
  change is behavioral — the version is the changelog.
- **Gate templates are calibrated artifacts**: editing one requires
  recalibration (`evals/calibrate_gates.py`) — the manifest records the
  prompt and a test fails on drift.
- **Old versions live in `archive/prompts/`** (excluded from deploys);
  git history is the ultimate record.
