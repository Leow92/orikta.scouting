# prompts/

Every LLM prompt is a Jinja2 template, rendered through `render()` in
`render.py` (auto-injects `is_fr` from the `language` kwarg).

## Active templates

| Template | Used by | What it does |
|---|---|---|
| `router.j2` | `agents/router.py` | Orchestrator system prompt (tool dispatch, routing rules) |
| `answer.j2` | `agents/router.py` | Answer layer — the single writer: direct answer + scaled backing points |
| `rewriter.j2` | `utils/rewriter.py` | Follow-up rewriter — references → standalone query |
| `gate_out_of_scope.j2` | `agents/gates.py` | Scope-gate scorer instruction (Jev) |
| `gate_rewrite_skip.j2` | `agents/gates.py` | Rewrite-gate scorer instruction (Jev) |
| `_lang_constraint.j2` | included by others | Language constraint partial |

## Change rules

- **One file per prompt, no version suffixes** — git history is the
  changelog; behavioral changes are ordinary commits.
- **Gate templates are calibrated artifacts**: editing one requires
  recalibration (`evals/calibrate_gates.py`) — the manifest records the
  exact prompt text and cfar verifies it at runtime, so a stale manifest
  is detected (warning) and thresholds are invalid until recalibrated.
- **Superseded prompts live in `archive/prompts/`** (excluded from
  deploys); git history is the ultimate record.
