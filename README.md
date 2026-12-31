# orikta.scouting

Ask a real scouting question. Get a data-backed answer.

![Demo](assets/new_orikta.png)

---

orikta.scouting is a football scouting app with a FastAPI backend and a lightweight static chat UI.

You type a question in plain English or French — *"Is Mbappe better as a 9 or a left winger?"* — and the app fetches live player statistics from **API-football**, runs deterministic grading and percentile ranking against the full league pool, then feeds your exact question plus all that data to an LLM (**Mistral** or **Groq**). The scout report opens by directly answering what you asked, then backs it up with metric-level evidence.

---

## How it works

0. **A calibrated gate runs before anything** — a scope gate refuses out-of-scope queries (predictions, betting, trivia, injections) in ~0.3s without a single LLM call. It is scored by the Jev decision model with a threshold calibrated by [cfar](https://pypi.org/project/cfar/) under an explicit false-alarm budget (see `GATES.md`), and fails open: no key, no manifest, or an API outage degrades to the ungated pipeline. A second gate (rewrite-skip) exists but is **disabled by default** — its false positives broke follow-up reference resolution for a ~0.5s saving; re-enable with `ORIKTA_REWRITE_SKIP_GATE=1`.
1. **You ask a question** in natural language — an **agentic orchestrator** (LLM loop) plans the work: it calls the right tools (analyze / compare / grade / similar / discover / trend / shortlist / market_value), observes their outputs, and chains steps when the query needs more than one (e.g. *"find the best U21 left-back in Ligue 1, then compare him with Bellingham"* → discover → compare). Follow-ups are resolved into standalone questions by a rewriter ("compare with Upamecano" → "Analyze Saliba and compare Saliba with Upamecano").
2. **The pipeline fetches data** — per-90 stats, percentile grades against the league pool, season-over-season trends, role fit scores.
3. **An answer layer always answers your question** — after the loop ends, one narrative call answers the initial question grounded in the collected tool outputs; the full reports, tables, and graphs are shown beneath it, verbatim.
4. **Every claim is data-backed** — inline metric citations (`Progressive Passes — 92p`), a ceiling verdict, and a recruitment action (Sign / Monitor / Reject).

---

## Features

- **Conversational interface**: ask tactical questions, get tailored answers grounded in real data.
- **Agentic multi-step queries**: the orchestrator chains tools when needed — *"find the best young strikers in Ligue 1 and analyze the top one"* runs discover → analyze.
- **Trend analysis**: multi-season stat evolution — *"is Elye Wahi improving?"* returns per-90 deltas, minutes progression, percentile drift vs the league pool, and a verdict.
- Single-player scouting or two-player head-to-head comparison.
- **Player discovery**: shortlist players by position, age, league, club, and nationality — "Find the best U21 left-backs in Ligue 1", "qui est le meilleur milieu de Marseille ?", or "Quels sont les meilleurs joueurs belges ?" (nationality queries default to the Big-5 scope) return ranked, graded lists. Minimum-minutes filters supported ("best central defenders in Ligue 1 with minimum 800 minutes").
- **Grading out of 100**: every player gets a role grade /100 against league-tier-adjusted benchmarks — ask "What grade does Saliba get?" or "Rate Yamal out of 100" for the grade alone, with role override ("how would X grade as a DM?").
- **Pre-pipeline gate**: statistically calibrated (cfar + Jev) — out-of-scope queries and prompt injections are blocked before any LLM call. Fail-open by design.
- **Persistent shortlists (memory)**: save players for later and recall them in follow-up queries — *"save the top 3 to my shortlist"*, then *"analyze the first player on my shortlist"* (SQLite-backed; ask *"view my shortlist"* to list them).
- **Chat history**: conversations persist server-side (SQLite) — reload the page or switch devices and pick up any past thread from the sidebar.
- **Team Builder**: pick a formation, slot in players, get role-fit grades on a visual pitch diagram.
- Deterministic layer: per-90 stats, percentile grades, role fit score, head-to-head deltas, profile similarity, play-style fit.
- **Fast preview**: skip the answer synthesis for instant data-only output.
- English UI; LLM narrative output supports English & Français.
- Pluggable LLM backend: Mistral (default) or Groq.
- Works **locally** or **online** (self-hosted: any VPS behind nginx, or plain uvicorn).

---

## Requirements

- Python 3.11+ (tested on 3.12)
- API-football key (`API_FOOTBALL_KEY`)
- At least one LLM provider key: `MISTRAL_API_KEY` (default) or `GROQ_API_KEY`

---

## Quick Start

```bash
# 1) Clone & enter
git clone https://github.com/Leow92/orikta.scouting.git
cd orikta.scouting

# 2) Install dependencies
pip install -r requirements.txt

# 3) Create a .env file with your API keys
cp .env.example .env   # then fill in your keys

# 4) Run the app
uvicorn server:app --reload
```

### Environment variables

| Variable | Required | Description |
|---|---|---|
| `API_FOOTBALL_KEY` | Yes | API-football v3 key |
| `MISTRAL_API_KEY` | When using Mistral (default) | Mistral API key |
| `GROQ_API_KEY` | When using Groq | Groq API key |
| `LLM_PROVIDER` | No | `"mistral"` (default) or `"groq"` |
| `MISTRAL_NARRATIVE_MODEL` | No | Override narrative model (default: `mistral-5-0-flash`; `mistral-small-2603` = older fast variant) |
| `MISTRAL_ROUTER_MODEL` | No | Override router model (default: `mistral-5-nano`) |
| `GROQ_NARRATIVE_MODEL` | No | Override Groq narrative model |
| `GROQ_ROUTER_MODEL` | No | Override Groq router model |
| `QA_USER` / `QA_PASSWORD` | No | Owner login for the web UI (auth disabled when unset) |
| `GUEST_USER` / `GUEST_PASSWORD` | No | Optional guest account — second credential pair with its own session identity |
| `TYPESAFE_API_KEY` | No | Jev decision model (TypeSafe) — powers the pre-pipeline gate; fails open when unset |
| `ORIKTA_REWRITE_SKIP_GATE` | No | Set to `1` to re-enable the rewrite-skip gate (disabled by default — follow-ups always go through the rewriter) |
| `ORIKTA_MV_TIMEOUT` | No | Per-player deadline in seconds for market-value lookups (default `15`); a timed-out player shows "value not found" instead of blocking the report |
| `ORIKTA_AF_MIN_INTERVAL` | No | Minimum spacing between live API-football requests in seconds (default `0.25`; cache hits are not paced) |
| `ORIKTA_TM_MIN_INTERVAL` | No | Minimum spacing between live Transfermarkt requests in seconds (default `1.0`; cache hits are not paced) |
| `SESSION_SECRET` | No | Secret used to sign session cookies (`openssl rand -hex 32`) |
| `CORS_ORIGINS` | No | Public origin, e.g. `https://qa.modular-ai.eu` |

---

## Usage

### Chat interface

The app is a chat: type your question at the bottom, reports render inside the conversation, and each answer carries its pipeline logs (collapsed) and an HTML export. Suggestion chips get you started on an empty chat; **New chat** in the sidebar clears the thread.

### Sidebar options

- **Fast preview (skip LLM)** for deterministic-only mode
- **Verbose logs**
- **Shortlists** — saved players from "save the top 3 to my shortlist" style queries
- **New chat**

### Ask anything about a player or a duel

The app routes your question automatically — no commands, no forms.

**Single player**
```
Is Mbappe better as a number 9 or as a left winger?
Is Bellingham better as a box-to-box or a deep-lying playmaker?
Can Pedri adapt to a high-press system?
Is Yamal ready to lead the line at a Champions League club?
What grade does Saliba get? / Rate Yamal out of 100
```

**Discovery**
```
Find the best U21 left-backs in Ligue 1
Best central defenders in Ligue 1 with minimum 800 minutes
Quels sont les meilleurs joueurs belges ?
Who are the top scorers of Anderlecht?
Doué est blessé, qui peut le remplacer en Ligue 1 ?
```

**Head-to-head comparison**
```
Who fits a transition play style better — Bellingham or Vinícius Jr.?
Who would thrive more in a crossing-heavy system — Saka or Salah?
Should we sign Haaland or Mbappé for a possession-based side?
Compare Pedri vs Bellingham for a 4-3-3 pressing system
```

### What you get

- Per-90 stats table and percentile grades vs. the full league pool
- Spider / radar chart (single or dual overlay)
- LLM scouting report — opens by answering your question directly, backs every claim with `Metric — XXp` citations, closes with a ceiling verdict and recruitment action

---

## Agent evals

The orchestrator's routing intelligence is covered by a golden-query eval suite — real LLM turns, stubbed tools (no API cost), asserting tool sequences, arguments, language, and which outputs survive into the final answer:

```bash
python evals/run_evals.py                # full suite (~30s, ~$0.01)
python evals/run_evals.py --filter chain # subset by id
```

Run it after any prompt or model change — it catches routing regressions (dropped outputs, invented names, misrouted queries) before they reach users. Unit tests (`pytest`) cover the deterministic layers; evals cover the agent's brain.

The pre-pipeline gates have their own calibration workflow — Jev-scored H0/H1 datasets, cfar threshold fitting under a 2% false-alarm budget, held-out validation:

```bash
python evals/calibrate_gates.py          # calibrate + validate + save manifests
```

Editing a gate template requires recalibration — a test enforces it.

## Deterministic vs LLM

| Layer | What it does |
|---|---|
| **Deterministic** | Per-90 stats, percentile grades, role fit score, head-to-head deltas, spider chart — tools are data-only, no LLM, fully reproducible |
| **LLM narrative** | The answer layer is the single writer: answers your question, then delivers a metric-backed tactical report with ceiling verdict and recruitment action |
| **Fast preview** | Skips the answer synthesis — instant data-only results |

---

## Project Layout

```
server.py                           # FastAPI app: chat API (SSE), auth (owner + guest), static UI
web/                                # Static chat UI (index.html, style.css, app.js)
agents/router.py                    # Agentic orchestrator loop (plan → tool → observe → iterate)
agents/gates.py                     # Pre-pipeline gates (cfar-calibrated, Jev-scored, fail-open)
tools/analyze.py                    # Single-player pipeline
tools/compare.py                    # Two-player pipeline
tools/discover.py                   # Player discovery (position/age/league/club/nationality shortlists)
tools/grade.py                      # Standalone grading tool (role override supported)
tools/similar.py                    # Statistical profile similarity (shape + level blend)
tools/shortlist.py                  # SQLite-backed saved shortlists (add/view/clear)
tools/trend.py                      # Multi-season stat evolution (deltas, drift, verdict)
tools/market_value.py               # Transfermarkt market values for 1-10 named players (table + history chart)
tools/grading.py                    # Role weights, /100 grading, play-style presets
tools/team_builder.py               # Formation definitions, slot fetch & grade, team scoring
utils/jev_client.py                 # Jev decision model client (TypeSafe, pinned model)
evals/gate_datasets.py              # Gate H0/H1 datasets + global held-out split
evals/calibrate_gates.py             # Gate calibration workflow (score → calibrate → validate)
config/gate_out_of_scope.json       # cfar manifest — scope gate threshold
config/gate_rewrite_skip.json       # cfar manifest — rewrite gate threshold (gate disabled by default)
GATES.md                            # Gates write-up: context, process, results, caveats
utils/api_football.py               # REST client for API-football v3
utils/percentile_engine.py          # Per-90 conversion, percentile computation, scout DataFrame
utils/llm_client.py                 # Mistral / Groq LLM client (provider-agnostic API)

utils/lang.py                       # Bilingual helpers (_t, _is_fr)
utils/pipeline_log.py               # Prompt/response size logging
utils/traces.py                     # Structured JSONL traces per query (.data/traces/)
prompts/router.j2                   # Router system prompt (active)
prompts/answer.j2                   # Answer layer — the single writer: direct answer,
                                    # verdict + recruitment action (active)
prompts/rewriter.j2                 # Follow-up rewriter (references → standalone query)
prompts/gate_out_of_scope.j2        # Scope gate scorer instruction (calibrated artifact)
prompts/gate_rewrite_skip.j2        # Rewrite gate scorer instruction (calibrated artifact)

prompts/lang.py                     # lang_constraint(), glossary_block(), role_guide()
prompts/render.py                   # Jinja2 renderer (auto-injects is_fr)
ui/graph.py                         # Spider / radar charts (Plotly)
ui/pitch.py                         # Interactive pitch diagram (Plotly)
ui/citations.py                     # Answer citation layer ([n] markers → pills + sources)
ui/status.py                        # Live one-line pipeline status
```

---

## Deployment

The app runs both **locally** and on any VPS:

- `uvicorn server:app --host 127.0.0.1 --port 8000` behind nginx (reverse proxy)
- TLS via certbot / Let's Encrypt
- All env vars live in `.env` on the server

---

## Credits

Built with:

- [FastAPI](https://fastapi.tiangolo.com) — web server
- [API-football](https://www.api-football.com) — player statistics
- [Mistral AI](https://mistral.ai) — default LLM provider
- [Groq](https://groq.com) — alternative LLM provider
- [cfar](https://pypi.org/project/cfar/) — statistical calibration for the pre-pipeline gates
- [TypeSafe Jev](https://typesafe.ai) — decision model scoring the gates

Built by [Léonard Baesen-Wagner](https://www.linkedin.com/in/leonard-baesen-wagner/)
