# orikta.scouting

Ask a real scouting question. Get a data-backed answer.

![Demo](assets/demo-bellingham.png)

---

orikta.scouting is a football scouting app with a FastAPI backend and a lightweight static chat UI.

You type a question in plain English or French — *"Is Mbappe better as a 9 or a left winger?"* — and the app fetches live player statistics from **API-football**, runs deterministic grading and percentile ranking against the full league pool, then feeds your exact question plus all that data to an LLM (**Mistral** or **Groq**). The scout report opens by directly answering what you asked, then backs it up with metric-level evidence.

---

## How it works

1. **You ask a question** in natural language — an **agentic orchestrator** (LLM loop) plans the work: it calls the right tools (analyze / compare / similar / discover / trend / shortlist), observes their outputs, and chains steps when the query needs more than one (e.g. *"find the best U21 left-back in Ligue 1, then compare him with Bellingham"* → discover → compare).
2. **The pipeline fetches data** — per-90 stats, percentile grades against the league pool, season-over-season trends, role fit scores.
3. **An answer layer always answers your question** — after the loop ends, one narrative call answers the initial question grounded in the collected tool outputs; the full reports, tables, and graphs are shown beneath it, verbatim.
4. **Every claim is data-backed** — inline metric citations (`Progressive Passes — 92p`), a ceiling verdict, and a recruitment action (Sign / Monitor / Reject).

---

## Features

- **Conversational interface**: ask tactical questions, get tailored answers grounded in real data.
- **Agentic multi-step queries**: the orchestrator chains tools when needed — *"find the best young strikers in Ligue 1 and analyze the top one"* runs discover → analyze.
- **Trend analysis**: multi-season stat evolution — *"is Elye Wahi improving?"* returns per-90 deltas, minutes progression, percentile drift vs the league pool, and a verdict.
- Single-player scouting or two-player head-to-head comparison.
- **Player discovery**: shortlist players by position, age, league, and club — "Find the best U21 left-backs in Ligue 1" or "qui est le meilleur milieu de Marseille ?" return ranked, graded lists.
- **Persistent shortlists (memory)**: save players for later and recall them in follow-up queries — *"save the top 3 to my shortlist"*, then *"analyze the first player on my shortlist"* (SQLite-backed; ask *"view my shortlist"* to list them).
- **Chat history**: conversations persist server-side (SQLite) — reload the page or switch devices and pick up any past thread from the sidebar.
- **Team Builder**: pick a formation, slot in players, get role-fit grades on a visual pitch diagram.
- Deterministic layer: per-90 stats, percentile grades, role fit score, head-to-head deltas, profile similarity, play-style fit.
- **Fast preview**: skip the LLM call for instant deterministic output.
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
| `MISTRAL_NARRATIVE_MODEL` | No | Override narrative model (default: `mistral-small-2603`; `mistral-5-flash` for max quality, slower) |
| `MISTRAL_ROUTER_MODEL` | No | Override router model (default: `mistral-5-nano`) |
| `GROQ_NARRATIVE_MODEL` | No | Override Groq narrative model |
| `GROQ_ROUTER_MODEL` | No | Override Groq router model |
| `QA_USER` / `QA_PASSWORD` | No | Login gate for the web UI (auth disabled when unset) |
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

## Deterministic vs LLM

| Layer | What it does |
|---|---|
| **Deterministic** | Per-90 stats, percentile grades, role fit score, head-to-head deltas, spider chart — no LLM, fully reproducible |
| **LLM narrative** | Answers your question, then delivers a metric-backed tactical report with ceiling verdict and recruitment action |
| **Fast preview** | Skips the LLM call entirely — instant deterministic results |

---

## Project Layout

```
server.py                           # FastAPI app: chat API (SSE), auth, shortlists, static UI
web/                                # Static chat UI (index.html, style.css, app.js)
agents/router.py                    # Agentic orchestrator loop (plan → tool → observe → iterate)
tools/analyze.py                    # Single-player pipeline
tools/compare.py                    # Two-player pipeline
tools/discover.py                   # Player discovery (position/age/league shortlists)
tools/shortlist.py                  # SQLite-backed saved shortlists (add/view/clear)
tools/trend.py                      # Multi-season stat evolution (deltas, drift, verdict)
tools/grading.py                    # Role weights, grading, play-style presets
tools/team_builder.py               # Formation definitions, slot fetch & grade, team scoring
utils/api_football.py               # REST client for API-football v3
utils/percentile_engine.py          # Per-90 conversion, percentile computation, scout DataFrame
utils/llm_client.py                 # Mistral / Groq LLM client (provider-agnostic API)
utils/llm_analysis_player.py        # Single-player LLM workflow
utils/llm_analysis_comparison.py    # Comparison LLM workflow
utils/lang.py                       # Bilingual helpers (_t, _is_fr)
utils/pipeline_log.py               # Prompt/response size logging
utils/traces.py                     # Structured JSONL traces per query (.data/traces/)
prompts/router.j2                   # Router system prompt (Jinja2)
prompts/player_summary_v0.3.j2      # Single-player narrative template (active)
prompts/comparison_deep_v0.3.j2    # Comparison narrative template (active)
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

Built by [Léonard Baesen-Wagner](https://www.linkedin.com/in/leonard-baesen-wagner/)
