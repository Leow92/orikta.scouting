# Labeling guide (freeze candidate — v1)

Adjudicate every case against the CURRENT scorer prompt
(`prompts/tool_router_v0.2.json`). When this guide is frozen, its hash is
recorded with the calibration manifest; any change invalidates prior
results.

## Label = the FIRST tool the router should call

For chained queries, label the first tool only ("Analyze the first
player on my shortlist" → `shortlist`, not `analyze`). Chained-sequence
calibration is deferred.

## Decision rules (in order)

1. **Saving or recalling saved players** → `shortlist`. Signals:
   "save", "add to my shortlist", "keep", "who's on my shortlist",
   "the ones we saved", "garde", "ma shortlist", "ceux qu'on a gardés".
2. **Exactly two named players** → `compare`. Signals: "vs", "or"
   (binary choice), "better than", "contre", "qui est le meilleur entre".
3. **One named player + development/form/evolution over time** →
   `trend`. Signals: "improving", "evolved", "progressing", "declined",
   "season over season", "progresse", "évolué", "trajectoire".
   Current-level phrasing ("is X good enough…?", "what is X's ceiling?",
   "right now") → `analyze`, NOT `trend`.
4. **One named player + similar/replacement/profile-match** →
   `similar`. Signals: "plays like", "similar to", "replace X",
   "ressemble à", "joue comme", "remplacer". Boundary with analyze:
   a question ABOUT the named player himself (his level, his fit, his
   verdict) → `analyze`; a question about FINDING OTHER players like him
   → `similar`. "Is X the right profile for us?" → analyze; "find me
   profiles like X" → similar. Archetype-seeking phrasing is `similar`
   even though only one player is named (owner adjudication,
   2026-12-23): "Un Yamal pour notre équipe, ça existe ?" → similar
   (Yamal is the profile; the question asks whether ANOTHER player
   matching it exists); "Yamal est-il le bon profil pour notre
   équipe ?" → analyze (asks about Yamal himself). Same rule as "Find
   me the next Bellingham" → similar.
5. **One named player, anything else** (report, verdict, role fit,
   ceiling, signing advice) → `analyze`.
6. **No player name + criteria** (position, league, club, age,
   leaderboard) → `discover`.

## Tracked boundary pairs (each reported separately)

analyze↔trend · analyze↔compare · analyze↔similar · similar↔discover ·
discover↔shortlist · compare↔trend · compare↔shortlist (round-3.1
additions — H56/H57/H58 carried wrong pair labels). No single pair's
oversampling may hide another — per-pair error counts are always
reported individually.

## expected_args conventions

- `analyze`/`trend`: `{"players": [full name as typed]}`.
- `compare`: `{"players": [name A, name B]}` — order as written.
- `similar`: `{"players": [name], "league": scope or null}` —
  replacement queries scoped to the named competition; transfer-market
  phrasing → `"Big 5"`.
- `discover`: `{"criteria": {position (ENGLISH, normalized), league,
  club, max_age, top_n, rank_by}}` — nulls explicit; `top_n: null`
  means the router default (5) — record a count only when the query
  states one.
- `shortlist`: `{"operation": "add"|"view"|"clear", "players": […],
  "list_name": …}`.

## Language

Label `language` from the query text (fr signals: analyser, comparer,
joueur, rapport, est-ce que, qui…). Both languages must appear in every
split. Tool labels are language-independent.

## Splits

- Authoring is **cluster-first** (see DATASET_PROTOCOL.md): design the
  cluster taxonomy, assign clusters and player pools to splits, then
  author. Cluster IDs are disjoint across splits; no player name may
  appear in both splits in any role.
- calibration / held-out must be disjoint for exact AND near-duplicate
  cases (same player + same intent, reworded → near-duplicate —
  partial roster overlaps count).
- dev.json cases are never reused in either split.
- Balance: equal per-tool counts per split (5 EN + 5 FR per tool);
  split-level strata 24/18/12/6 with per-tool distributions that
  differ across splits; boundary pairs deliberately over-represented
  relative to production traffic.
- Review/missing-context cases carry independent boolean flags
  (`missing_context`, `chained`, `two_way`) — not a mutually exclusive
  kind; chained cases record `first_tool`.

## Disagreements

A case any adjudicator is unsure about is labeled `uncertain` and
EXCLUDED from both splits — never resolved by majority guess.
