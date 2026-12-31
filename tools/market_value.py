# tools/market_value.py
#
# Market-value tool: current Transfermarkt values for one or more named
# players, with a value-history chart.  Answers direct market-value
# questions ("what is X worth?", "compare the values of these 5 players")
# in ONE call — the analyze/compare tools stay for full evaluations and
# head-to-heads.  Data-only output: the answer layer (router terminal) is
# the single writer; tools never call the LLM themselves.

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, wait

from utils.api_football import (
    search_player, pick_best_player, current_season,
)
from utils.lang import _is_fr
from utils.transfermarkt import market_value_enrichment, _fmt_eur, search_name
from ui.graph import (create_market_value_figure,
                      create_market_value_figure_multi)
import utils.pipeline_log as pipeline_log

SEPARATOR = "\n\n---\n\n"

# One call handles the whole query — cap keeps a runaway argument list
# from fanning out into dozens of TM lookups.  10 covers top-10 queries
# (the most common multi-player ask) in a single call.
MAX_PLAYERS = 10


def _t(en: str, fr: str, language: str) -> str:
    return fr if _is_fr(language) else en


def _resolve_player(name: str) -> tuple[str, int | None, dict] | None:
    """API-football lookup → (display_name, af_id, player_info), or None
    when no player matches (either season)."""
    season = current_season()
    results = search_player(name, season=season)
    if not results:
        results = search_player(name, season=season - 1)
    if not results:
        return None
    player_obj = pick_best_player(results, name)
    if not player_obj:
        return None
    info = player_obj.get("player") or {}
    display = info.get("name") or name.title()
    return display, info.get("id"), info


def _enrichment_for(name: str) -> tuple[str, dict | None]:
    """(display_name, enrichment-or-None) — fail-soft per player."""
    resolved = _resolve_player(name)
    if not resolved:
        pipeline_log.log(f"[market_value] Not in API-football: {name}",
                         level="info")
        # The player can still exist on Transfermarkt (AF's search index is
        # narrower than its squad data) — fall back to a by-name TM lookup.
        try:
            enr = market_value_enrichment(None, name)
        except Exception as e:
            pipeline_log.log(f"[market_value] Enrichment failed for {name}: {e}",
                             level="warning")
            enr = None
        if not enr:
            pipeline_log.log(f"[market_value] No Transfermarkt data for {name}",
                             level="info")
        return name.title(), enr
    display, af_id, info = resolved
    try:
        enr = market_value_enrichment(af_id, search_name(info) or display)
    except Exception as e:
        pipeline_log.log(f"[market_value] Enrichment failed for {display}: {e}",
                         level="warning")
        enr = None
    if not enr:
        pipeline_log.log(f"[market_value] No Transfermarkt data for {display}",
                         level="info")
    return display, enr


def market_value_report(
    players: list[str],
    language: str = "English",
    user_query: str = "",
) -> str:
    """
    Market-value report for 1..MAX_PLAYERS named players:
      - one table row PER PLAYER (Player | Market value | Club) — each
        player's value is citable via their own name token, never an
        ambiguous all-players "Market value" pill
      - value-history chart (single or multi-series)
    Fail-soft per player: a missing player or value never blocks the report.
    """
    names = [str(p).strip() for p in (players or []) if str(p).strip()]
    if not names:
        return _t("⚠️ Please provide at least one player name.",
                  "⚠️ Merci de fournir au moins un nom de joueur.", language)
    if len(names) > MAX_PLAYERS:
        names = names[:MAX_PLAYERS]

    pipeline_log.log(f"[market_value] Looking up {len(names)} player(s): {names}")
    # Parallel per-player enrichment — I/O-bound, so wall time is the
    # slowest lookup instead of the sum.  One worker per player and a hard
    # per-player deadline (ORIKTA_MV_TIMEOUT sec, default 15): a slow or
    # hung lookup degrades to "value not found" instead of blocking the
    # report.  Cold lookups share one API pacer, so the deadline must
    # cover a few paced calls; warm (cached) lookups finish in ~1s.
    timeout_s = float(os.environ.get("ORIKTA_MV_TIMEOUT", "15"))
    # Not a `with` block: __exit__ joins workers, which would wait out any
    # hung lookup.  A timed-out worker keeps running in the background and
    # its late result is discarded; shutdown(wait=False) returns at once.
    ex = ThreadPoolExecutor(max_workers=len(names))
    fut_of = {n: ex.submit(_enrichment_for, n) for n in names}
    name_of = {fut: n for n, fut in fut_of.items()}
    done, pending = wait(fut_of.values(), timeout=timeout_s)
    ex.shutdown(wait=False, cancel_futures=True)
    for fut in pending:
        fut.cancel()
        pipeline_log.log(
            f"[market_value] Lookup timed out after {timeout_s:.0f}s: "
            f"{name_of[fut]}", level="warning")
    by_name: dict[str, tuple[str, dict | None]] = {}
    for fut in done:
        name = name_of[fut]
        try:
            by_name[name] = fut.result()
        except Exception as e:
            pipeline_log.log(
                f"[market_value] Lookup failed for {name}: {e}",
                level="warning")
            by_name[name] = (name.title(), None)
    for fut in pending:
        name = name_of[fut]
        by_name.setdefault(name, (name.title(), None))
    resolved = [by_name[n] for n in names]
    if not any(enr for _, enr in resolved):
        return _t(
            "❌ No market-value data found for: "
            f"**{', '.join(name for name, _ in resolved)}**.",
            "❌ Aucune donnée de valeur marchande pour : "
            f"**{', '.join(name for name, _ in resolved)}**.",
            language)

    # One row per player — the player's name is the citation anchor:
    # [[L. Lacroix]] renders "L. Lacroix — €800K", unambiguous per player.
    value_lbl = _t("Market value", "Valeur marchande", language)
    club_lbl = _t("Club", "Club", language)
    header = f"| {_t('Player', 'Joueur', language)} | {value_lbl} | {club_lbl} |"
    sep = "|---|---|---|"
    rows = []
    for name, enr in resolved:
        if enr:
            mv = enr["current"]
            rows.append(
                f"| **{name}** | {_fmt_eur(mv['value_eur'])} "
                f"(Transfermarkt, {mv['date_str']}) | {mv.get('club') or '—'} |")
        else:
            rows.append(f"| **{name}** | — | — |")
    table_md = "\n".join([header, sep] + rows)
    title = _t("### 💰 Market Values", "### 💰 Valeurs marchandes", language)

    # History chart: single-series for one player, multi-series beyond.
    chart_html = ""
    try:
        if len(resolved) == 1:
            fig = create_market_value_figure(
                (resolved[0][1] or {}).get("history") or [],
                resolved[0][0], language)
        else:
            fig = create_market_value_figure_multi(
                [(name, (enr or {}).get("history") or [])
                 for name, enr in resolved],
                language)
        if fig is not None:
            chart_html = (
                "<!--PLOTLY_START-->"
                f"{fig.to_html(full_html=False, include_plotlyjs=False)}"
                "<!--PLOTLY_END-->")
    except Exception as e:
        pipeline_log.log(f"[market_value] Chart unavailable: {e}",
                         level="warning")

    pipeline_log.log("[market_value] Data assembly complete (no tool narrative)",
                     level="success")
    return f"{title}\n\n{table_md}\n\n{chart_html}".strip() + "\n"
