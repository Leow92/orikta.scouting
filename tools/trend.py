# tools/trend.py
#
# Trend tool: multi-season stat evolution for a single player — answers
# "is X improving?".  Deterministic only (no LLM): per-90 values across
# seasons with first→last deltas, minutes progression, percentile drift
# vs the league pool, and a computed verdict.  The numbers speak.
#
# The orchestrator reaches this via the "trend" action; the player name
# is covered by the name-provenance guard like any other tool argument.

from __future__ import annotations

from utils.api_football import (
    search_player, get_player_by_id, get_player_seasons,
    get_league_players, best_stats_entry, pick_best_player, current_season,
)
from utils.percentile_engine import (
    build_scout_df, get_position_str, stats_entry_to_per90,
)
from tools.analyze import (
    TREND_CANDIDATES, _trend_threshold, _t, _player_card_html,
)
import utils.pipeline_log as pipeline_log

DEFAULT_SEASONS = 3          # window size: anchor season + previous ones
_POOL_MAX_PAGES = 50          # full pool for percentile drift (Pro plan)

# Metrics where a decrease is favorable (raw ↑ arrows would mislead)
_LOWER_IS_BETTER = frozenset({"Goals Conceded per 90"})


# ------------------------------------------------------------------ #
# Season record                                                        #
# ------------------------------------------------------------------ #
def _season_record(season: int, objs: list[dict]) -> dict | None:
    """Distill one season's player objects into a flat record, or None
    when the player logged no minutes that season."""
    if not objs:
        return None
    obj = objs[0]
    entry = best_stats_entry(obj)
    if not entry:
        return None
    metrics = stats_entry_to_per90(entry)
    metrics.pop("Minutes", None)
    if not metrics:
        return None
    games = entry.get("games") or {}
    return {
        "season": season,
        "metrics": metrics,
        "minutes": games.get("minutes") or 0,
        "appearances": games.get("appearences") or 0,
        "team": (entry.get("team") or {}).get("name", "—"),
        "league_id": (entry.get("league") or {}).get("id"),
        "league_name": (entry.get("league") or {}).get("name", "—"),
        "position": get_position_str(obj),
    }


def _fmt(col: str, v: float) -> str:
    return f"{v:.1f}" if "%" in col else f"{v:.2f}"


def _season_label(season: int) -> str:
    return f"{season}–{(season + 1) % 100:02d}"


def _delta_cell(col: str, d: float) -> str:
    """Delta with a raw-direction arrow; bold when the move is significant
    (beyond the metric's threshold, in either direction)."""
    t = _trend_threshold(col)
    good = -d if col in _LOWER_IS_BETTER else d
    arrow = "↑" if d > 0 else ("↓" if d < 0 else "≈")
    txt = f"{d:+.2f}".rstrip("0").rstrip(".") if "%" not in col else f"{d:+.1f}pp"
    cell = f"{arrow} {txt}"
    return f"**{cell}**" if abs(good) > t else cell


# ------------------------------------------------------------------ #
# Percentile drift (first vs last season, same league only)            #
# ------------------------------------------------------------------ #
def _percentile_drift_md(
    first: dict, last: dict, table_metrics: list[str], language: str,
) -> str:
    """Percentile of each headline metric in the first vs last season,
    against that season's league pool.  Cross-league moves make pool
    percentiles incomparable, so the section is skipped silently."""
    if not first["league_id"] or first["league_id"] != last["league_id"]:
        return ""
    pool_first = get_league_players(first["league_id"], first["season"],
                                    max_pages=_POOL_MAX_PAGES)
    pool_last = get_league_players(last["league_id"], last["season"],
                                   max_pages=_POOL_MAX_PAGES)
    if not pool_first or not pool_last:
        return ""

    # scout_df needs the full player objects — refetch the two endpoints
    objs_first = get_player_by_id(first.get("player_id"), first["season"])
    objs_last = get_player_by_id(last.get("player_id"), last["season"])
    if not objs_first or not objs_last:
        return ""
    df_first = build_scout_df(objs_first[0], pool_first,
                              position_filter=first["position"])
    df_last = build_scout_df(objs_last[0], pool_last,
                             position_filter=last["position"])

    rows = []
    for m in table_metrics:
        if m not in df_first.index or m not in df_last.index:
            continue
        p1 = df_first.loc[m, "Percentile"]
        p2 = df_last.loc[m, "Percentile"]
        try:
            p1, p2 = float(p1), float(p2)
        except (TypeError, ValueError):
            continue
        drift = p2 - p1
        arrow = "↑" if drift > 0 else ("↓" if drift < 0 else "≈")
        cell = f"{arrow} {drift:+.1f}"
        rows.append(f"| {m} | {p1:.1f} | {p2:.1f} | {cell} |")
    if not rows:
        return ""

    title = _t(
        f"### 🎯 Percentile Drift vs {first['league_name']} pool "
        f"({_season_label(first['season'])} → {_season_label(last['season'])})",
        f"### 🎯 Dérive de percentile vs pool {first['league_name']} "
        f"({_season_label(first['season'])} → {_season_label(last['season'])})",
        language,
    )
    header = (
        f"| {_t('Metric', 'Métrique', language)} | "
        f"{_season_label(first['season'])} | {_season_label(last['season'])} | "
        f"{_t('Drift', 'Dérive', language)} |\n|---|---:|---:|---:|"
    )
    return f"{title}\n\n{header}\n" + "\n".join(rows)


# ------------------------------------------------------------------ #
# Verdict                                                              #
# ------------------------------------------------------------------ #
def _verdict(
    records: list[dict], table_metrics: list[str], language: str,
) -> str:
    first, last = records[0], records[-1]
    favorable, unfavorable = [], []
    for col in table_metrics:
        v1 = first["metrics"].get(col)
        v2 = last["metrics"].get(col)
        if v1 is None or v2 is None:
            continue
        d = v2 - v1
        good = -d if col in _LOWER_IS_BETTER else d
        if good > _trend_threshold(col):
            favorable.append((col, d))
        elif good < -_trend_threshold(col):
            unfavorable.append((col, d))

    minutes_up = last["minutes"] > first["minutes"] * 1.1
    minutes_down = last["minutes"] < first["minutes"] * 0.9

    if len(favorable) - len(unfavorable) >= 2:
        head = _t("📈 **On the rise**", "📈 **En progression**", language)
    elif len(unfavorable) - len(favorable) >= 2:
        head = _t("📉 **Declining**", "📉 **En baisse**", language)
    else:
        head = _t("➡️ **Stable / mixed profile**", "➡️ **Profil stable / mitigé**", language)

    parts = [head]
    if favorable:
        col, d = max(favorable, key=lambda kv: abs(kv[1]))
        v1, v2 = first["metrics"][col], last["metrics"][col]
        parts.append(_t(
            f"{col} up ({_fmt(col, v1)} → {_fmt(col, v2)})",
            f"{col} en hausse ({_fmt(col, v1)} → {_fmt(col, v2)})",
            language,
        ))
    if unfavorable:
        col, d = max(unfavorable, key=lambda kv: abs(kv[1]))
        v1, v2 = first["metrics"][col], last["metrics"][col]
        parts.append(_t(
            f"watch {col} ({_fmt(col, v1)} → {_fmt(col, v2)})",
            f"attention à {col} ({_fmt(col, v1)} → {_fmt(col, v2)})",
            language,
        ))
    if minutes_up:
        parts.append(_t(
            f"minutes rising ({first['minutes']:,} → {last['minutes']:,})".replace(",", " "),
            f"temps de jeu en hausse ({first['minutes']:,} → {last['minutes']:,})".replace(",", " "),
            language,
        ))
    elif minutes_down:
        parts.append(_t(
            f"minutes falling ({first['minutes']:,} → {last['minutes']:,})".replace(",", " "),
            f"temps de jeu en baisse ({first['minutes']:,} → {last['minutes']:,})".replace(",", " "),
            language,
        ))
    detail = "; ".join(parts[1:])
    return f"{head} — {detail}" if detail else head


# ------------------------------------------------------------------ #
# Tool entry point (called by the orchestrator)                        #
# ------------------------------------------------------------------ #
def trend_players(
    players: list[str],
    language: str = "English",
    seasons_back: int = DEFAULT_SEASONS,
    include_percentiles: bool = True,
) -> str:
    """Trend tool: one player's stat evolution across seasons. Returns markdown."""
    if not isinstance(players, list) or len(players) != 1:
        return _t(
            "⚠️ The trend tool needs exactly one player.",
            "⚠️ L'outil tendance exige exactement un joueur.",
            language,
        )

    query_name = players[0]
    pipeline_log.log(f"[trend] Starting trend analysis for: {query_name}")

    # ---- 1. Resolve player (same protocol as analyze) ----
    season = current_season()
    results = search_player(query_name, season=season)
    if not results:
        results = search_player(query_name, season=season - 1)
        if results:
            season = season - 1
    if not results:
        pipeline_log.log(f"[trend] Player not found: {query_name}", level="error")
        return _t(
            f"❌ No player found for: **{query_name}**. Try a more complete name.",
            f"❌ Aucun joueur trouvé pour : **{query_name}**. Essayez un nom plus complet.",
            language,
        )
    player_obj = pick_best_player(results, query_name)
    if not player_obj:
        return _t(
            f"❌ Could not identify a best match for: **{query_name}**.",
            f"❌ Impossible d'identifier le meilleur correspondant pour : **{query_name}**.",
            language,
        )
    player_info = player_obj.get("player") or {}
    full_name = player_info.get("name") or query_name.title()
    player_id = player_info.get("id")
    pipeline_log.log(f"[trend] Matched → {full_name} (id={player_id})", level="success")

    # ---- 2. Fetch the seasons window (cached) ----
    seasons = list(range(season - max(2, seasons_back) + 1, season + 1))  # oldest → newest
    seasons_by_year = get_player_seasons(player_id, seasons) if player_id else {}
    records = []
    for s in seasons:                       # oldest → newest
        rec = _season_record(s, seasons_by_year.get(s) or [])
        if rec:
            rec["player_id"] = player_id
            records.append(rec)
    if len(records) < 2:
        pipeline_log.log(f"[trend] Only {len(records)} season(s) with data — cannot trend", level="warning")
        return _t(
            f"⚠️ Not enough season history for **{full_name}** to chart a trend "
            f"({len(records)} season with data).",
            f"⚠️ Pas assez d'historique pour **{full_name}** pour dégager une tendance "
            f"({len(records)} saison avec données).",
            language,
        )
    pipeline_log.log(f"[trend] Seasons with data: {[r['season'] for r in records]}", level="success")

    # ---- 3. Metric table (first → last delta) ----
    table_metrics = [
        m for m in TREND_CANDIDATES
        if sum(1 for r in records if r["metrics"].get(m) is not None) >= 2
        # all-zero metrics (GK stats for an outfielder, etc.) carry no trend
        and any((r["metrics"].get(m) or 0) != 0 for r in records)
    ]
    header = "| " + _t("Metric", "Métrique", language) + " | " + \
        " | ".join(_season_label(r["season"]) for r in records) + " | " + \
        _t("Δ first→last", "Δ début→fin", language) + " |"
    sep = "|---|" + "---:|" * (len(records) + 1)
    lines = [header, sep]
    for m in table_metrics:
        cells = []
        present = [r for r in records if r["metrics"].get(m) is not None]
        for r in records:
            v = r["metrics"].get(m)
            cells.append(_fmt(m, v) if v is not None else "—")
        d = present[-1]["metrics"][m] - present[0]["metrics"][m]
        lines.append(f"| {m} | " + " | ".join(cells) + f" | {_delta_cell(m, d)} |")

    # ---- 4. Minutes progression ----
    minutes_cells = [f"{r['minutes']:,}".replace(",", " ") for r in records]
    minutes_line = (
        f"| {_t('Minutes played', 'Minutes jouées', language)} | "
        + " | ".join(minutes_cells)
        + f" | {records[-1]['minutes'] - records[0]['minutes']:+,} |".replace(",", " ")
    )
    lines.append(minutes_line)

    title = _t(
        f"### 📈 Trend — {full_name} "
        f"({_season_label(records[0]['season'])} → {_season_label(records[-1]['season'])})",
        f"### 📈 Tendance — {full_name} "
        f"({_season_label(records[0]['season'])} → {_season_label(records[-1]['season'])})",
        language,
    )
    clubs = " → ".join(dict.fromkeys(r["team"] for r in records))
    subtitle = _t(f"_{clubs} — {records[0]['league_name']}_",
                  f"_{clubs} — {records[0]['league_name']}_", language)

    photo_html = ""
    if player_info.get("photo"):
        photo_html = f'<div style="margin:12px 0 20px;">{_player_card_html(player_info["photo"], full_name)}</div>'

    # ---- 5. Percentile drift (optional, same league only) ----
    drift_md = ""
    if include_percentiles:
        try:
            drift_md = _percentile_drift_md(records[0], records[-1],
                                            table_metrics, language)
        except Exception as e:
            pipeline_log.log(f"[trend] Percentile drift skipped: {e}", level="warning")

    # ---- 6. Verdict ----
    verdict_md = _verdict(records, table_metrics, language)

    sections = [photo_html, title, "", subtitle, "", "\n".join(lines), ""]
    if drift_md:
        sections += [drift_md, ""]
    sections += [verdict_md]
    pipeline_log.log(f"[trend] Trend report built for {full_name}", level="success")
    return "\n".join(sections).strip()
