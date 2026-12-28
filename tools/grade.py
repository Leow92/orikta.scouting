# tools/grade.py
#
# Standalone deterministic grade tool: /100 grade for ONE named player with
# a per-position breakdown, and an optional role override ("how would X
# grade as a DM?").  No LLM narrative, no charts — the fast path for
# grade-intent queries that would otherwise pay for a full analyze report.

from __future__ import annotations

from utils.api_football import (
    search_player, get_player_by_id, get_league_players,
    best_stats_entry, pick_best_player, current_season,
)
from utils.percentile_engine import (
    build_scout_df, get_position_str, POSITION_MAP,
)
from tools.grading import (
    compute_grade_for_positions,
    normalize_positions_from_profile, label_from_pair,
    percentile_to_letter, percentile_to_tier,
    _normalize_role, _get_league_tier,
)
from utils.lang import _is_fr
import utils.pipeline_log as pipeline_log


def _t(en: str, fr: str, language: str) -> str:
    return fr if _is_fr(language) else en


def _candidate_positions(position_str: str) -> list[tuple[str, str | None]]:
    """Positions to grade by default: the detected position plus the
    adjacent roles analyze also considers (so the numbers shown here match
    the full analyze report).  Goalkeepers stay goalkeepers."""
    base = POSITION_MAP.get(position_str, "mf")
    if base == "gk":
        return [("gk", None)]

    candidates = normalize_positions_from_profile(position_str) or [(base, None)]
    # Same adjacent-role additions as analyze: midfielders are often
    # wingers/AMs, forwards sometimes grade higher as AMs.
    if base == "mf":
        for fw_sub in ("st", "w"):
            if ("fw", fw_sub) not in candidates:
                candidates.append(("fw", fw_sub))
    if base == "fw":
        if ("mf", "am") not in candidates:
            candidates.append(("mf", "am"))

    seen: set = set()
    return [p for p in candidates if p not in seen and not seen.add(p)]


def _role_key(base: str, sub: str | None) -> str:
    return f"{base}:{sub}" if sub else base


def _drivers_md(bd, n: int = 2) -> str:
    top = sorted(bd.matched, key=lambda x: x[2], reverse=True)[:n]
    if not top:
        return "—"
    return ", ".join(f"{m} (w={w:.2f})" for m, w, _ in top)


def grade_players(
    players: list[str],
    language: str = "English",
    role: str | None = None,
) -> str:
    """Deterministic /100 grade for one named player.

    Args:
        players: single-element list with the player name.
        language: "English" | "Français".
        role: optional position override ("defensive midfielder", "center
            back", "striker"...) — grades the player at that position
            instead of / in addition to his natural one.
    Returns a markdown string.
    """
    try:
        if not isinstance(players, list) or len(players) != 1 or not players[0]:
            return _t(
                "⚠️ Please provide exactly one player to grade.",
                "⚠️ Veuillez fournir exactement un joueur à noter.",
                language,
            )
        query_name = players[0]
        pipeline_log.log(f"[grade] Starting grade for: {query_name}")
        season = current_season()

        # ---- 1. Search player (same retry pattern as analyze) ----
        results = search_player(query_name, season=season)
        if not results:
            pipeline_log.log(f"[grade] No results in season {season}, retrying {season - 1}…", level="warning")
            results = search_player(query_name, season=season - 1)
            if results:
                season = season - 1
        if not results:
            pipeline_log.log(f"[grade] Player not found: {query_name}", level="error")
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
        pipeline_log.log(f"[grade] Matched → {full_name} (id={player_id})", level="success")

        # Full player object: statistics for all competitions
        if player_id:
            full_objs = get_player_by_id(player_id, season)
            if full_objs:
                player_obj = full_objs[0]

        entry = best_stats_entry(player_obj)
        if not entry:
            return _t(
                f"❌ No statistics available for **{full_name}** in season {season}.",
                f"❌ Aucune statistique disponible pour **{full_name}** en saison {season}.",
                language,
            )

        league_id   = (entry.get("league") or {}).get("id")
        league_name = (entry.get("league") or {}).get("name", "Unknown League")
        position_str = get_position_str(player_obj)
        games        = entry.get("games") or {}
        player_minutes = games.get("minutes") or 0
        player_age     = None
        try:
            if player_info.get("age"):
                player_age = int(player_info.get("age"))
        except (TypeError, ValueError):
            pass

        # ---- 2. Resolve role override (before any pool work) ----
        override: tuple[str, str | None] | None = None
        if role and str(role).strip():
            base, sub = _normalize_role(str(role))
            raw = str(role).strip().lower()
            # _normalize_role silently defaults to ("mf", None) — for an
            # explicit override that would be a lie, so reject it.
            if (base, sub) == ("mf", None) and raw not in ("mf", "midfielder", "m", "milieu"):
                return _t(
                    f"⚠️ Unknown position: **{role}**. Try: center back, fullback, "
                    f"defensive midfielder, central midfielder, attacking midfielder, "
                    f"striker, winger, goalkeeper.",
                    f"⚠️ Poste inconnu : **{role}**. Essayez : défenseur central, latéral, "
                    f"milieu défensif, milieu central, milieu offensif, attaquant, ailier, gardien.",
                    language,
                )
            detected_base = POSITION_MAP.get(position_str, "mf")
            if (base == "gk") != (detected_base == "gk"):
                return _t(
                    f"⚠️ **{full_name}** is a {position_str.lower()} — grading him as a "
                    f"{str(role).strip().lower()} would be statistically meaningless.",
                    f"⚠️ **{full_name}** est {position_str.lower()} — le noter comme "
                    f"{str(role).strip().lower()} serait statistiquement sans signification.",
                    language,
                )
            override = (base, sub)
            pipeline_log.log(f"[grade] Role override → {_role_key(*override)}")

        # ---- 3. Fetch league pool for percentiles ----
        pool: list[dict] = []
        if league_id:
            pipeline_log.log(f"[grade] Fetching league pool: {league_name} (id={league_id})…")
            pool = get_league_players(league_id, season, max_pages=5)
        if not pool:
            # Without a pool every percentile falls back to 50 — the grade
            # would look like a real number while being pure noise.
            pipeline_log.log("[grade] No pool data — grade unavailable", level="warning")
            return _t(
                f"⚠️ No league pool data for {league_name} season {season} — "
                f"cannot compute a reliable grade for **{full_name}**.",
                f"⚠️ Aucune donnée de pool pour {league_name} saison {season} — "
                f"impossible de calculer une note fiable pour **{full_name}**.",
                language,
            )
        pipeline_log.log(f"[grade] Pool fetched: {len(pool)} players", level="success")

        scout_df = build_scout_df(player_obj, pool, position_filter=position_str)

        # ---- 4. Grade ----
        if override:
            # Override is the headline; the natural position is graded
            # alongside so the fit comparison is visible.
            detected = normalize_positions_from_profile(position_str) or [
                (POSITION_MAP.get(position_str, "mf"), None)
            ]
            positions = [override] + [p for p in detected if p != override]
        else:
            positions = _candidate_positions(position_str)
        per_pos = compute_grade_for_positions(
            scout_df, positions,
            minutes=player_minutes, league=league_name, age=player_age,
        )
        # Headline = the override when given, else the detected position
        headline_key = _role_key(*override) if override else _role_key(
            *normalize_positions_from_profile(position_str)[0]
        )
        headline_bd = per_pos.get(headline_key) or next(iter(per_pos.values()))
        # Keep the headline first, best score next
        ordered = dict(sorted(
            per_pos.items(), key=lambda kv: kv[0] != headline_key,
        ))
        pipeline_log.log(
            f"[grade] {full_name} → {headline_bd.final_score:.1f}/100 as {headline_key}",
            level="success",
        )

        # ---- 5. Markdown ----
        role_label = label_from_pair(*(
            headline_key.split(":") if ":" in headline_key else (headline_key, None)
        ))
        title = _t(
            f"### 🧮 Grade — {full_name} · {role_label}",
            f"### 🧮 Note — {full_name} · {role_label}",
            language,
        )
        letter = percentile_to_letter(headline_bd.final_score)
        tier = percentile_to_tier(headline_bd.final_score)
        headline_md = f"**{headline_bd.final_score:.1f}/100 [{letter}]** — {tier}"

        ctx_parts = []
        if player_minutes:
            ctx_parts.append(f"{player_minutes} mins")
        if league_name:
            ctx_parts.append(f"{league_name} ({_get_league_tier(league_name):.0%})")
        if player_age:
            ctx_parts.append(f"age {player_age}")
        ctx_parts.append(f"confidence {headline_bd.confidence:.0%}")
        ctx_md = " · ".join(ctx_parts)

        pos_hdr  = _t("Position", "Poste", language)
        score_hdr = _t("Score/100", "Note/100", language)
        drivers_hdr = _t("Top drivers", "Principaux moteurs", language)
        rows = [f"| {pos_hdr} | {score_hdr} | {drivers_hdr} |", "|---|---:|---|"]
        for role_key, bd in ordered.items():
            base, sub = role_key.split(":") if ":" in role_key else (role_key, None)
            pretty = label_from_pair(base, sub)
            score_cell = f"**{bd.final_score:.1f}**" if role_key == headline_key else f"{bd.final_score:.1f}"
            rows.append(f"| {pretty} | {score_cell} | {_drivers_md(bd)} |")
        table_md = "\n".join(rows)

        notes = []
        if headline_bd.missing:
            miss_lbl = _t("Metrics absent from the report", "Métriques absentes du rapport", language)
            notes.append(f"{miss_lbl}: {', '.join(headline_bd.missing[:3])}.")
        notes.append(_t(
            "Grade = role-weighted percentile average; negative metrics inverted; "
            "league-tier adjusted. Confidence reflects sample size and does not "
            "reduce the score.",
            "Note = moyenne pondérée de percentiles par poste ; métriques négatives "
            "inversées ; ajustée du niveau du championnat. La confiance reflète la "
            "taille de l'échantillon et ne réduit pas la note.",
            language,
        ))
        notes_md = "\n\n".join(f"_{n}_" for n in notes)

        return (
            f"{title}\n\n"
            f"{headline_md}\n\n"
            f"_{ctx_md}_\n\n"
            f"{table_md}\n\n"
            f"{notes_md}"
        )

    except Exception as e:
        pipeline_log.log(f"[grade] Unhandled error: {e}", level="error")
        return _t(
            f"⚠️ Grade failed: {e}",
            f"⚠️ Échec du calcul de la note : {e}",
            language,
        )
