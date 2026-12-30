# tools/compare.py

from __future__ import annotations
from typing import Tuple, List, Dict, Optional
import pandas as pd
import numpy as np

from utils.api_football import (
    search_player, get_player_by_id, get_league_pool,
    best_stats_entry, pick_best_player, current_season,
)
from utils.percentile_engine import (
    build_scout_df, build_profile, get_position_str, build_season_comparison,
)
from tools.analyze import (
    build_trend_block_for_llm, _t, _nodata, _to_numeric_safely, _player_card_html,
    _merge_profile_items,
)
from tools.grading import (
    compute_grade, label_from_pair,
    DEFAULT_WEIGHTS, SUBROLE_WEIGHTS, SUBROLE_BLEND,
    NEGATIVE_KEYS, ALIASES,
    PLAY_STYLE_PRESETS, PLAY_STYLE_PRETTY,
)
from tools.similar import _profile_sim

from utils.lang import _is_fr
from utils.transfermarkt import market_value_enrichment, _fmt_eur, search_name
import utils.pipeline_log as pipeline_log

from ui.graph import create_spider_graph_duo, create_market_value_figure_duo



# -----------------------------
# Deterministic helpers
# -----------------------------
SEPARATOR = "\n\n---\n\n"

def _invert_if_negative(metric: str, pct: float) -> float:
    for neg in NEGATIVE_KEYS:
        if neg.lower() in metric.lower():
            return 100.0 - pct
    return pct

def _blend_role_weights(base_w: Dict[str, float], sub_w: Optional[Dict[str, float]]) -> Dict[str, float]:
    if not sub_w:
        total = sum(base_w.values()) or 1.0
        return {k: v / total for k, v in base_w.items()}
    out: Dict[str, float] = {}
    for k in set(base_w) | set(sub_w):
        out[k] = base_w.get(k, 0.0) * (1 - SUBROLE_BLEND) + sub_w.get(k, 0.0) * SUBROLE_BLEND
    tot = sum(out.values()) or 1.0
    return {k: v / tot for k, v in out.items()}

def _normalize_weight_keys(W: Dict[str, float]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in (W or {}).items():
        if isinstance(v, (int, float)):
            out[str(k).lower()] = float(v)
    return out

def _resolve_style_preset(style_key: Optional[str], base: Optional[str], sub: Optional[str]) -> Dict[str, float]:
    P = PLAY_STYLE_PRESETS.get(style_key, {}) if style_key else {}
    flat: Dict[str, float] = {}
    if not isinstance(P, dict):
        return flat
    for k, v in P.items():
        if isinstance(v, (int, float)):
            flat[str(k).lower()] = flat.get(str(k).lower(), 0.0) + float(v)
    for scope in (f"{base}", f"{base}:{sub}" if sub else None):
        if scope and scope in P and isinstance(P[scope], dict):
            for k, v in P[scope].items():
                if isinstance(v, (int, float)):
                    flat[str(k).lower()] = flat.get(str(k).lower(), 0.0) + float(v)
    return flat

def _style_reweight(
    W_role: Dict[str, float],
    style_key: Optional[str],
    style_influence: float,
    base: Optional[str] = None,
    sub: Optional[str] = None,
) -> Dict[str, float]:
    Wb = _normalize_weight_keys(W_role)
    if not style_key:
        return Wb
    delta = _resolve_style_preset(style_key, base, sub)
    delta = _normalize_weight_keys(delta)
    keys = set(Wb) | set(delta)
    out = {k: max(0.0, Wb.get(k, 0.0) + style_influence * delta.get(k, 0.0)) for k in keys}
    tot = sum(out.values()) or 1.0
    return {k: v / tot for k, v in out.items()}

def _align_metrics(dfA: pd.DataFrame, dfB: pd.DataFrame) -> Tuple[pd.Series, pd.Series, List[str]]:
    sA = pd.to_numeric(dfA["Percentile"], errors="coerce")
    sB = pd.to_numeric(dfB["Percentile"], errors="coerce")
    sA.index = dfA.index.astype(str)
    sB.index = dfB.index.astype(str)
    sA = sA.groupby(level=0).mean()
    sB = sB.groupby(level=0).mean()

    def _map_aliases(idx: List[str]) -> Dict[str, str]:
        present = {name.lower(): name for name in idx}
        out: Dict[str, str] = {}
        for canonical, aliases in ALIASES.items():
            cl = canonical.lower()
            if cl in present:
                out[cl] = present[cl]
                continue
            for al in aliases:
                al_l = al.lower()
                if al_l in present:
                    out[cl] = present[al_l]
                    break
        for name in idx:
            out.setdefault(name.lower(), present[name.lower()])
        return out

    mapA = _map_aliases(sA.index.tolist())
    mapB = _map_aliases(sB.index.tolist())
    common = sorted(set(mapA.keys()) & set(mapB.keys()))
    if not common:
        return pd.Series(dtype=float), pd.Series(dtype=float), []

    A_vals, B_vals = {}, {}
    for k in common:
        vA = sA.get(mapA[k], np.nan)
        vB = sB.get(mapB[k], np.nan)
        if isinstance(vA, pd.Series):
            vA = float(np.nanmean(vA.values))
        if isinstance(vB, pd.Series):
            vB = float(np.nanmean(vB.values))
        A_vals[k] = float(vA) if pd.notna(vA) else np.nan
        B_vals[k] = float(vB) if pd.notna(vB) else np.nan

    A = pd.Series(A_vals, name="A", dtype=float).dropna()
    B = pd.Series(B_vals, name="B", dtype=float).dropna()
    common_idx = sorted(set(A.index) & set(B.index))
    return A.reindex(common_idx), B.reindex(common_idx), common_idx

def _head_to_head_score(A: pd.Series, B: pd.Series, W: Dict[str, float]) -> Tuple[float, float, pd.DataFrame]:
    rows = []
    for canon in A.index:
        w = float(W.get(canon, 0.0))
        a_raw = A.loc[canon]
        b_raw = B.loc[canon]
        if isinstance(a_raw, pd.Series):
            a_raw = float(np.nanmean(a_raw.values))
        if isinstance(b_raw, pd.Series):
            b_raw = float(np.nanmean(b_raw.values))
        a = _invert_if_negative(canon, float(a_raw))
        b = _invert_if_negative(canon, float(b_raw))
        rows.append((canon, w, a, b, w * a, w * b, a - b))
    det = pd.DataFrame(rows, columns=["Metric", "w", "A_pct", "B_pct", "A_contrib", "B_contrib", "Δp"])
    wsum = det["w"].sum() or 1.0
    scoreA = det["A_contrib"].sum() / wsum
    scoreB = det["B_contrib"].sum() / wsum
    return float(scoreA), float(scoreB), det.sort_values("w", ascending=False)



def _market_value_data(p: dict, language: str) -> dict | None:
    """Transfermarkt enrichment for one player: {"item": table row,
    "history": value series} — None (fail-soft) when unavailable."""
    try:
        enr = market_value_enrichment(p.get("player_id"),
                                      p.get("search_name") or p["full_name"])
        if enr:
            mv = enr["current"]
            return {
                "item": {
                    "label": _t("Market value", "Valeur marchande", language),
                    "value": f"{_fmt_eur(mv['value_eur'])} "
                             f"(Transfermarkt, {mv['date_str']})",
                },
                "history": enr["history"],
            }
    except Exception as e:
        pipeline_log.log(f"[compare] Market value unavailable: {e}",
                         level="warning")
    return None


def _comparison_profile_md(
    name_a: str, profile_a: dict,
    name_b: str, profile_b: dict,
    language: str,
    extra_a: list[dict] | None = None,
    extra_b: list[dict] | None = None,
) -> str:
    title = _t("### 👤 Players at a Glance", "### 👤 Présentation des joueurs", language)
    items_a = _merge_profile_items(profile_a) + (extra_a or [])
    items_b = _merge_profile_items(profile_b) + (extra_b or [])

    dict_a = {it["label"].lower(): it["value"] for it in items_a}
    dict_b = {it["label"].lower(): it["value"] for it in items_b}

    # Union of all labels, A-order first then B-only additions
    seen: dict[str, str] = {}
    for it in items_a:
        seen.setdefault(it["label"].lower(), it["label"])
    for it in items_b:
        seen.setdefault(it["label"].lower(), it["label"])

    header = f"| Field | {name_a} | {name_b} |"
    sep = "|---|---|---|"
    rows = []
    for label_lower, label_display in seen.items():
        val_a = dict_a.get(label_lower, "—")
        val_b = dict_b.get(label_lower, "—")
        if val_a != "—" or val_b != "—":
            rows.append(f"| **{label_display}** | {val_a} | {val_b} |")

    if not rows:
        return f"{title}\n\n**{name_a}** vs **{name_b}**\n"
    return f"{title}\n\n" + "\n".join([header, sep] + rows)


# -----------------------------
# Fetch & normalise one player
# -----------------------------
def _fetch_player(name: str, language: str = "English") -> dict:
    """
    Returns dict with:
      full_name, profile, scout_df (Metric/Per90/Percentile),
      current_metrics, prev_metrics, trend_block_md, position_str, photo_url
    """
    season = current_season()

    pipeline_log.log(f"[compare] Searching API-football for '{name}' (season {season})…")
    results = search_player(name, season=season)
    if not results:
        pipeline_log.log(f"[compare] No results in season {season}, retrying season {season - 1}…", level="warning")
        results = search_player(name, season=season - 1)
        if results:
            season = season - 1
    if not results:
        pipeline_log.log(f"[compare] Player not found: {name}", level="error")
        raise RuntimeError(f"No player found for: {name}")

    player_obj = pick_best_player(results, name)
    if not player_obj:
        pipeline_log.log(f"[compare] Could not pick best match for: {name}", level="error")
        raise RuntimeError(f"Could not identify best match for: {name}")

    player_info  = player_obj.get("player") or {}
    full_name    = player_info.get("name") or name.title()
    player_id    = player_info.get("id")
    photo_url    = player_info.get("photo") or ""
    position_str = get_position_str(player_obj)
    pipeline_log.log(f"[compare] Matched → {full_name} (id={player_id})", level="success")

    entry = best_stats_entry(player_obj)
    if not entry:
        pipeline_log.log(f"[compare] No stats entry for {full_name} season {season}", level="error")
        raise RuntimeError(f"No statistics for {full_name} in season {season}.")

    league_id   = (entry.get("league") or {}).get("id")
    league_name = (entry.get("league") or {}).get("name", "Unknown")
    pool: list[dict] = []
    if league_id:
        pipeline_log.log(f"[compare] Fetching league pool: {league_name} (id={league_id}), season {season}…")
        pool = get_league_pool(league_id, season)
        if pool:
            pipeline_log.log(f"[compare] Pool fetched: {len(pool)} players in {league_name}", level="success")
        else:
            pipeline_log.log(f"[compare] No pool data for {league_name} — percentiles unavailable", level="warning")

    minutes    = int((entry.get("games") or {}).get("minutes") or 0)
    age        = player_info.get("age")

    scout_df = build_scout_df(player_obj, pool, position_filter=position_str)
    pipeline_log.log(f"[compare] Scout DataFrame for {full_name}: {len(scout_df)} metrics")
    profile  = build_profile(player_obj)

    # Per-90 dicts for trend analysis
    prev_objs = get_player_by_id(player_id, season - 1) if player_id else []
    prev_obj  = prev_objs[0] if prev_objs else None
    current_metrics, prev_metrics = build_season_comparison(player_obj, prev_obj)

    trend_block_md, _ = build_trend_block_for_llm(current_metrics, prev_metrics, language)

    return {
        "full_name":       full_name,
        "player_id":       player_id,
        "profile":         profile,
        "scout_df":        scout_df,
        "current_metrics": current_metrics,
        "prev_metrics":    prev_metrics,
        "trend_block_md":  trend_block_md,
        "position_str":    position_str,
        "photo_url":       photo_url,
        "minutes":         minutes,
        "age":             age,
        "league_name":     league_name,
        "team_name":       (entry.get("team") or {}).get("name", "—"),
        "season":          season,
    }



def _photos_header_html(url_a: str, name_a: str, url_b: str, name_b: str) -> str:
    return (
        '<div style="display:flex;gap:32px;align-items:flex-start;margin:12px 0 20px;">'
        + _player_card_html(url_a, name_a, "#4CAF50")
        + '<div style="font-size:2em;padding-top:28px;">⚡</div>'
        + _player_card_html(url_b, name_b, "#2196F3")
        + "</div>"
    )

# -----------------------------
# Public API
# -----------------------------
def compare_players(
    players: list[str],
    language: str = "English",
    target_role: str | None = None,
    styles: list[str] | None = None,
    style_influence: float = 0,
    user_query: str = "",
) -> str:
    """
    Head-to-head report between two players (API-football edition).
    Returns markdown string; never raises (returns error text on failure).
    """
    try:
        assert isinstance(players, list) and len(players) == 2
        A_raw, B_raw = players[0], players[1]

        A = _fetch_player(A_raw, language=language)
        B = _fetch_player(B_raw, language=language)

        A_name, B_name = A["full_name"], B["full_name"]
        scoutA, scoutB = A["scout_df"], B["scout_df"]
        photos_html = _photos_header_html(
            A.get("photo_url", ""), A_name,
            B.get("photo_url", ""), B_name,
        )
        mv_a = _market_value_data(A, language)
        mv_b = _market_value_data(B, language)
        extra_a = [mv_a["item"]] if mv_a else []
        extra_b = [mv_b["item"]] if mv_b else []
        comparison_profile_md = _comparison_profile_md(
            A_name, A["profile"],
            B_name, B["profile"],
            language, extra_a=extra_a, extra_b=extra_b,
        )
        # Market-value trajectories (fail-soft: chart omitted when either
        # side has no plottable history)
        value_duo_html = ""
        try:
            mv_duo_fig = create_market_value_figure_duo(
                (mv_a or {}).get("history") or [],
                (mv_b or {}).get("history") or [],
                A_name, B_name, language,
            )
            if mv_duo_fig is not None:
                value_duo_html = (
                    "<!--PLOTLY_START-->"
                    f"{mv_duo_fig.to_html(full_html=False, include_plotlyjs=False)}"
                    "<!--PLOTLY_END-->")
        except Exception as e:
            pipeline_log.log(f"[compare] Value chart unavailable: {e}",
                             level="warning")
        pipeline_log.log(f"[compare] Both players fetched: {A_name} vs {B_name}", level="success")

        # Align percentile series
        pipeline_log.log("[compare] Aligning common metrics…")
        A_p, B_p, common_idx = _align_metrics(scoutA, scoutB)
        if len(common_idx) == 0:
            pipeline_log.log("[compare] No common metrics found — cannot compare", level="error")
            return _t("⚠️ No common metrics to compare.", "⚠️ Aucune métrique commune à comparer.", language)
        pipeline_log.log(f"[compare] Aligned {len(common_idx)} common metrics", level="success")

        # Determine target role (infer from A if not provided)
        if not target_role:
            bdA = compute_grade(scoutA, role_hint=A.get("position_str"),
                                minutes=A.get("minutes", 0), league=A.get("league_name", ""),
                                age=A.get("age"))
            target_role = bdA.role
        base = target_role.split(":")[0]
        sub  = target_role.split(":")[1] if ":" in target_role else None
        role_label = label_from_pair(base, sub)
        pipeline_log.log(f"[compare] Target role: {role_label} ({target_role})")

        # Grade both players at the target role
        pipeline_log.log(f"[compare] Computing grades for both players at role {target_role}…")
        grade_A = compute_grade(scoutA, role_hint=target_role,
                                minutes=A.get("minutes", 0), league=A.get("league_name", ""),
                                age=A.get("age"))
        grade_B = compute_grade(scoutB, role_hint=target_role,
                                minutes=B.get("minutes", 0), league=B.get("league_name", ""),
                                age=B.get("age"))
        pipeline_log.log(
            f"[compare] Grades — {A_name}: {grade_A.final_score:.1f}/100 | {B_name}: {grade_B.final_score:.1f}/100",
            level="success",
        )

        # Duo spider chart
        pipeline_log.log("[compare] Generating duo spider chart…")
        spider_duo_fig = create_spider_graph_duo(
            playerA_data=scoutA,
            playerB_data=scoutB,
            playerA_name=A_name,
            playerB_name=B_name,
            role_hint=target_role,
            language=language,
            threshold=75.0,
            show_threshold=True,
        )
        duo_plot_html = (
            f"<!--PLOTLY_START-->"
            f"{spider_duo_fig.to_html(full_html=False, include_plotlyjs=False)}"
            f"<!--PLOTLY_END-->"
        )
        pipeline_log.log("[compare] Duo spider chart generated", level="success")

        # Build role weights
        base_w = DEFAULT_WEIGHTS.get(base, DEFAULT_WEIGHTS["mf"])
        sub_w  = SUBROLE_WEIGHTS.get(sub) if sub else None
        W_role = _blend_role_weights(base_w, sub_w)
        W_role = _normalize_weight_keys(W_role)

        # Style head-to-head rows
        styles = styles or list(PLAY_STYLE_PRESETS.keys())
        style_rows: List[str] = []
        best_style_label = "—"
        best_abs_margin  = -1.0

        for s in styles:
            W = _style_reweight(W_role, s, style_influence, base=base, sub=sub)
            scoreA, scoreB, _ = _head_to_head_score(A_p, B_p, W)
            edge = scoreA - scoreB
            s_label = PLAY_STYLE_PRETTY.get(s, s)
            winner  = A_name if edge >= 0 else B_name
            style_rows.append(f"| {s_label} | {scoreA:.1f} | {scoreB:.1f} | **{winner}** |")
            if abs(edge) > best_abs_margin:
                best_abs_margin  = abs(edge)
                best_style_label = s_label

        # Per-metric winner table
        W_default = _style_reweight(W_role, None, 0.0)
        EPS = 0.5
        details = []
        for m in common_idx:
            w     = float(W_default.get(m, 0.0))
            if w <= 0:
                continue  # null weight for this role — not a role-critical diff
            a_raw = float(A_p[m]); b_raw = float(B_p[m])
            a = _invert_if_negative(m, a_raw)
            b = _invert_if_negative(m, b_raw)
            dp     = a - b
            impact = abs(w * dp)
            winner = (
                A_name if dp > EPS else
                (B_name if dp < -EPS else _t("Tie", "Égalité", language))
            )
            details.append((m, w, a_raw, b_raw, winner, impact))

        det_df = pd.DataFrame(
            details, columns=["Metric", "w", "A_pct", "B_pct", "Winner", "impact"]
        ).sort_values(["w", "impact"], ascending=[False, False])

        winners_rows = [
            f"| Metric | w | {A_name} (p) | {B_name} (p) | {_t('Winner', 'Vainqueur', language)} |",
            "|---|---:|---:|---:|---|",
        ]
        for _, r in det_df.head(12).iterrows():
            a_str = f"{r['A_pct']:.0f}"
            b_str = f"{r['B_pct']:.0f}"
            if r["Winner"] == A_name:
                a_str = f"**{a_str}**"
            elif r["Winner"] == B_name:
                b_str = f"**{b_str}**"
            winners_rows.append(
                f"| {r['Metric']} | {r['w']:.2f} | {a_str} | {b_str} | {r['Winner']} |"
            )
        aligned_diff_md = "\n".join(winners_rows)

        # Percentiles tables for LLM
        scout_pct_A = pd.DataFrame({"Percentile": A_p}).to_markdown(tablefmt="pipe", index=True)
        scout_pct_B = pd.DataFrame({"Percentile": B_p}).to_markdown(tablefmt="pipe", index=True)

        """ # Style table
        style_header      = f"| {_t('Style','Style',language)} | {A_name} (p/100) | {B_name} (p/100) | {_t('Winner','Vainqueur',language)} |"
        style_section_title = _t("#### Style head-to-head (summary)", "#### Duel de styles (résumé)", language)
        style_sep         = "|---|---:|---:|---|"
        style_rows_md     = "\n".join([style_header, style_sep] + style_rows) """

        # Profile similarity — same shape+level blend as the similar tool
        # (cosine on positive percentile vectors inflates ~everything to 95+)
        similarity = _profile_sim(A_p, B_p)

        # Deterministic header
        title      = f"### 🆚 Head-to-Head — {A_name} vs {B_name}"
        role_line  = _t("**Target role**", "**Poste cible**", language) + f": **{role_label}**"
        style_line = _t("**Best style context**", "**Meilleur style**", language) + f": **{best_style_label}**"
        sim_line   = _t("**Profile similarity**", "**Similarité de profil**", language) + f": {similarity:.1f}/100"

        # Grade comparison block
        grade_title = _t(
            f"### 🏅 Role Grade — {role_label} /100",
            f"### 🏅 Note de poste — {role_label} /100",
            language,
        )
        grade_winner = (
            A_name if grade_A.final_score > grade_B.final_score
            else (B_name if grade_B.final_score > grade_A.final_score
                  else _t("Tie", "Égalité", language))
        )
        score_A_str = f"**{grade_A.final_score:.1f}**" if grade_A.final_score >= grade_B.final_score else f"{grade_A.final_score:.1f}"
        score_B_str = f"**{grade_B.final_score:.1f}**" if grade_B.final_score >= grade_A.final_score else f"{grade_B.final_score:.1f}"
        grade_md = (
            f"{grade_title}\n\n"
            f"| | {A_name} | {B_name} |\n"
            f"|---|---:|---:|\n"
            f"| {_t('Score /100', 'Score /100', language)} | {score_A_str} | {score_B_str} |\n"
            f"| {_t('Edge', 'Avantage', language)} | | **{grade_winner}** |\n"
        )
        # Coverage note: a grade computed from fewer weighted metrics is
        # less reliable — say so instead of silently renormalizing.
        _cov = []
        for _nm, _bd in ((A_name, grade_A), (B_name, grade_B)):
            _tot = len(_bd.matched) + len(_bd.missing)
            if _bd.missing and _tot:
                _cov.append(
                    f"{_nm}: {len(_bd.matched)}/{_tot} "
                    f"({', '.join(_bd.missing[:3])})"
                )
        if _cov:
            cov_lbl = _t("Weighted metrics missing", "Métriques pondérées absentes", language)
            grade_md += f"\n_{cov_lbl} — {' · '.join(_cov)}_\n"

        header_md = f"""
{title}
{SEPARATOR}
{photos_html}
"""

        data_md = f"""
{comparison_profile_md}
{SEPARATOR}
{grade_md}
{SEPARATOR}
{role_line}
{style_line}
{sim_line}

{value_duo_html}
{duo_plot_html}

#### {_t('Key role-critical differences (top 12 by role weight × gap)', 'Différences clés (top 12 par poids × écart)', language)}
{aligned_diff_md}
"""

        pipeline_log.log(f"[compare] Style head-to-head computed ({len(styles)} styles), best: {best_style_label}", level="success")

        # Data-only output — the answer layer (router terminal) is the
        # single writer; tools never call the LLM themselves.
        pipeline_log.log("[compare] Data assembly complete (no tool narrative)", level="success")
        return header_md + SEPARATOR + data_md

    except Exception as e:
        pipeline_log.log(f"[compare] Unhandled error: {e}", level="error")
        return f"⚠️ Compare failed: {e}"
