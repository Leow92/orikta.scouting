# ui/graphs.py

import plotly.graph_objects as go
import pandas as pd
from typing import Dict, List
import numpy as np

from tools.grading import (
    DEFAULT_WEIGHTS,
    SUBROLE_WEIGHTS,
    ROLE_PRETTY,
    _normalize_role,
    _match_metric_name,
    _invert_if_negative
)

# ------------------ Color & UX Presets ------------------
# Okabe–Ito palette (color-blind–friendly)
PALETTE = {
    "orange":   "#E69F00",
    "sky":      "#56B4E9",
    "green":    "#009E73",
    "yellow":   "#F0E442",
    "blue":     "#0072B2",
    "vermillion":"#D55E00",
    "purple":   "#CC79A7",
    "black":    "#000000"
}

# Light theme defaults (clean white frontend)
THEME = {
    "player_line": PALETTE["blue"],           # strong blue on white
    "player_fill": "rgba(0,114,178,0.15)",    # translucent blue
    "player_marker_line": "#FFFFFF",          # white outline for markers
    "threshold_line": PALETTE["vermillion"],
    "axis_grid": "#E5E7EB",                   # light gray grid
    "axis_tick": "#6B7280",                   # gray text
    "font": "#111827",                        # near-black text
    "polar_bg": "#FFFFFF",                    # white panel
    "paper_bg": "#FFFFFF",                    # seamless white
    "legend_bg": "rgba(255,255,255,0.9)"      # semi-transparent white box
}

# Zero-weight in the grade but position-relevant for the profile picture:
# shown on the radar (when present in the scout df) so the shape isn't
# limited to the weighted metric set.
PROFILE_EXTRAS: Dict[str, List[str]] = {
    "fw": ["Pass Completion %", "Fouls Drawn per 90"],
    "mf": ["Shots per 90", "Fouls Drawn per 90"],
    "df": ["Goals per 90", "Fouls Drawn per 90"],
    "gk": ["Saves per 90"],
}

def _get_role_metrics(role_hint: str) -> List[str]:
    base, sub = _normalize_role(role_hint)
    metrics = list(DEFAULT_WEIGHTS.get(base, {}).keys())
    if sub and sub in SUBROLE_WEIGHTS:
        metrics.extend(list(SUBROLE_WEIGHTS[sub].keys()))
    metrics.extend(PROFILE_EXTRAS.get(base, []))
    return list(dict.fromkeys(metrics))

def create_spider_graph(
    player_data: pd.DataFrame,
    player_name: str,
    role_hint: str,
    language: str,
    threshold: float = 75.0
) -> go.Figure:
    metrics_to_plot = _get_role_metrics(role_hint)

    if language.lower().startswith("fr"):
        plot_title = f"{player_name} Percentiles (365 derniers jours) {role_hint}"
        axis_title = "Percentile"
        threshold_name = f"{int(threshold)}% des joueurs"
        #role_label = "Rôle"
    else:
        plot_title = f"{player_name} Percentiles (Last 365 days) {role_hint}"
        axis_title = "Percentile"
        threshold_name = f"{int(threshold)}% of players"
        #role_label = "Role"

    if "Percentile" in player_data.columns:
        player_data["Percentile"] = pd.to_numeric(player_data["Percentile"], errors="coerce")

    player_series = pd.Series(index=metrics_to_plot, dtype="float64")

    for metric in metrics_to_plot:
        actual_metric_name = _match_metric_name(list(player_data.index), metric)
        if actual_metric_name and actual_metric_name in player_data.index:
            pct = player_data.loc[actual_metric_name, "Percentile"]
            if not pd.isna(pct):
                inverted_pct = _invert_if_negative(actual_metric_name, pct)
                player_series[metric] = inverted_pct

    player_series = player_series.dropna()
    player_metrics = player_series.index.tolist()
    player_values = player_series.values.tolist()

    # ✅ Close the polygon by repeating the first point
    player_metrics_closed = player_metrics + [player_metrics[0]]
    player_values_closed = player_values + [player_values[0]]

    # ------------------ Create the Plot ------------------
    fig = go.Figure()

    # Player polygon
    fig.add_trace(go.Scatterpolar(
        r=player_values_closed,
        theta=player_metrics_closed,
        fill="toself",
        name=player_name,
        line=dict(color=THEME["player_line"], width=3),
        fillcolor=THEME["player_fill"],
        mode="lines+markers",
        marker=dict(
            size=7,
            symbol="circle",
            color=THEME["player_line"],
            line=dict(color=THEME["player_marker_line"], width=1.6)
        ),
        hovertemplate="<b>%{theta}</b><br>%{r:.1f} " + axis_title + "<extra></extra>"
    ))

    # Threshold polygon (dashed line, also closed)
    fig.add_trace(go.Scatterpolar(
        r=[threshold] * len(player_metrics) + [threshold],
        theta=player_metrics_closed,
        mode="lines",
        name=threshold_name,
        line=dict(color=THEME["threshold_line"], width=2.5, dash="dash"),
        hoverinfo="skip"
    ))

    base, sub = _normalize_role(role_hint)
    pretty_role = ROLE_PRETTY.get(f"{base}:{sub}" if sub else base, role_hint.upper())

    # ------------------ Layout ------------------
    fig.update_layout(
        title=dict(
            text=plot_title,
            font=dict(size=18, color=THEME["font"])
        ),
        title_x=0.5,
        polar=dict(
            bgcolor=THEME["polar_bg"],
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                title=dict(text=axis_title, font=dict(size=10, color=THEME["axis_tick"])),
                tickmode="linear",
                dtick=25,
                gridcolor=THEME["axis_grid"],
                gridwidth=1,
                tickfont=dict(color=THEME["axis_tick"])
            ),
            angularaxis=dict(
                gridcolor=THEME["axis_grid"],
                gridwidth=1,
                tickfont=dict(color=THEME["font"])
            )
        ),
        paper_bgcolor=THEME["paper_bg"],
        font=dict(color=THEME["font"]),
        legend=dict(
            bgcolor=THEME["legend_bg"],
            bordercolor="rgba(0,0,0,0)",
            orientation="h",
            yanchor="top",
            y=-0.22,   # ✅ pushed further down for more gap
            xanchor="center",
            x=0.5,
            font=dict(size=12, color=THEME["font"])
        ),
        margin=dict(l=40, r=40, t=70, b=120),  # ✅ extra bottom margin
        hoverlabel=dict(
            bgcolor="#1F2937",
            font_size=12,
            font_color="#F9FAFB",
            namelength=-1
        ),
        showlegend=True
    )

    return fig

def create_spider_graph_duo(
    playerA_data: pd.DataFrame,
    playerB_data: pd.DataFrame,
    playerA_name: str,
    playerB_name: str,
    role_hint: str,
    language: str,
    threshold: float = 75.0,
    show_threshold: bool = True
) -> go.Figure:
    """
    Two-player spider chart on the same axes.
    - Uses the role_hint to pick the metric set (same as single-player).
    - Only plots metrics that exist for BOTH players (to keep polygons aligned).
    """
    metrics_all = _get_role_metrics(role_hint)

    # i18n bits
    if language.lower().startswith("fr"):
        plot_title = f"{playerA_name} vs {playerB_name} — Percentiles (365 jours) {role_hint}"
        axis_title = "Percentile"
        threshold_name = f"{int(threshold)}% des joueurs"
    else:
        plot_title = f"{playerA_name} vs {playerB_name} — Percentiles (Last 365 days) {role_hint}"
        axis_title = "Percentile"
        threshold_name = f"{int(threshold)}% of players"

    # ensure numeric
    for df in (playerA_data, playerB_data):
        if "Percentile" in df.columns:
            df["Percentile"] = pd.to_numeric(df["Percentile"], errors="coerce")

    # build aligned series (only metrics present for both)
    labels, valsA, valsB = [], [], []
    for metric in metrics_all:
        a_name = _match_metric_name(list(playerA_data.index), metric)
        b_name = _match_metric_name(list(playerB_data.index), metric)
        if not a_name or not b_name:
            continue
        a_pct = playerA_data.loc[a_name, "Percentile"] if a_name in playerA_data.index else np.nan
        b_pct = playerB_data.loc[b_name, "Percentile"] if b_name in playerB_data.index else np.nan
        if pd.isna(a_pct) or pd.isna(b_pct):
            continue
        a_val = _invert_if_negative(a_name, float(a_pct))
        b_val = _invert_if_negative(b_name, float(b_pct))
        labels.append(metric)
        valsA.append(a_val)
        valsB.append(b_val)

    if not labels:
        # fallback: avoid crash if nothing overlaps (shouldn't happen after your table alignment)
        labels = ["No common metrics"]
        valsA = [0.0]
        valsB = [0.0]

    # close polygons
    labels_c = labels + [labels[0]]
    valsA_c  = valsA  + [valsA[0]]
    valsB_c  = valsB  + [valsB[0]]

    # colors for A/B (Okabe–Ito palette, same vibe as single)
    A_line = PALETTE["sky"]       # blue
    A_fill = "rgba(86,180,233,0.22)"
    B_line = PALETTE["orange"]    # orange
    B_fill = "rgba(230,159,0,0.22)"

    fig = go.Figure()

    # A
    fig.add_trace(go.Scatterpolar(
        r=valsA_c,
        theta=labels_c,
        fill="toself",
        name=playerA_name,
        line=dict(color=A_line, width=3),
        fillcolor=A_fill,
        mode="lines+markers",
        marker=dict(size=7, symbol="circle", color=A_line,
                    line=dict(color=THEME["player_marker_line"], width=1.6)),
        hovertemplate=f"<b>%{{theta}}</b><br>%{{r:.1f}} {axis_title}<extra>{playerA_name}</extra>"
    ))

    # B
    fig.add_trace(go.Scatterpolar(
        r=valsB_c,
        theta=labels_c,
        fill="toself",
        name=playerB_name,
        line=dict(color=B_line, width=3),
        fillcolor=B_fill,
        mode="lines+markers",
        marker=dict(size=7, symbol="circle", color=B_line,
                    line=dict(color=THEME["player_marker_line"], width=1.6)),
        hovertemplate=f"<b>%{{theta}}</b><br>%{{r:.1f}} {axis_title}<extra>{playerB_name}</extra>"
    ))

    # Optional threshold ring
    if show_threshold:
        fig.add_trace(go.Scatterpolar(
            r=[threshold] * len(labels_c),
            theta=labels_c,
            mode="lines",
            name=threshold_name,
            line=dict(color=THEME["threshold_line"], width=2.5, dash="dash"),
            hoverinfo="skip"
        ))

    # layout
    fig.update_layout(
        title=dict(text=plot_title, font=dict(size=18, color=THEME["font"])),
        title_x=0.5,
        polar=dict(
            bgcolor=THEME["polar_bg"],
            radialaxis=dict(visible=True, range=[0, 100],
                            title=dict(text=axis_title, font=dict(size=10, color=THEME["axis_tick"])),
                            tickmode="linear", dtick=25,
                            gridcolor=THEME["axis_grid"], gridwidth=1,
                            tickfont=dict(color=THEME["axis_tick"])),
            angularaxis=dict(gridcolor=THEME["axis_grid"], gridwidth=1,
                             tickfont=dict(color=THEME["font"]))
        ),
        paper_bgcolor=THEME["paper_bg"],
        font=dict(color=THEME["font"]),
        legend=dict(
            bgcolor=THEME["legend_bg"],
            bordercolor="rgba(0,0,0,0)",
            orientation="h",
            yanchor="top", y=-0.22,
            xanchor="center", x=0.5,
            font=dict(size=12, color=THEME["font"])
        ),
        margin=dict(l=40, r=40, t=70, b=120),
        hoverlabel=dict(bgcolor="#1F2937", font_size=12, font_color="#F9FAFB", namelength=-1),
        showlegend=True
    )
    return fig


# ------------------ Market value history ------------------

def _mv_window(history: List[dict], months: int = 18) -> tuple[List[dict], bool]:
    """Points for the chart: the last `months` months; when that window
    is too sparse (values can go unchanged for years), the last 5 points
    regardless of age.  Returns (points, recent_window_used)."""
    import time as _time
    cutoff_ms = (_time.time() - months * 30 * 86400) * 1000
    pts = [p for p in history if p.get("date_ms", 0) >= cutoff_ms]
    if len(pts) >= 2:
        return pts, True
    return history[-5:], False


def _mv_traces(history: List[dict], name: str, color: str,
               fillcolor: str) -> go.Scatter:
    from datetime import datetime
    xs = [datetime.fromtimestamp(p["date_ms"] / 1000) for p in history]
    ys = [p["value_eur"] / 1e6 for p in history]
    custom = [[p.get("value_str", ""), p.get("club", "")] for p in history]
    return go.Scatter(
        x=xs, y=ys, customdata=custom,
        name=name,
        line=dict(color=color, width=2.5),
        fill="tozeroy", fillcolor=fillcolor,
        mode="lines+markers",
        marker=dict(size=6, color=color,
                    line=dict(color=THEME["player_marker_line"], width=1.2)),
        hovertemplate=("<b>%{customdata[1]}</b><br>%{x|%d %b %Y}"
                       "<br>%{customdata[0]}<extra>" + name + "</extra>"),
    )


def _mv_layout(title_text: str) -> dict:
    return dict(
        title=dict(text=title_text, font=dict(size=14, color=THEME["font"])),
        title_x=0.5,
        paper_bgcolor=THEME["paper_bg"],
        plot_bgcolor=THEME["paper_bg"],
        font=dict(color=THEME["font"], size=11),
        yaxis=dict(tickprefix="€", ticksuffix="M", gridcolor=THEME["axis_grid"],
                   zerolinecolor=THEME["axis_grid"], tickfont=dict(size=10)),
        xaxis=dict(gridcolor=THEME["axis_grid"], tickfont=dict(size=10)),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="center", x=0.5, bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=50, r=20, t=40, b=30),
        hoverlabel=dict(bgcolor="#1F2937", font_size=12, font_color="#F9FAFB",
                        namelength=-1),
    )


def create_market_value_figure(
    history: List[dict],
    player_name: str,
    language: str,
    months: int = 18,
) -> go.Figure | None:
    """Small step chart of the market value over the last `months` months
    (Transfermarkt values are piecewise constant — step-after is the honest
    shape).  None when there is nothing to plot."""
    if not history:
        return None
    pts, recent = _mv_window(history, months)
    if len(pts) < 2:
        return None
    if str(language).lower().startswith("fr"):
        title = (f"Valeur marchande — {months} derniers mois" if recent
                 else "Valeur marchande — historique récent")
    else:
        title = (f"Market value — last {months} months" if recent
                 else "Market value — recent history")
    fig = go.Figure(data=_mv_traces(
        pts, player_name, THEME["player_line"], THEME["player_fill"]))
    fig.update_layout(**_mv_layout(title))
    fig.update_layout(height=280)
    return fig


_MV_SERIES_COLORS = [
    (PALETTE["sky"], "rgba(86,180,233,0.15)"),
    (PALETTE["orange"], "rgba(230,159,0,0.15)"),
    (PALETTE["green"], "rgba(0,158,115,0.15)"),
    (PALETTE["purple"], "rgba(204,121,167,0.15)"),
    (PALETTE["vermillion"], "rgba(213,94,0,0.15)"),
    (PALETTE["blue"], "rgba(0,114,178,0.15)"),
]


def create_market_value_figure_multi(
    series: list[tuple[str, List[dict]]],
    language: str,
    months: int = 18,
) -> go.Figure | None:
    """N-player market-value chart on shared axes — `series` is
    (player_name, history) pairs; players without a plottable history are
    skipped.  None when nothing plots."""
    plottable: list[tuple[str, List[dict]]] = []
    recent = False
    for name, history in series:
        if not history:
            continue
        pts, rec = _mv_window(history, months)
        if len(pts) >= 2:
            plottable.append((name, pts))
            recent = recent or rec
    if not plottable:
        return None
    if str(language).lower().startswith("fr"):
        title = (f"Valeur marchande — {months} derniers mois" if recent
                 else "Valeur marchande — historique récent")
    else:
        title = (f"Market value — last {months} months" if recent
                 else "Market value — recent history")
    fig = go.Figure()
    for i, (name, pts) in enumerate(plottable):
        color, fill = _MV_SERIES_COLORS[i % len(_MV_SERIES_COLORS)]
        fig.add_trace(_mv_traces(pts, name, color, fill))
    fig.update_layout(**_mv_layout(title))
    fig.update_layout(height=280)
    return fig


def create_market_value_figure_duo(
    history_a: List[dict],
    history_b: List[dict],
    name_a: str,
    name_b: str,
    language: str,
    months: int = 18,
) -> go.Figure | None:
    """Two-player market-value chart on shared axes."""
    return create_market_value_figure_multi(
        [(name_a, history_a), (name_b, history_b)],
        language, months=months)
