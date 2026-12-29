# evals/capture_benchmark_gt.py
#
# Capture API-football ground truth for benchmark v1.
#
#   python evals/capture_benchmark_gt.py
#
# Reads evals/benchmark_v1_questions.json, resolves each question's gt spec
# against live API-football data, and writes
# evals/benchmark_v1_ground_truth.json (date-stamped — rerun on benchmark
# day so the ground truth matches the day the answers are collected).
#
# Ground truth is the arbiter: capture it the SAME DAY the three systems
# answer the questions.
#
# API-economy: the free plan allows ~10 req/min and returns EMPTY 200s
# when over budget (which the in-process TTL cache would then poison for
# 12h). So this script never uses search_player()'s variant storm
# (~40 calls per name); it targets the known league directly with the
# lowercase last name (1-2 calls per player), uses the topscorers /
# topassists endpoints for leaderboards (1 exact call), throttles every
# request, and retries once through the cache on empty results.

from __future__ import annotations
import json
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from utils.api_football import (  # noqa: E402
    current_season, _get, _search_in_league, _name_score,
    pick_best_player, get_player_by_id, best_stats_entry,
)

QUESTIONS_PATH = REPO / "evals" / "benchmark_v1_questions.json"
OUT_PATH = REPO / "evals" / "benchmark_v1_ground_truth.json"

LEAGUE_IDS = {
    "Premier League": 39, "La Liga": 140, "Bundesliga": 78,
    "Serie A": 135, "Ligue 1": 61, "Jupiler Pro League": 144,
}
# Where a club-affiliation player might plausibly play (league unknown —
# that IS the question). Ordered by likelihood.
CLUB_SEARCH_LEAGUES = [39, 140, 61, 135, 78, 307, 144]

THROTTLE_S = 6.5          # free plan: ~10 requests/min
_last_call = 0.0


def _throttle() -> None:
    global _last_call
    wait = THROTTLE_S - (time.monotonic() - _last_call)
    if wait > 0:
        time.sleep(wait)
    _last_call = time.monotonic()


def _strip_accents(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ASCII", "ignore").decode()


def _search_variants(name: str) -> list[str]:
    """Search strings the API actually matches: accent-stripped lowercase
    full name, last name, and — for hyphenated last names — the first
    segment ('alexander-arnold' → 'alexander')."""
    last = name.strip().split()[-1]
    base = _strip_accents(last).lower()
    variants = [_strip_accents(name).lower(), base]
    if "-" in base:
        variants.append(base.split("-")[0])
    seen, out = set(), []
    for v in variants:
        if v and v not in seen:
            seen.add(v)
            out.append(v)
    return out


def _search(name: str, league_id: int, season: int) -> list[dict]:
    """Throttled league-targeted search; one uncached retry on empty
    (the API returns empty 200s when over budget)."""
    for q in _search_variants(name):
        _throttle()
        results = _search_in_league(q, league_id, season)
        if not results:
            time.sleep(4)
            results = _search_in_league.__wrapped__(q, league_id, season)
        if results:
            return results
    return []


def _resolve_player(name: str, league_id: int, season: int) -> dict:
    """Find `name` in the given league; return the response item."""
    results = _search(name, league_id, season)
    best = pick_best_player(results, name) if results else None
    if best is None or _name_score(best, name) < 3:
        raise RuntimeError(f"no confident match for {name!r} in league "
                            f"{league_id} ({season})")
    return best


def _stat_value(entry: dict, stat: str):
    if stat == "goals":
        return int((entry.get("goals") or {}).get("total") or 0)
    if stat == "assists":
        return int((entry.get("goals") or {}).get("assists") or 0)
    if stat == "appearances":
        return int((entry.get("games") or {}).get("appearences") or 0)
    raise ValueError(f"unknown stat: {stat}")


def _league_entry(entries: list[dict], league: str) -> dict:
    lid = LEAGUE_IDS[league]
    for e in entries:
        if (e.get("league") or {}).get("id") == lid:
            return e
    return max(entries, key=lambda e: (e.get("games") or {}).get("minutes") or 0)


def _season_entries(pid: int, season: int) -> list[dict]:
    """Statistics entries for a player-season. get_player_by_id returns
    response ITEMS ({player, statistics}) — the stats are nested."""
    _throttle()
    items = get_player_by_id(pid, season)
    entries: list[dict] = []
    for it in items or []:
        entries.extend(it.get("statistics") or [])
    return entries


def _player_stat(spec: dict, season: int) -> dict:
    item = _resolve_player(spec["player"], LEAGUE_IDS[spec["league"]], season)
    pid = (item.get("player") or {}).get("id")
    entries = _season_entries(pid, season)
    if not entries:
        raise RuntimeError(f"no {season} statistics for {spec['player']}")
    entry = _league_entry(entries, spec["league"])
    return {
        "player": spec["player"],
        "club": (entry.get("team") or {}).get("name"),
        "league": spec["league"],
        "stat": spec["stat"],
        "value": _stat_value(entry, spec["stat"]),
        "season": season,
        "appearances": int((entry.get("games") or {}).get("appearences") or 0),
        "minutes": int((entry.get("games") or {}).get("minutes") or 0),
    }


def _player_club(spec: dict, season: int) -> dict:
    last = spec["player"].strip().split()[-1]
    for lid in CLUB_SEARCH_LEAGUES:
        results = _search(spec["player"], lid, season)
        best = pick_best_player(results, spec["player"]) if results else None
        if best is not None and _name_score(best, spec["player"]) >= 3:
            entry = max(best.get("statistics") or [],
                        key=lambda e: (e.get("games") or {}).get("minutes") or 0,
                        default=None)
            return {
                "player": spec["player"],
                "club": (entry.get("team") or {}).get("name") if entry else None,
                "league": (entry.get("league") or {}).get("name") if entry else None,
                "season": season,
            }
    raise RuntimeError(f"{spec['player']!r} not found in any candidate league")


def _top_n(spec: dict, season: int) -> dict:
    lid = LEAGUE_IDS[spec["league"]]
    endpoint = ("players/topscorers" if spec["stat"] == "goals"
                else "players/topassists")
    _throttle()
    data = _get(endpoint, {"league": lid, "season": season})
    pool = data.get("response") or []
    if not pool:
        raise RuntimeError(f"empty {endpoint} for league {lid} ({season})")
    # topscorers/topassists items are response objects — stats are nested
    ranked = sorted(pool, key=lambda p: _stat_value(best_stats_entry(p) or {},
                                                    spec["stat"]),
                    reverse=True)[: spec["top_n"]]
    return {
        "league": spec["league"],
        "stat": spec["stat"],
        "season": season,
        "source": endpoint,
        "top": [
            {"rank": i + 1, "player": p.get("player", {}).get("name"),
             "club": ((best_stats_entry(p) or {}).get("team") or {}).get("name"),
             "value": _stat_value(best_stats_entry(p) or {}, spec["stat"])}
            for i, p in enumerate(ranked)
        ],
    }


def _compare(spec: dict, season: int) -> dict:
    sides = [
        _player_stat({**side, "stat": spec["stat"]}, season)
        for side in spec["sides"]
    ]
    winner = max(sides, key=lambda s: s["value"])
    return {"stat": spec["stat"], "season": season, "sides": sides,
            "expected_verdict": winner["player"]}


def _trend(spec: dict, season: int) -> dict:
    item = _resolve_player(spec["player"], LEAGUE_IDS[spec["league"]], season)
    pid = (item.get("player") or {}).get("id")
    entries_cur = _season_entries(pid, season)
    entries_prev = _season_entries(pid, season - 1)
    if not entries_cur:
        raise RuntimeError(f"no {season} statistics for {spec['player']}")

    def g_a(entries):
        if not entries:
            return None
        e = _league_entry(entries, spec["league"])
        return {"goals": _stat_value(e, "goals"),
                "assists": _stat_value(e, "assists"),
                "minutes": int((e.get("games") or {}).get("minutes") or 0)}

    cur, prev = g_a(entries_cur), g_a(entries_prev)
    improving = None
    if cur and prev:
        improving = (cur["goals"] + cur["assists"]) > (prev["goals"] + prev["assists"])
    return {"player": spec["player"], "league": spec["league"],
            "current_season": season, "previous_season": season - 1,
            "current": cur, "previous": prev,
            "expected_verdict": ("improving" if improving else
                                 "declining" if improving is False else None)}


def main() -> int:
    data = json.loads(QUESTIONS_PATH.read_text())
    season = current_season()
    gt: dict[str, dict] = {}
    errors: list[tuple[str, str]] = []

    for q in data["questions"]:
        spec = q["gt"]
        qid, qtype = q["id"], spec["type"]
        try:
            if qtype == "player_stat":
                gt[qid] = _player_stat(spec, season)
            elif qtype == "player_club":
                gt[qid] = _player_club(spec, season)
            elif qtype == "top_n":
                gt[qid] = _top_n(spec, season)
            elif qtype == "compare":
                gt[qid] = _compare(spec, season)
            elif qtype == "trend":
                gt[qid] = _trend(spec, season)
            elif qtype == "rubric":
                gt[qid] = {"rubric": spec["expect"]}
            else:
                raise ValueError(f"unknown gt type: {qtype}")
            print(f"[ok] {qid}")
        except Exception as e:  # noqa: BLE001 — report and continue
            errors.append((qid, str(e)))
            print(f"[FAIL] {qid}: {e}")

    out = {
        "benchmark": data["benchmark"],
        "captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "season": season,
        "ground_truth": gt,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(f"\n{len(gt)}/{len(data['questions'])} captured → {OUT_PATH.name}")
    if errors:
        print("failed:", ", ".join(q for q, _ in errors))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
