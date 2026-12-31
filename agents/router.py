# agents/router.py
#
# Agentic orchestrator: an LLM loop that plans tool calls, observes their
# outputs, and decides the next action until the user's question is fully
# answered.  final_answer is the canonical terminal control action: it
# selects which observations (by stable source ID) become the user-visible
# outputs and the answer layer's evidence, in order.  It is NOT a classifier
# route and carries no prose.  Budget- or error-forced termination is logged
# separately from model-initiated final_answer.  Out-of-scope queries get a
# polite refusal.

from __future__ import annotations
import json
import re
import time
from datetime import datetime, timezone

from tools.analyze import analyze_player
from tools.compare import compare_players
from tools.grade import grade_players
from tools.similar import similar_players
from tools.discover import discover_players
from tools.shortlist import shortlist
from tools.trend import trend_players
from tools.market_value import market_value_report
from prompts.render import render
from utils.api_football import _normalize_name, current_season
from utils.llm_client import (llm_route, llm_chat, llm_chat_stream,
                              ACTIVE_ROUTER_MODEL, LLM_PROVIDER)
from utils.traces import Trace
import utils.pipeline_log as pipeline_log

_ROUTER_SYSTEM = render("router.j2")

MAX_TURNS = 6            # orchestrator LLM turns per query
MAX_TOOL_CALLS = 4       # tool executions per query
OBSERVATION_CHAR_CAP = 4000
SEPARATOR = "\n\n---\n\n"

_TOOL_ACTIONS = ("analyze", "compare", "grade", "similar", "discover", "shortlist", "trend",
                 "market_value")

# ------------------------------------------------------------------ #
# LLM turn                                                             #
# ------------------------------------------------------------------ #
def _parse_llm_json(raw: str) -> dict | None:
    """Parse the orchestrator's JSON response, tolerating the three ways
    small models mangle it: code fences, prose around the object, and
    truncation (reasoning tokens can exhaust the budget mid-JSON —
    balancing the open braces rescues the decision).  Returns None when
    nothing salvageable remains."""
    if not raw:
        return None
    s = raw.strip()
    if s.startswith("```"):
        s = s.strip("` \t\r\n")
    start = s.find("{")
    if start == -1:
        return None
    s = s[start:]
    end = s.rfind("}")
    if end != -1:
        s = s[:end + 1]
    try:
        result = json.loads(s)
        return result if isinstance(result, dict) else None
    except json.JSONDecodeError:
        pass
    repaired = _balance_json(s)
    if repaired is not None:
        try:
            result = json.loads(repaired)
            return result if isinstance(result, dict) else None
        except json.JSONDecodeError:
            pass
    return None


def _balance_json(s: str) -> str | None:
    """Close braces/brackets and strings left open by truncation, so a
    cut-off JSON object parses.  None when the structure is contradictory
    (mismatched closer)."""
    stack: list[str] = []
    in_str = False
    esc = False
    for ch in s:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if not stack:
                return None
            opener = stack.pop()
            if (opener, ch) not in (("{", "}"), ("[", "]")):
                return None
    if in_str:
        s += '"'
    s = s.rstrip().rstrip(",")   # dangling comma from a cut member
    closers = "".join("}" if c == "{" else "]" for c in reversed(stack))
    return s + closers


def _llm_turn(messages: list[dict]) -> dict | None:
    """One orchestrator LLM call (JSON mode). Returns the parsed decision
    dict, or None when the model returned unparseable output."""
    pipeline_log.log(f"[router] Orchestrator turn ({LLM_PROVIDER}/{ACTIVE_ROUTER_MODEL})…")
    try:
        raw = llm_route(messages=messages, max_tokens=512)
    except Exception as e:
        pipeline_log.log(f"[router] Orchestrator error: {e}", level="error")
        return {"action": "_error", "message": f"⚠️ Router error: {e}"}
    result = _parse_llm_json(raw)
    if result is not None:
        pipeline_log.log(
            f"[router] Action: {result.get('action', '?')} | "
            f"Language: {result.get('language', '?')}",
            level="success",
        )
        return result
    pipeline_log.log(
        f"[router] Malformed JSON from orchestrator — raw head: "
        f"{raw[:300]!r}", level="error")
    return None


# ------------------------------------------------------------------ #
# Fallback messages                                                    #
# ------------------------------------------------------------------ #
def _no_player_msg(language: str) -> str:
    if language == "Français":
        return (
            "⚠️ Je n'ai pas pu identifier de nom de joueur dans votre requête.\n\n"
            "Essayez : _Analyser Mbappé_ ou _Comparer Bellingham et Pedri_."
        )
    return (
        "⚠️ I couldn't identify a player name in your query.\n\n"
        "Try: _Analyze Bellingham_ or _Compare Mbappe vs Yamal_."
    )


def _default_out_of_scope(language: str) -> str:
    if language == "Français":
        return (
            "Je suis un assistant de **scouting football**. Je peux :\n\n"
            "- **Analyser** un joueur : _Analyser Kylian Mbappé_\n"
            "- **Noter** un joueur : _Quelle note pour Saliba ?_ / _Note Saliba en tant que milieu défensif_\n"
            "- **Comparer** deux joueurs : _Comparer Bellingham et Pedri_\n"
            "- **Trouver des joueurs similaires** : _Qui joue comme Bellingham ?_\n"
            "- **Découvrir** des joueurs par critères : _Trouve les meilleurs jeunes milieux en Ligue 1_"
        )
    return (
        "I'm a **football scouting assistant**. I can:\n\n"
        "- **Analyze** a single player: _Analyze Jude Bellingham_\n"
        "- **Grade** a player: _What grade does Saliba get?_ / _Grade Saliba as a defensive midfielder_\n"
        "- **Compare** two players: _Compare Mbappe vs Yamal_\n"
        "- **Find similar players**: _Who plays like Bellingham?_\n"
        "- **Discover** players by criteria: _Find the best U21 left-backs in Ligue 1_"
    )


def _default_blocked(language: str) -> str:
    if language == "Français":
        return (
            "Je suis uniquement un assistant de **scouting football**. "
            "Essayez : _Analyser Mbappé_ ou _Comparer Bellingham et Pedri_."
        )
    return (
        "I'm a **football scouting assistant** and can only analyze or compare players. "
        "Try: _Analyze Bellingham_ or _Compare Mbappe vs Yamal_."
    )


def _compare_needs_two(language: str) -> str:
    if language == "Français":
        return "⚠️ La comparaison exige exactement 2 noms de joueurs dans args.players."
    return "⚠️ compare requires exactly 2 player names in args.players."


def _truncated_note(language: str) -> str:
    if language == "Français":
        return "_(Budget d'étapes atteint — affichage des résultats collectés jusqu'ici.)_"
    return "_(Step budget reached — showing the results collected so far.)_"


# ------------------------------------------------------------------ #
# Tool execution                                                       #
# ------------------------------------------------------------------ #
def _run_tool(
    action: str,
    args: dict,
    language: str,
    user_query: str,
) -> str:
    """Execute one tool with validated arguments.  Invalid arguments and
    crashes return a ⚠️ observation so the orchestrator can self-correct
    on the next turn instead of hard-failing."""
    players = (args.get("players") or []) if isinstance(args, dict) else []
    try:
        if action == "analyze":
            if not players:
                return _no_player_msg(language)
            pipeline_log.log(f"[router] Tool: analyze → {players[:1]}")
            return analyze_player(
                players[:1], language=language, user_query=user_query,
            )
        if action == "compare":
            if len(players) < 2:
                return _compare_needs_two(language)
            pipeline_log.log(f"[router] Tool: compare → {players[:2]}")
            return compare_players(
                players[:2], language=language, user_query=user_query,
            )
        if action == "grade":
            if not players:
                return _no_player_msg(language)
            role = args.get("role")
            pipeline_log.log(f"[router] Tool: grade → {players[:1]} (role={role})")
            return grade_players(
                players[:1], language=language, role=role,
            )
        if action == "similar":
            if not players:
                return _no_player_msg(language)
            pipeline_log.log(f"[router] Tool: similar → {players[:1]} (league={args.get('league')})")
            return similar_players(
                players[:1], language=language, user_query=user_query,
                league=args.get("league"),
            )
        if action == "discover":
            criteria = args.get("criteria") or {}
            pipeline_log.log(f"[router] Tool: discover → {criteria}")
            return discover_players(
                criteria, language=language, user_query=user_query,
            )
        if action == "shortlist":
            op = args.get("operation") or "view"
            pipeline_log.log(f"[router] Tool: shortlist → {op} ({args.get('list_name') or 'default'})")
            return shortlist(
                op,
                players=args.get("players") or [],
                list_name=args.get("list_name") or "default",
                language=language,
            )
        if action == "trend":
            if not players:
                return _no_player_msg(language)
            pipeline_log.log(f"[router] Tool: trend → {players[:1]}")
            return trend_players(players[:1], language=language)
        if action == "market_value":
            if not players:
                return _no_player_msg(language)
            pipeline_log.log(f"[router] Tool: market_value → {players}")
            return market_value_report(
                players, language=language, user_query=user_query,
            )
        return f"⚠️ Unknown tool: {action}"
    except Exception as e:
        pipeline_log.log(f"[router] Tool {action} crashed: {e}", level="error")
        return f"⚠️ Tool {action} failed: {e}"


# ------------------------------------------------------------------ #
# Name provenance guard                                                 #
# ------------------------------------------------------------------ #
def _invented_names(names: list, user_query: str, observations_text: str) -> list[str]:
    """Return names that appear neither in the user's query nor in any tool
    observation — i.e. names the agent pulled from world knowledge.

    The LLM is instructed to only use user-written or observation-derived
    names, but prompts are probabilistic; this guard makes the rule
    mechanical.  Comparison is accent-insensitive ("Mbappé" matches a
    user-typed "Mbappe") and short tokens (<=3 chars) are ignored so
    abbreviated pool names ("J. Bellingham") never trip it.
    """
    allowed = _normalize_name(f"{user_query} {observations_text}")
    invented = []
    for name in names:
        if not isinstance(name, str) or not name.strip():
            continue
        tokens = [t for t in _normalize_name(name).split() if len(t) > 3]
        if tokens and not any(t in allowed for t in tokens):
            invented.append(name)
    return invented


# ------------------------------------------------------------------ #
# Source-ID validation (final_answer guard)                            #
# ------------------------------------------------------------------ #
def _validate_source_ids(ids, collected: list[str]) -> tuple[bool, str]:
    """final_answer's source_ids must reference collected observations,
    without duplicates.  Unknown or duplicate IDs are hard errors: the
    final_answer is rejected and the orchestrator is asked to correct
    it — never silently coerced to 'all outputs'."""
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        return False, ("source_ids must be a list of source ID strings "
                       '("s1", "s2", ...).')
    unknown = [i for i in ids if i not in collected]
    if unknown:
        return False, (f"Unknown source ID(s) {unknown}. Available: "
                       f"{collected or 'none — no tool has run yet'}.")
    if len(ids) != len(set(ids)):
        return False, "Duplicate source ID(s) in source_ids."
    return True, ""


# ------------------------------------------------------------------ #
# Observation sanitization                                             #
# ------------------------------------------------------------------ #
def _sanitize_observation(md: str, cap: int = OBSERVATION_CHAR_CAP) -> str:
    """Tool output → compact text observation for the orchestrator context.

    Interactive charts (plotly / HTML embeds) are replaced by a placeholder
    and the total length is capped — the orchestrator only needs the text
    to plan the next step, not the markup the user will see.
    """
    START, END = "<!--PLOTLY_START-->", "<!--PLOTLY_END-->"
    while START in md and END in md:
        pre, rest = md.split(START, 1)
        _, post = rest.split(END, 1)
        md = pre + "[interactive chart omitted]" + post
    # raw plotly embeds without markers (same pattern app.display_report handles)
    md = re.sub(r'<div id=".*?</script>', "[interactive chart omitted]", md, flags=re.DOTALL)
    if len(md) > cap:
        md = md[:cap] + "\n…[observation truncated]"
    return md


# ------------------------------------------------------------------ #
# Final assembly                                                       #
# ------------------------------------------------------------------ #
def _assemble_final(outputs: list[str], language: str,
                    truncated: bool = False) -> str:
    """Deliverable body = the selected tool outputs verbatim, separated by
    horizontal rules.  The router writes no prose — the answer layer's
    synthesized answer sits above this body.

    Internal section breaks inside a tool output must not be confused with
    the deliverable's source boundaries (the answer layer numbers sources
    per tool output, and the UI splits the body on SEPARATOR): rewrite
    them to an equivalent horizontal rule so SEPARATOR separates tool
    outputs only.
    """
    parts = [p.replace(SEPARATOR, "\n\n***\n\n") for p in outputs]
    if truncated:
        parts.append(_truncated_note(language))
    if not parts:
        return _default_out_of_scope(language)
    return SEPARATOR.join(parts) if len(parts) > 1 else parts[0]


def _today_context() -> str:
    """Per-request date context. Lets the router resolve 'this season'
    phrasing and lets the answer layer date-stamp freshness statements
    ('as of today'). Server-controlled — never user-injectable."""
    today = datetime.now(timezone.utc).strftime("%d %B %Y")
    season = current_season()
    return (f"\n\nToday's date: {today}. "
            f"The current European season is {season}/{(season + 1) % 100:02d}.")


# ------------------------------------------------------------------ #
# Answer layer — always answer the initial question                    #
# ------------------------------------------------------------------ #
def _synthesize_answer(
    user_query: str,
    outputs: list[str],
    language: str,
    output_tools: list[str] | None = None,
    on_delta=None,
) -> str:
    """One narrative call that answers the user's question, grounded in the
    SELECTED tool outputs (the evidence final_answer chose).  The
    deterministic outputs (tables, graphs, reports) are shown beneath it
    verbatim — this layer is the answer, they are the evidence.  An empty
    selection is valid: the layer answers conversationally (guidance,
    clarification) with no sources.  `on_delta(text)`, when given, receives
    the answer's text chunks as they arrive (live streaming to the client)."""
    tools = output_tools or ["tool"] * len(outputs)
    sections = []
    for i, (tool, out) in enumerate(zip(tools, outputs), 1):
        sections.append(f"## Source {i} — {tool}\n{_sanitize_observation(out)}")
    context = "\n\n".join(sections) or (
        "(No tool sources were selected — answer the user's question "
        "conversationally: guidance, clarification, or a short explanation. "
        "Do not invent player data.)"
    )
    if len(context) > 12000:
        pipeline_log.log(
            f"[router] Answer context truncated: {len(context)} → 12000 chars "
            f"— tail of last source may be lost",
            level="warning",
        )
        context = context[:12000] + "\n…(truncated)"
    prompt = render("answer.j2", user_query=user_query, sources=context) \
        + _today_context()
    answer = ""
    try:
        pipeline_log.log("[router] Synthesizing answer (narrative LLM)…")
        if on_delta is not None:
            # streaming pass — deltas go to the client as they arrive.
            # A stream that dies mid-answer is discarded whole: the client
            # swaps the streamed text for the final payload anyway.
            buf: list[str] = []
            try:
                for delta in llm_chat_stream(prompt, language, temperature=0.3,
                                             kind="answer"):
                    buf.append(delta)
                    on_delta(delta)
                answer = "".join(buf).strip()
            except Exception as e:
                pipeline_log.log(f"[router] Answer streaming failed: {e}", level="warning")
        if not answer:
            # no callback, or the stream yielded nothing → blocking call
            answer = llm_chat(prompt, language, temperature=0.3,
                              kind="answer").strip()
        if not answer or answer.startswith("⚠️"):
            pipeline_log.log(f"[router] Answer synthesis failed: {answer[:80]}", level="warning")
            return ""
        pipeline_log.log("[router] Answer synthesized", level="success")
        return answer
    except Exception as e:
        pipeline_log.log(f"[router] Answer synthesis crashed: {e}", level="warning")
        return ""


def _deliver(
    user_query: str,
    outputs: list[str],
    language: str,
    skip_llm: bool,
    truncated: bool = False,
    trace: "Trace | None" = None,
    output_tools: list[str] | None = None,
    on_delta=None,
    conversational: bool = False,
) -> tuple[str, str]:
    """Assemble the deliverable: a synthesized answer to the user's question
    on top, the SELECTED tool outputs verbatim beneath.  `conversational`
    marks a final_answer with an empty selection — the answer layer replies
    with no sources.  When synthesis is skipped (fast preview) or fails,
    the outputs (or the guidance default) stand alone.

    A LONE grade output skips synthesis entirely: the grade markdown is
    the complete, deterministic, already-localized answer.  A narrative
    would only paraphrase it, and the answer layer's citation grammar
    ([[Metric Name]] → percentile pill) has no percentile table to bind
    to in the grade output, so tokens degrade to stray text.  Multi-source
    deliveries (e.g. grade + analyze) still synthesize — weaving sources
    is the layer's job."""
    if (outputs or conversational) and not skip_llm:
        if output_tools == ["grade"] and outputs:
            pipeline_log.log(
                "[router] Lone grade output — deterministic answer, no narrative",
                level="success")
            return _assemble_final(outputs, language, truncated=truncated), language
        t0 = time.perf_counter()
        answer = _synthesize_answer(user_query, outputs, language,
                                    output_tools=output_tools, on_delta=on_delta)
        if trace is not None:
            trace.add("synthesis", latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                      chars=len(answer), used=bool(answer))
        if answer:
            if not outputs:
                return answer, language
            body = _assemble_final(outputs, language, truncated=truncated)
            return answer + SEPARATOR + body, language
    return _assemble_final(outputs, language, truncated=truncated), language


# ------------------------------------------------------------------ #
# Public entry point — the agentic loop                                #
# ------------------------------------------------------------------ #
def route_query(user_query: str, skip_llm: bool = False,
                on_answer_delta=None) -> tuple[str, str]:
    """
    Agentic orchestrator.  Plans tool calls, observes their outputs, and
    iterates until final_answer selects the deliverable sources.

    Every observation gets a stable source ID ("s1", "s2", ...).  The
    final_answer action selects which of them the user sees and the answer
    layer uses, in order; unselected observations stay trace-only.
    Budget- or error-forced termination is logged separately
    (tool_budget_exhausted / turn_budget_exhausted / llm_error).

    `on_answer_delta(text)`, when given, receives the synthesized answer's
    text chunks as they arrive from the narrative LLM (live streaming).

    Returns:
        (response_markdown: str, language: str)
        language is "English" or "Français".
    """
    trace = Trace(user_query, meta={"router_model": ACTIVE_ROUTER_MODEL,
                                    "provider": LLM_PROVIDER, "skip_llm": skip_llm})
    messages: list[dict] = [
        {"role": "system", "content": _ROUTER_SYSTEM + _today_context()},
        {"role": "user",   "content": user_query},
    ]
    outputs: list[str] = []
    output_tools: list[str] = []   # tool name per output, for citations
    source_ids: list[str] = []     # "s1", "s2", ... parallel to outputs
    language = "English"
    tool_calls = 0
    observations_text = ""   # accumulated observations, for the name guard
    empty_selection_corrected = False  # one corrective retry for [] selections

    for turn_no in range(MAX_TURNS):
        t_turn = time.perf_counter()
        routing = _llm_turn(messages)

        # malformed JSON → one corrective retry, then give up gracefully
        if routing is None:
            messages.append({
                "role": "user",
                "content": ("Your last reply was not valid JSON. Return ONLY the "
                            "JSON object described in the system prompt."),
            })
            routing = _llm_turn(messages)
            if routing is None:
                pipeline_log.log("[router] Malformed JSON twice — aborting loop", level="error")
                break

        trace.add("turn", n=turn_no + 1,
                  latency_ms=round((time.perf_counter() - t_turn) * 1000, 1),
                  action=routing.get("action"), args=routing.get("args"),
                  language=routing.get("language"))

        # LLM/API-level failure
        if routing.get("action") == "_error":
            msg = (routing.get("message") or "").strip()
            trace.write("llm_error", output_chars=len(msg))
            return (msg or _default_out_of_scope(language)), language

        lang_code = routing.get("language") or ("fr" if language == "Français" else "en")
        language = "Français" if lang_code == "fr" else "English"
        action = routing.get("action", "out_of_scope")
        thought = (routing.get("thought") or "").strip()
        if thought:
            pipeline_log.log(f"[router] Thought: {thought}")

        # ---- guardrail terminals ----
        if action == "blocked":
            pipeline_log.log("[router] Guardrail triggered — query blocked", level="warning")
            msg = (routing.get("message") or "").strip() or _default_blocked(language)
            trace.write("blocked", output_chars=len(msg))
            return msg, language

        if action == "out_of_scope":
            pipeline_log.log("[router] Out of scope — returning guidance message", level="warning")
            msg = (routing.get("message") or "").strip() or _default_out_of_scope(language)
            trace.write("out_of_scope", output_chars=len(msg))
            return msg, language

        # ---- canonical terminal: final_answer ----
        if action == "final_answer":
            args = routing.get("args")
            ids = args.get("source_ids") if isinstance(args, dict) else None
            valid, problem = _validate_source_ids(ids, source_ids)
            if not valid:
                pipeline_log.log(f"[router] final_answer rejected: {problem}",
                                 level="warning")
                trace.add("source_id_error", problem=problem, ids=ids,
                          turn=turn_no + 1)
                messages.append({"role": "assistant", "content": json.dumps(routing)})
                messages.append({
                    "role": "user",
                    "content": (f"⚠️ Rejected final_answer: {problem} "
                                "Return a corrected final_answer."),
                })
                continue
            # Empty selection while successful observations exist → the model
            # sometimes wobbles on grade outputs and drops the deliverable.
            # One corrective retry (mechanical, like source-ID validation);
            # if it insists, the selection stands.
            if (not ids and outputs and not empty_selection_corrected
                    and any(not o.startswith("⚠️") and o.strip() for o in outputs)):
                empty_selection_corrected = True
                pipeline_log.log(
                    "[router] final_answer selected [] with successful "
                    "observations — asking to correct", level="warning")
                trace.add("empty_selection_error", turn=turn_no + 1)
                messages.append({"role": "assistant", "content": json.dumps(routing)})
                messages.append({
                    "role": "user",
                    "content": ("⚠️ Rejected final_answer: you selected no sources "
                                "but successful tool observations exist. Select the "
                                "source IDs that answer the question — an empty list "
                                "is only for guidance/clarification replies or when "
                                "every observation failed."),
                })
                continue
            selected = list(ids)
            by_id = dict(zip(source_ids, range(len(source_ids))))
            sel_outputs = [outputs[by_id[s]] for s in selected]
            sel_tools = [output_tools[by_id[s]] for s in selected]
            unselected = [s for s in source_ids if s not in selected]
            pipeline_log.log(
                f"[router] final_answer — sources {selected}"
                + (f" (trace-only: {unselected})" if unselected else ""),
                level="success")
            response, lang = _deliver(user_query, sel_outputs, language, skip_llm,
                                      trace=trace, output_tools=sel_tools,
                                      on_delta=on_answer_delta,
                                      conversational=not selected)
            trace.write("final_answer", source_ids=selected,
                        unselected_source_ids=unselected,
                        outputs=len(sel_outputs), output_chars=len(response))
            return response, lang

        # ---- tool actions ----
        if action in _TOOL_ACTIONS:
            if tool_calls >= MAX_TOOL_CALLS:
                pipeline_log.log("[router] Tool budget exhausted — forced termination",
                                 level="warning")
                response, lang = _deliver(user_query, outputs, language, skip_llm,
                                          truncated=True, trace=trace,
                                          output_tools=output_tools,
                                          on_delta=on_answer_delta)
                trace.write("tool_budget_exhausted", outputs=len(outputs),
                            output_chars=len(response))
                return response, lang

            # name provenance guard: reject names the agent invented
            args = routing.get("args") or {}
            names = args.get("players") or [] if isinstance(args, dict) else []
            invented = _invented_names(names, user_query, observations_text)
            if invented:
                pipeline_log.log(f"[router] Invented name(s) rejected: {invented}", level="warning")
                trace.add("guard_rejection", names=invented, turn=turn_no + 1)
                messages.append({"role": "assistant", "content": json.dumps(routing)})
                messages.append({
                    "role": "user",
                    "content": (f"⚠️ Rejected: {invented} appear neither in the user's query "
                                "nor in any observation. Never invent player names — use only "
                                "names the user wrote or names from tool observations. "
                                "Decide the next action."),
                })
                continue

            t_tool = time.perf_counter()
            observation = _run_tool(
                action, args,
                language=language, user_query=user_query,
            )
            sid = f"s{len(outputs) + 1}"
            trace.add("tool_call", action=action, args=args, source_id=sid,
                      latency_ms=round((time.perf_counter() - t_tool) * 1000, 1),
                      ok=not observation.startswith("⚠️"),
                      output_chars=len(observation))
            tool_calls += 1
            outputs.append(observation)
            output_tools.append(action)
            source_ids.append(sid)

            sanitized = _sanitize_observation(observation)
            observations_text += f"\n{sanitized}"
            messages.append({"role": "assistant", "content": json.dumps(routing)})
            messages.append({
                "role": "user",
                "content": f"Observation from {action} (source {sid}):\n\n{sanitized}",
            })
            continue

        # unknown action → corrective nudge, let the agent try again
        pipeline_log.log(f"[router] Unknown action '{action}' — asking to retry", level="warning")
        messages.append({
            "role": "user",
            "content": (f"Unknown action '{action}'. Valid actions: "
                        f"{', '.join(_TOOL_ACTIONS)}, final_answer, blocked, "
                        "out_of_scope."),
        })

    # turn budget exhausted without a final_answer — FORCED termination,
    # logged separately from model-initiated final_answer
    pipeline_log.log("[router] Turn budget exhausted — forced termination", level="warning")
    if outputs:
        response, lang = _deliver(user_query, outputs, language, skip_llm,
                                  truncated=True, trace=trace,
                                  output_tools=output_tools,
                                  on_delta=on_answer_delta)
        trace.write("turn_budget_exhausted", outputs=len(outputs),
                    output_chars=len(response))
        return response, lang
    trace.write("turn_budget_exhausted", outputs=0, output_chars=0)
    return _default_out_of_scope(language), language
