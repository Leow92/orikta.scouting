# tests/test_router_prompt.py
#
# Regression guard for the router orchestrator prompt — the prompt is
# a versioned artifact; these tests pin the rules that resolve known v0.5
# contradictions and the loop-mechanics contracts the runtime enforces:
#   - blocked/out_of_scope carry "message" (router.py reads
#     routing.get("message")), not args
#   - names pass through exactly as typed (single names stay single)
#   - error-recovery tool switching is the sole exception to the
#     no-unrequested-tools rule
#   - the turn/tool budget is stated so the model stops instead of looping
# Fully offline: rendering only, no LLM, no network.

from __future__ import annotations

from prompts.render import render


def _router_prompt() -> str:
    return render("router.j2")


class TestRouterV05Rules:

    def test_prompt_renders_nonempty(self):
        assert len(_router_prompt()) > 3000

    def test_guardrail_message_field_documented(self):
        """blocked/out_of_scope carry their text in "message" — the runtime
        reads routing.get("message"); the schema must document it."""
        p = _router_prompt()
        assert '"message"' in p
        assert 'null for "blocked" / "out_of_scope"' in p
        assert '"message": for "blocked" / "out_of_scope" only' in p

    def test_full_name_rule_no_longer_mandates_first_last(self):
        """v0.4/v0.5-draft said "Always return the FULL name as typed
        (first + last)" while the examples passed single names (Haaland,
        Pedri).  The rule must now accept names exactly as typed."""
        p = _router_prompt()
        assert "FULL name as typed" not in p
        assert "exactly as the user typed it" in p
        assert "never strip the first name" in p
        assert 'single name ("Haaland", "Pedri"), pass it unchanged' in p

    def test_error_recovery_precedence_defined(self):
        """Tool switching after a ⚠️ error is the ONE exception to the
        no-unrequested-tools rule — the precedence must be explicit."""
        p = _router_prompt()
        assert 'ONE exception to "never add a tool the query did not ask for"' in p
        assert "only immediately after an error observation" in p

    def test_budget_stated(self):
        """The runtime caps at MAX_TURNS=6 / MAX_TOOL_CALLS=4 with forced
        termination; the prompt must tell the model to stop, not loop."""
        p = _router_prompt()
        assert "at most 6 turns and 4 tool calls" in p
        assert "instead of looping" in p

    def test_implicit_comparison_single_call(self):
        """Implicit comparisons are ONE compare call — no re-calls, no
        follow-up analyze."""
        p = _router_prompt()
        assert "is a SINGLE compare call" in p
        assert "never re-call compare and never analyze the players afterwards" in p

    def test_error_sources_never_selected(self):
        p = _router_prompt()
        assert "NEVER select a ⚠️ error or empty observation as a source" in p

    def test_empty_source_ids_valid(self):
        p = _router_prompt()
        assert "An empty list ([]) is valid" in p

    def test_examples_consistent_with_as_typed_rule(self):
        """No example may strip or expand names relative to its query."""
        p = _router_prompt()
        # single-name examples stay single
        assert '"players":["Haaland"]' in p or '["Haaland"]' in p
        # full-name examples keep both parts
        assert '"players":["Rayan Cherki"]' in p
        assert '"players":["Kylian Mbappe","Lamine Yamal"]' in p


class TestMarketValueTool:
    """The market_value tool (Transfermarkt) must be documented for the
    orchestrator: tool block, action enum, arg count, routing guidance."""

    def test_tool_documented(self):
        p = _router_prompt()
        assert "**market_value**" in p
        assert "Transfermarkt" in p
        assert "up to 10 in ONE call" in p

    def test_action_enum_includes_market_value(self):
        p = _router_prompt()
        assert '"trend" | "market_value" | "final_answer"' in p

    def test_tool_count_updated(self):
        p = _router_prompt()
        assert "eight data tools" in p
        assert "seven data tools" not in p

    def test_routing_guidance(self):
        """Direct value questions go to market_value; full evaluation to
        analyze; two-player head-to-head stays with compare."""
        p = _router_prompt()
        assert "market value / transfer value / price" in p
        assert "For a full evaluation use analyze" in p
        assert "use compare (it already includes market values)" in p
