import time
import streamlit as st
from agents.router import route_query
from tools.shortlist import get_all_shortlists
from ui.branding import footer_brand
from ui.citations import split_answer, has_citations, answer_pills, extract_sources
from ui.status import thinking_line as _thinking_line
from ui.themes import get_theme_css
from utils.rewriter import rewrite_followup
import utils.pipeline_log as pipeline_log

_LEVEL_ICON = {
    "info":    "ℹ️",
    "success": "✅",
    "warning": "⚠️",
    "error":   "❌",
}

# -------- Page config & theme --------
st.set_page_config(
    page_title="orikta.scouting — Scouting Chat",
    page_icon=None,
    layout="wide",
)

st.markdown("""
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
<style>
small.st-emotion-cache-1gulkj5, [data-testid="InputInstructions"] { display: none !important; }
</style>
""", unsafe_allow_html=True)
st.markdown(get_theme_css(), unsafe_allow_html=True)

# -------- Sidebar: Options --------
with st.sidebar:
    fast_preview = st.toggle(
        "Fast preview (skip LLM)",
        value=st.session_state.get("_orikta_fast_preview", False),
        help="Skip LLM analysis for speed.",
    )
    verbose = st.toggle("Verbose logs", value=st.session_state.get("_orikta_verbose", False))

    st.markdown("---")
    new_chat = st.button("New chat")

# -------- Session State: conversation --------
# messages = [{"role": "user"|"assistant", "content": str, ...meta}]
# Migrate the legacy single-report history into a conversation on first load.
if "messages" not in st.session_state:
    msgs = []
    for h in reversed(st.session_state.get("history", [])):
        msgs.append({"role": "user", "content": h.get("prompt", "")})
        msgs.append({
            "role": "assistant", "content": h.get("response", ""),
            "elapsed": h.get("elapsed"), "skip_llm": h.get("skip_llm"),
            "logs": h.get("logs", []),
        })
    st.session_state.messages = msgs

if new_chat:
    st.session_state.messages = []
    st.session_state.pop("history", None)   # legacy key
    st.rerun()

# -------- Header --------
st.markdown("# orikta.scouting")
st.caption("Tactical scouting, analyse or compare any player(s).")

# -------- Report rendering helpers --------
def display_report(report_md: str):
    START = "<!--PLOTLY_START-->"
    END = "<!--PLOTLY_END-->"
    if START in report_md and END in report_md:
        pre, rest = report_md.split(START, 1)
        plotly_html, post = rest.split(END, 1)

        if pre.strip():
            st.markdown(pre, unsafe_allow_html=True)
        st.components.v1.html(plotly_html, height=520, scrolling=False)
        if post.strip():
            st.markdown(post, unsafe_allow_html=True)
        return

    s = report_md
    start = s.find('<div id="')
    if start != -1:
        first_close = s.find('</script>', start)
        second_close = s.find('</script>', first_close + 9) if first_close != -1 else -1
        end = (second_close + 9) if second_close != -1 else (first_close + 9 if first_close != -1 else -1)
        if end != -1:
            st.markdown(s[:start], unsafe_allow_html=True)
            st.components.v1.html(s[start:end], height=520, scrolling=False)
            st.markdown(s[end:], unsafe_allow_html=True)
            return

    st.markdown(report_md, unsafe_allow_html=True)

def _logs_code(logs) -> str:
    return "\n".join(
        f"[+{e.elapsed:>6.2f}s] {_LEVEL_ICON.get(e.level, 'ℹ️')}  {e.message}"
        for e in logs
    )

# -------- Citations: pills in the answer, hover tooltip = the source --------
def display_answer_and_report(content: str, msg_key: str, logs):
    """Render the deliverable: answer with citation pills on top (hover a
    pill to see the source excerpt), tool outputs beneath.  Falls back to
    a plain report when there is no synthesized answer or no markers."""
    answer, body = split_answer(content)
    if has_citations(answer):
        sources = extract_sources(body, logs)
        st.markdown(answer_pills(answer, sources), unsafe_allow_html=True)
        if body.strip():
            display_report(body)
        return
    display_report(content)


# -------- Assistant message (rendered from state on every rerun) --------
def _render_assistant(msg: dict, key: str):
    with st.chat_message("assistant", ):
        display_answer_and_report(msg["content"], key, msg.get("logs"))
        mode = "Fast" if msg.get("skip_llm") else "Full"
        if msg.get("elapsed"):
            st.caption(f"{msg['elapsed']:.1f}s · {mode}")
        logs = msg.get("logs") or []
        if logs:
            with st.expander("Pipeline logs", expanded=False):
                st.code(_logs_code(logs), language=None)

# -------- Conversation --------
import html as _html

def _render_user(content: str):
    """User question — right-aligned bubble, no avatar (generic chat layout)."""
    st.markdown(
        '<div class="orikta-user-row"><span class="orikta-user-bubble">'
        + _html.escape(content).replace("\n", "<br>")
        + "</span></div>",
        unsafe_allow_html=True,
    )

for i, msg in enumerate(st.session_state.messages):
    if msg["role"] == "user":
        _render_user(msg["content"])
    else:
        _render_assistant(msg, key=f"m{i}")

# -------- Chat input (pinned to the bottom by Streamlit) --------
prompt = st.chat_input("Ask anything — e.g. Is Bellingham good for a CL side?")
_pending = st.session_state.pop("_pending_prompt", None)
if _pending:
    prompt = _pending

# -------- Empty state: greeting + suggestion chips --------
SUGGESTIONS = [
    "Désiré Doué est blessé, qui peut le remplacer en Ligue 1 ?",
    "Compare Mbappe et Yamal, qui fait une meilleure saison ?",
    "Trouve les 5 meilleurs defenseurs centraux de Premier League",
    "Qui sont les 10 meilleurs buteurs des 5 grands championnats ?",
]

if not st.session_state.messages and not prompt:
    st.markdown("### Ask anything about players")
    st.caption("Analysis • Comparisons • Discovery • Trends • Shortlists — grounded in live data.")
    cols = st.columns(3)
    for i, s in enumerate(SUGGESTIONS):
        if cols[i % 3].button(s, key=f"sugg_{i}", use_container_width=True):
            st.session_state["_pending_prompt"] = s

# Footer inside the bottom block — renders BELOW the pinned chat bar
# (st.chat_input enqueues itself into the bottom container; st._bottom is
# private API, so fall back to the main flow if it ever disappears).
try:
    with st._bottom:
        footer_brand()
except AttributeError:
    footer_brand()

# -------- Generation --------
def _push_live_logs(thinking_slot, log_slot, entries):
    thinking_slot.markdown(_thinking_line(entries))
    log_slot.code(_logs_code(entries), language=None)

if prompt:
    st.session_state["_scroll_to_bottom"] = True

    # history BEFORE this question — used to resolve follow-up references
    prior_history = list(st.session_state.messages)

    # user message — live now, persisted for future reruns
    _render_user(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant", ):
        response, elapsed = None, 0.0
        with st.status("Building report…", expanded=True) as status:
            # live progress only — the answer itself renders BELOW the status,
            # directly in the chat; logs stay collapsed inside the status
            _thinking_slot = st.empty()
            _thinking_slot.markdown("**Orikta** — starting…")
            with st.expander("Pipeline logs", expanded=verbose):
                _log_slot = st.empty()
            t0 = time.time()
            pipeline_log.reset()
            pipeline_log.set_ui_callback(lambda entries: _push_live_logs(_thinking_slot, _log_slot, entries))
            try:
                # follow-ups: resolve "the first one"/"him" into a standalone
                # question for the stateless router; the chat keeps the
                # original wording
                query_for_router = rewrite_followup(prompt, prior_history)
                if query_for_router != prompt:
                    pipeline_log.log(f"[rewriter] Standalone: {query_for_router}", level="success")
                response, _ = route_query(query_for_router, skip_llm=fast_preview)
                elapsed = time.time() - t0
                pipeline_log.set_ui_callback(None)
                _thinking_slot.markdown(f"**Done** — report ready in {elapsed:.1f}s")
                status.update(
                    label=f"Report ready — {elapsed:.1f}s",
                    state="complete", expanded=verbose,
                )
            except Exception as e:
                pipeline_log.set_ui_callback(None)
                _thinking_slot.markdown("**Failed** — see the logs below")
                status.update(label="Generation failed", state="error", expanded=True)
                response = f"⚠️ Error: {e}"
                st.session_state.messages.append({
                    "role": "assistant", "content": response,
                    "logs": pipeline_log.get_logs(),
                })

        # the answer — rendered directly in the chat, never inside the dropdown
        display_answer_and_report(response, "live", pipeline_log.get_logs())
        if elapsed:
            st.caption(f"{elapsed:.1f}s · {'Fast' if fast_preview else 'Full'}")
        if not str(response).startswith("⚠️"):
            st.session_state.messages.append({
                "role": "assistant", "content": response,
                "elapsed": elapsed, "skip_llm": fast_preview,
                "logs": pipeline_log.get_logs(),
            })

# -------- Auto-scroll on new message (Claude-style: only when a message arrives) --------
if st.session_state.pop("_scroll_to_bottom", False):
    st.components.v1.html("""
    <script>
    (function() {
        var par = window.parent;
        var el = par.document.querySelector('[data-testid="stAppViewContainer"]')
              || par.document.querySelector('section.main');
        if (el) el.scrollTop = el.scrollHeight;
    })();
    </script>
    """, height=0)

# -------- Typewriter placeholder animation --------
# st.markdown does not execute <script> tags (inserted via innerHTML).
# st.components.v1.html() runs in a real iframe; window.parent gives us the
# Streamlit page DOM where the chat input lives.
st.components.v1.html("""
<script>
(function() {
    var par = window.parent;
    if (par._oriktaTyper) return;
    par._oriktaTyper = true;

    var Q = [
        "Is Mbappe better as a number 9 or as a left winger?",
        "Who fits a transition play style better — Bellingham or Vinícius Jr.?",
        "Is Bellingham better as a box-to-box or a deep-lying playmaker?",
        "Who would thrive more in a crossing-heavy system — Saka or Salah?",
        "Can Pedri adapt to a high-press system?",
        "Should we sign Haaland or Mbappé for a possession-based side?",
        "Is Yamal ready to lead the line at a Champions League club?",
        "Who fits a low-block counter-attack better — Osimhen or Lukaku?",
        "Is Tchouaméni better suited as a pivot or a box-to-box midfielder?",
        "Find the best U21 left-backs in Ligue 1",
        "Compare Pedri vs Bellingham for a 4-3-3 pressing system",
        "Which striker profiles best for a false 9 role?",
        "Is Vinicius Jr. better suited for counter-attack or possession play?",
    ];

    var qi = 0, ci = 0, del = false, inp = null;

    function find() {
        return par.document.querySelector('[data-testid="stChatInput"] textarea');
    }

    function tick() {
        if (!inp || !inp.isConnected) inp = find();
        if (!inp) { setTimeout(tick, 400); return; }

        if (par.document.activeElement === inp || inp.value) {
            setTimeout(tick, 400);
            return;
        }

        var q = Q[qi];
        if (!del) {
            if (ci < q.length) {
                inp.placeholder = q.slice(0, ++ci);
                setTimeout(tick, 52 + Math.random() * 36);
            } else {
                setTimeout(function() { del = true; tick(); }, 2200);
            }
        } else {
            if (ci > 0) {
                inp.placeholder = q.slice(0, --ci);
                setTimeout(tick, 26 + Math.random() * 18);
            } else {
                del = false;
                qi = (qi + 1) % Q.length;
                setTimeout(tick, 450);
            }
        }
    }

    setTimeout(tick, 900);
})();
</script>
""", height=0)

# -------- Sidebar: Shortlists (read-only view of saved players) --------
with st.sidebar:
    st.markdown("### Shortlists")
    saved_lists = get_all_shortlists()
    if saved_lists:
        for list_name, players in saved_lists.items():
            with st.expander(f"{list_name} ({len(players)})"):
                st.markdown("\n".join(f"{i}. **{p}**" for i, p in enumerate(players, 1)))
    else:
        st.caption("No saved players yet — try \"save the top 3 to my shortlist\".")
