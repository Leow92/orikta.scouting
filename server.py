# server.py
#
# orikta.scouting web server — FastAPI app that serves the static chat UI
# and wraps the scouting pipeline as a JSON API.
#
#   POST /api/chat        SSE stream: live pipeline status, then the result
#   GET  /api/conversations  chat history (list / detail / delete)
#   POST /api/login        QA-gated login (session cookie)
#   GET  /api/health       liveness probe
#   GET  /*                static files from web/
#
# Run:  uvicorn server:app --host 127.0.0.1 --port 8000

from __future__ import annotations
import hashlib
import hmac
import html
import json
import os
import queue
import re
import secrets
import threading
import time
from pathlib import Path

import markdown as _markdown
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

load_dotenv()

from agents.router import route_query                     # noqa: E402
from ui.citations import (                                # noqa: E402
    apply_citations, metric_rows_from_tables, split_answer,
)
from ui.status import thinking_line                       # noqa: E402
from utils.rewriter import rewrite_followup               # noqa: E402
from agents import gates                                  # noqa: E402
import utils.chat_store as chat_store                     # noqa: E402
import utils.pipeline_log as pipeline_log                 # noqa: E402
import utils.telemetry as telemetry                       # noqa: E402
import utils.guardrails as guardrails                     # noqa: E402
import utils.system_metrics as system_metrics             # noqa: E402
import tools.shortlist as shortlist_store            # noqa: E402
from utils.pipeline_log import LogEntry                   # noqa: E402

# ------------------------------------------------------------------ #
# Config                                                              #
# ------------------------------------------------------------------ #
_WEB_DIR = Path(__file__).parent / "web"

QA_USER = os.getenv("QA_USER", "").strip()
QA_PASSWORD = os.getenv("QA_PASSWORD", "").strip()
# Optional guest account (demo/share access without exposing the owner
# credentials).  Guest login is only active when BOTH vars are set.
GUEST_USER = os.getenv("GUEST_USER", "").strip()
GUEST_PASSWORD = os.getenv("GUEST_PASSWORD", "").strip()
SESSION_SECRET = os.getenv("SESSION_SECRET", "").strip() or secrets.token_hex(32)
SESSION_MAX_AGE = 7 * 24 * 3600          # 7 days

# One-time migration: conversations and shortlists created before user
# isolation belong to the owner.  Idempotent — no-ops on later restarts.
_LEGACY_OWNER = QA_USER or "local"
chat_store.assign_orphans(_LEGACY_OWNER)
shortlist_store.assign_orphans(_LEGACY_OWNER)
_COOKIE = "orikta_session"


_MD = _markdown.Markdown(extensions=["tables", "fenced_code", "sane_lists"])

_PLOTLY_START = "<!--PLOTLY_START-->"
_PLOTLY_END = "<!--PLOTLY_END-->"

app = FastAPI(title="orikta.scouting", docs_url=None, redoc_url=None)


@app.middleware("http")
async def _revalidate_static(request: Request, call_next):
    """Static UI assets always revalidate (ETag → cheap 304s).  Without
    this, browsers heuristically cache app.js/style.css and serve a stale
    UI after deploys — the empty-state and citation bugs that 'won't
    go away' despite code fixes."""
    response = await call_next(request)
    if not request.url.path.startswith("/api"):
        response.headers["Cache-Control"] = "no-cache"
    return response


# ------------------------------------------------------------------ #
# Markdown helpers                                                    #
# ------------------------------------------------------------------ #
def _md_html(text: str) -> str:
    _MD.reset()
    return _MD.convert(text or "")


def _thinking_html(line: str) -> str:
    """thinking_line() returns light markdown — convert to safe HTML."""
    s = html.escape(line or "")
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"_(.+?)_", r"<i>\1</i>", s)
    return s


def _report_segments(report_md: str, metric_rows: dict | None = None) -> list[dict]:
    """Split a deliverable into renderable segments: markdown blocks and
    raw plotly HTML blocks (executed client-side).  Markdown blocks get
    their citations (`[[Metric Name]]` tokens, legacy `Metric — XXp`
    for stored history) turned into interactive pills."""
    def _md(text: str) -> str:
        return _md_html(apply_citations(text, metric_rows))

    segments: list[dict] = []
    rest = report_md or ""

    # current format: explicit plotly markers
    while _PLOTLY_START in rest and _PLOTLY_END in rest:
        pre, rest = rest.split(_PLOTLY_START, 1)
        plotly_html, rest = rest.split(_PLOTLY_END, 1)
        if pre.strip():
            segments.append({"type": "md", "html": _md(pre)})
        if plotly_html.strip():
            segments.append({"type": "plotly", "html": plotly_html.strip()})
    if rest.strip():
        segments.append({"type": "md", "html": _md(rest)})
    if segments:
        return segments

    # legacy fallback: unmarked plotly div + script
    s = report_md or ""
    start = s.find('<div id="')
    if start != -1:
        first_close = s.find("</script>", start)
        second_close = s.find("</script>", first_close + 9) if first_close != -1 else -1
        end = (second_close + 9) if second_close != -1 else (
            (first_close + 9) if first_close != -1 else -1
        )
        if end != -1:
            if s[:start].strip():
                segments.append({"type": "md", "html": _md(s[:start])})
            segments.append({"type": "plotly", "html": s[start:end]})
            if s[end:].strip():
                segments.append({"type": "md", "html": _md(s[end:])})
            return segments

    segments.append({"type": "md", "html": _md(report_md)})
    return segments


def _logs_payload(logs) -> list[dict]:
    return [
        {"elapsed": round(e.elapsed, 2), "level": e.level, "message": e.message}
        for e in logs or []
    ]


def _render_payload(content: str, logs, elapsed: float | None = None,
                    mode: str | None = None,
                    rewritten: str | None = None) -> dict:
    """Turn a pipeline deliverable into the client payload: answer with
    citation pills on top, tool outputs as segments beneath.  `logs` is a
    list of LogEntry objects (live) or stored log dicts (history reload)."""
    if logs and isinstance(logs[0], dict):
        logs = [LogEntry(elapsed=e["elapsed"], level=e["level"],
                         message=e["message"]) for e in logs]

    answer, body = split_answer(content)
    has_answer = bool(body.strip())     # separator present → answer layer ran

    # ONE citation pipeline for the whole deliverable: citations in the
    # answer and in the reports all link to table rows.
    metric_rows = metric_rows_from_tables(content)
    if has_answer:
        answer_html = _md_html(apply_citations(answer, metric_rows))
        body_segments = _report_segments(body, metric_rows)
    else:
        answer_html = None
        body_segments = _report_segments(content, metric_rows)

    return {
        "content": content,                 # raw markdown — kept by the
                                            # client for follow-up rewrites
        "answer_html": answer_html,
        "body_segments": body_segments,
        "logs": _logs_payload(logs),
        "elapsed": round(elapsed, 1) if elapsed else None,
        "mode": mode,
        "rewritten": rewritten,
    }


# ------------------------------------------------------------------ #
# Auth — HMAC-signed session cookie                                   #
# ------------------------------------------------------------------ #
def _sign(payload: str) -> str:
    return hmac.new(SESSION_SECRET.encode(), payload.encode(), hashlib.sha256).hexdigest()


def _make_token(user: str) -> str:
    exp = int(time.time()) + SESSION_MAX_AGE
    payload = f"{user}:{exp}"
    return f"{payload}:{_sign(payload)}"


def _token_valid(token: str | None) -> str | None:
    if not token:
        return None
    try:
        user, exp, sig = token.rsplit(":", 2)
        payload = f"{user}:{exp}"
        if not hmac.compare_digest(sig, _sign(payload)):
            return None
        if int(exp) < time.time():
            return None
        return user
    except (ValueError, TypeError):
        return None


def _auth_enabled() -> bool:
    return bool(QA_USER and QA_PASSWORD)


async def require_auth(request: Request) -> str:
    if not _auth_enabled():
        return "local"
    user = _token_valid(request.cookies.get(_COOKIE))
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return user


# Rewrite-skip gate: disabled by default (see chat endpoint rationale).
_REWRITE_SKIP_ENABLED = os.getenv("ORIKTA_REWRITE_SKIP_GATE", "0") == "1"


def _client_ip(request: Request) -> str:
    """Real client IP — first X-Forwarded-For hop behind nginx."""
    fwd = request.headers.get("x-forwarded-for", "")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _optional_user(request: Request) -> str | None:
    """Session user or None — the anonymous trial path relies on this."""
    if not _auth_enabled():
        return "local"
    return _token_valid(request.cookies.get(_COOKIE))


# Pure conversational filler (greetings, thanks) — every word must be in
# the lexicon; anything else is a real query and enters the pipeline.
_FILLER_WORDS = {
    "ok", "okay", "merci", "thanks", "thank", "you", "thx", "cool", "super",
    "parfait", "perfect", "great", "nice", "awesome", "top", "genial",
    "génial", "hello", "hi", "hey", "salut", "bonjour", "bonsoir", "yo",
    "got", "it", "understood", "compris", "bien", "noted", "good", "bye",
    "au revoir", "ciao",
}


def _is_pure_filler(message: str) -> bool:
    words = [w for w in re.split(r"[\s,.!?;:]+", (message or "").lower()) if w]
    return bool(words) and len(words) <= 5 and all(w in _FILLER_WORDS for w in words)


def _filler_reply(message: str) -> str:
    q = (message or "").lower()
    fr = any(s in q for s in ("merci", "salut", "bonjour", "bonsoir", "cool",
                              "super", "parfait", "génial", "genial", "compris"))
    if fr:
        return ("Avec plaisir ! Posez-moi une question sur un joueur — "
                "analyse, comparaison, découverte, tendance.")
    return ("You're welcome! Ask me anything about players — analyze, "
            "compare, discover, trends.")


# ------------------------------------------------------------------ #
# API                                                                 #
# ------------------------------------------------------------------ #
class LoginBody(BaseModel):
    user: str
    password: str


class ChatBody(BaseModel):
    message: str
    history: list[dict] = []
    fast_preview: bool = False
    conversation_id: int | None = None


def _secure_cookie(request: Request) -> bool:
    """Secure cookies only when the connection is actually HTTPS (directly
    or behind a reverse proxy) — keeps local http testing working."""
    proto = request.headers.get("x-forwarded-proto", request.url.scheme)
    return proto == "https"


def _check_credentials(user: str, password: str) -> str | None:
    """Return the canonical username for a matching credential pair,
    None otherwise.  Constant-time comparisons on both fields."""
    if not (user and password):
        return None
    if GUEST_USER and GUEST_PASSWORD \
            and hmac.compare_digest(user, GUEST_USER) \
            and hmac.compare_digest(password, GUEST_PASSWORD):
        return GUEST_USER
    if hmac.compare_digest(user, QA_USER) \
            and hmac.compare_digest(password, QA_PASSWORD):
        return QA_USER
    return None


@app.post("/api/login")
def login(body: LoginBody, request: Request, response: Response):
    secure = _secure_cookie(request)
    if not _auth_enabled():
        response.set_cookie(_COOKIE, _make_token(body.user or "local"),
                            max_age=SESSION_MAX_AGE, httponly=True,
                            samesite="lax", secure=secure)
        return {"ok": True, "user": body.user or "local"}
    canonical = _check_credentials(body.user, body.password)
    if canonical is None:
        guardrails.logger.warning("[auth] failed login user=%r ip=%s",
                                  body.user, _client_ip(request))
        raise HTTPException(status_code=401, detail="Invalid credentials")
    response.set_cookie(_COOKIE, _make_token(canonical), max_age=SESSION_MAX_AGE,
                        httponly=True, samesite="lax", secure=secure)
    return {"ok": True, "user": canonical}


@app.get("/api/auth/check")
def auth_check(user: str = Depends(require_auth)):
    return {"ok": True, "user": user, "auth_enabled": _auth_enabled(),
            "is_owner": (not _auth_enabled()) or user == QA_USER}


@app.post("/api/logout")
def logout(response: Response):
    response.delete_cookie(_COOKIE)
    return {"ok": True}


@app.get("/api/conversations")
def conversations(user: str = Depends(require_auth)):
    return {"conversations": chat_store.list_conversations(user)}


@app.get("/api/conversations/{conversation_id}")
def conversation(conversation_id: int, user: str = Depends(require_auth)):
    conv = chat_store.get_conversation(conversation_id, user)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    out = []
    for m in conv["messages"]:
        if m["role"] == "assistant":
            out.append({"role": "assistant",
                        **_render_payload(m["content"], m["logs"],
                                          m["elapsed"], m["mode"])})
        else:
            out.append({"role": "user", "content": m["content"]})
    return {"id": conv["id"], "title": conv["title"], "messages": out}


@app.delete("/api/conversations/{conversation_id}")
def delete_conversation(conversation_id: int, user: str = Depends(require_auth)):
    if not chat_store.delete_conversation(conversation_id, user):
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"ok": True}


@app.get("/api/health")
def health():
    return {"ok": True}


class AccessRequestBody(BaseModel):
    name: str
    email: str
    message: str = ""


@app.post("/api/access-request")
def access_request(body: AccessRequestBody, request: Request):
    """Visitor wants an account — queued for the owner (admin dashboard)."""
    ip = _client_ip(request)
    if not guardrails.allow_burst(f"access:{ip}", limit=5, window=3600):
        guardrails.logger.warning("[guard] 429 access-request spam ip=%s", ip)
        raise HTTPException(status_code=429, detail="Too many requests")
    error = guardrails.valid_access_request(body.name, body.email,
                                            body.message)
    if error:
        raise HTTPException(status_code=422, detail=error)
    rid = guardrails.record_access_request(body.name, body.email,
                                            body.message, ip)
    if rid is None:
        raise HTTPException(status_code=500, detail="Could not store request")
    return {"ok": True, "id": rid}


@app.get("/api/admin/access-requests")
def admin_access_requests(user: str = Depends(require_auth)):
    """Access-request queue. OWNER-ONLY."""
    if _auth_enabled() and user != QA_USER:
        raise HTTPException(status_code=403, detail="Owner account required")
    return {"requests": guardrails.list_access_requests()}


@app.delete("/api/admin/access-requests/{request_id}")
def admin_delete_access_request(request_id: int,
                                user: str = Depends(require_auth)):
    if _auth_enabled() and user != QA_USER:
        raise HTTPException(status_code=403, detail="Owner account required")
    if not guardrails.delete_access_request(request_id):
        raise HTTPException(status_code=404, detail="Request not found")
    return {"ok": True}


@app.get("/api/admin/telemetry")
def admin_telemetry(days: int = 7, user: str = Depends(require_auth)):
    """Usage aggregates for the owner dashboard. OWNER-ONLY — guests get 403."""
    if _auth_enabled() and user != QA_USER:
        raise HTTPException(status_code=403, detail="Owner account required")
    return telemetry.aggregates(days)


@app.get("/api/admin/system")
def admin_system(user: str = Depends(require_auth)):
    """Server health snapshot (memory, CPU, disk, uptime). OWNER-ONLY."""
    if _auth_enabled() and user != QA_USER:
        raise HTTPException(status_code=403, detail="Owner account required")
    return system_metrics.snapshot()


@app.get("/api/about/stats")
def about_stats():
    """Public, non-sensitive aggregates for the /about page.
    No auth: counts and latency only — no users, no texts, no tokens."""
    return telemetry.public_stats()


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event)}\n\n"


@app.post("/api/chat")
def chat(body: ChatBody, request: Request,
         user: str | None = Depends(_optional_user)):
    """Run the scouting pipeline, streaming live progress over SSE.

    Unauthenticated visitors get the anonymous trial: ANON_DAILY_LIMIT
    queries/day per IP, ephemeral (no conversation is stored)."""
    message = (body.message or "").strip()
    if not message:
        raise HTTPException(status_code=400, detail="Empty message")

    # ---- conversation ownership: a foreign conversation_id must 404
    # BEFORE any write — never a cross-user write (review item 2) ----
    if user and body.conversation_id is not None:
        if not chat_store.owns_conversation(body.conversation_id, user):
            raise HTTPException(status_code=404, detail="Conversation not found")

    # ---- deterministic guardrails — cheapest checks first ----
    ok, n = guardrails.check_length(message)
    if not ok:
        guardrails.logger.warning("[guard] 413 length=%d ip=%s", n,
                                  _client_ip(request))
        raise HTTPException(
            status_code=413,
            detail=f"Message too long ({n} chars; max "
                   f"{guardrails.MAX_MESSAGE_CHARS})")
    ip = _client_ip(request)
    identity = user or f"ip:{ip}"
    if not guardrails.allow_burst(identity):
        guardrails.logger.warning("[guard] 429 burst identity=%s", identity)
        raise HTTPException(status_code=429, detail="Too many requests")
    if user is None:
        if not guardrails.consume_anon(ip):
            guardrails.logger.warning("[guard] 429 trial-exhausted ip=%s", ip)
            raise HTTPException(
                status_code=429,
                detail="Trial exhausted — log in or request access")

    def stream():
        q: queue.Queue = queue.Queue()

        def on_log(entries):
            q.put(("progress", entries))

        pipeline_log.reset()
        pipeline_log.set_ui_callback(on_log)

        def worker():
            telemetry.set_current_user(user or "anon")
            t_start = time.time()
            gates_fired: list[str] = []
            # conversation bookkeeping — create on first message.
            # Anonymous trial chats are ephemeral: nothing is stored.
            conv_id = body.conversation_id if user else None
            if user:
                if conv_id is None:
                    conv_id = chat_store.create_conversation(message, user)
                chat_store.add_message(conv_id, "user", message)
            try:
                # ---- pure filler (greetings, thanks): canned reply, no pipeline ----
                if _is_pure_filler(message):
                    pipeline_log.log("[filler] conversational filler — canned reply")
                    t0 = time.time()
                    response_md = _filler_reply(message)
                    payload = _render_payload(
                        response_md, pipeline_log.get_logs(),
                        time.time() - t0, "full", None,
                    )
                    if user:
                        chat_store.add_message(
                            conv_id, "assistant", response_md,
                            elapsed=payload["elapsed"], mode=payload["mode"],
                            logs=payload["logs"],
                        )
                    payload["type"] = "result"
                    payload["conversation_id"] = conv_id
                    telemetry.record_query(
                        message, gates_fired="", exit_reason="filler",
                        total_latency_ms=(time.time() - t_start) * 1000)
                    q.put(("result", payload))
                    return

                # ---- follow-ups: resolve references into a standalone question ----
                # Follow-ups ALWAYS go through the rewriter. The rewrite_skip
                # gate is DISABLED (default): its only value was saving ~0.5s
                # on standalone follow-ups, but a false positive (a pronoun
                # like "compare le avec Isak" scored as standalone) leaves
                # the reference unresolved and breaks the answer — a
                # correctness cost far above the latency saving. The
                # rewriter itself already returns standalone queries
                # unchanged (rewriter_v0.2), so always rewriting is safe.
                # Re-enable with ORIKTA_REWRITE_SKIP_GATE=1.
                query = message
                if body.history:
                    if _REWRITE_SKIP_ENABLED:
                        rw = gates.check_rewrite(message)
                        if rw.fires:
                            gates_fired.append("rewrite_skip")
                            pipeline_log.log(
                                f"[gates] rewrite_skip FIRED (score={rw.score:.3f}) — "
                                "standalone follow-up, rewriter skipped", level="success")
                        else:
                            query = rewrite_followup(message, body.history)
                    else:
                        query = rewrite_followup(message, body.history)
                rewritten = None
                if query != message:
                    rewritten = query
                    pipeline_log.log(f"[rewriter] Standalone: {query}", level="success")

                # ---- pre-pipeline gate: out-of-scope (cfar-calibrated) ----
                # Runs on the RESOLVED query: raw follow-up fragments are
                # ambiguous as standalone text, after rewriting they are not.
                scope = gates.check_scope(query)
                if scope.fires:
                    gates_fired.append("out_of_scope")
                    pipeline_log.log(
                        f"[gates] out_of_scope FIRED (score={scope.score:.3f}) — "
                        "blocking before the pipeline", level="success")
                    t0 = time.time()
                    response_md = gates.blocked_message(query)
                    payload = _render_payload(
                        response_md, pipeline_log.get_logs(),
                        time.time() - t0, "full", rewritten,
                    )
                    if user:
                        chat_store.add_message(
                            conv_id, "assistant", response_md,
                            elapsed=payload["elapsed"], mode=payload["mode"],
                            logs=payload["logs"],
                        )
                    payload["type"] = "result"
                    payload["conversation_id"] = conv_id
                    telemetry.record_query(
                        query, gates_fired=",".join(gates_fired),
                        exit_reason="blocked",
                        total_latency_ms=(time.time() - t_start) * 1000)
                    q.put(("result", payload))
                    return
                t0 = time.time()
                response_md, _lang = route_query(
                    query, skip_llm=body.fast_preview,
                    on_answer_delta=lambda d: q.put(("answer_delta", d)),
                )
                payload = _render_payload(
                    response_md, pipeline_log.get_logs(),
                    time.time() - t0,
                    "fast" if body.fast_preview else "full", rewritten,
                )
                if user:
                    chat_store.add_message(
                        conv_id, "assistant", response_md,
                        elapsed=payload["elapsed"], mode=payload["mode"],
                        logs=payload["logs"],
                    )
                payload["type"] = "result"
                payload["conversation_id"] = conv_id
                telemetry.record_query(
                    query, gates_fired=",".join(gates_fired),
                    exit_reason="done",
                    total_latency_ms=(time.time() - t_start) * 1000)
                q.put(("result", payload))
            except Exception as e:  # noqa: BLE001 — surface any pipeline crash
                err = f"⚠️ Error: {e}"
                if user:
                    chat_store.add_message(conv_id, "assistant", err)
                telemetry.record_query(
                    query, gates_fired=",".join(gates_fired),
                    exit_reason="error",
                    total_latency_ms=(time.time() - t_start) * 1000)
                q.put(("error", {"message": err, "conversation_id": conv_id}))
            finally:
                q.put(None)

        threading.Thread(target=worker, daemon=True).start()

        while True:
            item = q.get()
            if item is None:
                pipeline_log.set_ui_callback(None)
                break
            kind, data = item
            if kind == "progress":
                yield _sse({
                    "type": "progress",
                    "thinking": _thinking_html(thinking_line(data)),
                    "logs": _logs_payload(data),
                })
            elif kind == "answer_delta":
                yield _sse({"type": "answer_delta", "text": data})
            elif kind == "result":
                yield _sse(data)
            elif kind == "error":
                yield _sse(data)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # nginx: stream, don't buffer
        },
    )


# ------------------------------------------------------------------ #
# Static UI (mounted last — API routes take precedence)               #
# ------------------------------------------------------------------ #
app.mount("/", StaticFiles(directory=str(_WEB_DIR), html=True), name="web")
