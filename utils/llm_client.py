# utils/llm_client.py
#
# Centralized LLM client. Supports Groq and Mistral as providers.
# Provider is selected by the LLM_PROVIDER env var ("groq" or "mistral").
# Models are overridable via env vars — see constants below.

from __future__ import annotations
import os
import time
from dotenv import load_dotenv
from requests.exceptions import ReadTimeout
from prompts.lang import lang_constraint as _lang_block
import utils.pipeline_log as pipeline_log
import utils.telemetry as telemetry

load_dotenv()

# ------------------------------------------------------------------ #
# Provider & model config (all overridable via .env)                  #
# ------------------------------------------------------------------ #
LLM_PROVIDER = "mistral"  # "groq" | "mistral"

GROQ_NARRATIVE_MODEL = os.getenv("GROQ_NARRATIVE_MODEL", "openai/gpt-oss-120b")
GROQ_ROUTER_MODEL    = os.getenv("GROQ_ROUTER_MODEL",    "llama-3.3-70b-versatile")

# Narrative: mistral-5-0-flash over mistral-small-2603 — benchmarked on the
# citation-grammar contract ([[Player]] / [[Metric]] tokens render the
# numbers; the model never writes them).  small-2603 hand-writes amounts
# (9 raw "€xxM" per answer on the top-10+values shape) and wraps numbers
# in tokens ("[[€75M]]", "[[99p]]") — hallucinated values were a
# production false positive.  flash: 0 violations in both query shapes,
# richer metric citations, same total latency (~8-10s; first token lands
# later — reasoning runs before the stream).  Overridable via .env.
MISTRAL_NARRATIVE_MODEL = os.getenv("MISTRAL_NARRATIVE_MODEL", "mistral-5-0-flash")
MISTRAL_ROUTER_MODEL    = os.getenv("MISTRAL_ROUTER_MODEL",    "mistral-5-nano")

# Resolved models (used for logging)
ACTIVE_ROUTER_MODEL = (
    MISTRAL_ROUTER_MODEL if LLM_PROVIDER == "mistral" else GROQ_ROUTER_MODEL
)
ACTIVE_NARRATIVE_MODEL = (
    MISTRAL_NARRATIVE_MODEL if LLM_PROVIDER == "mistral" else GROQ_NARRATIVE_MODEL
)

# ------------------------------------------------------------------ #
# Lazy client init                                                     #
# ------------------------------------------------------------------ #
_groq_instance    = None
_mistral_instance = None


def _groq_client():
    global _groq_instance
    if _groq_instance is None:
        from groq import Groq
        _groq_instance = Groq(api_key=os.getenv("GROQ_API_KEY"))
    return _groq_instance


def _mistral_client():
    global _mistral_instance
    if _mistral_instance is None:
        from mistralai.client import Mistral
        _mistral_instance = Mistral(api_key=os.getenv("MISTRAL_API_KEY"))
    return _mistral_instance


# ------------------------------------------------------------------ #
# Mistral 5-series helpers                                             #
# ------------------------------------------------------------------ #
def _extract_text(content) -> str:
    """Mistral 5-series responses return a list of chunks (ThinkChunk for
    reasoning + TextChunk for content); older models return plain strings."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            getattr(c, "text", "") or ""
            for c in content
            if not hasattr(c, "thinking")   # skip ThinkChunk reasoning
        )
    return str(content)


def _is_reasoning_model(model: str) -> bool:
    """Mistral 5-series reasoning models: temperature is API-rejected and
    replaced by reasoning_effort."""
    return bool(model) and model.startswith("mistral-5")


def _usage_of(obj) -> tuple[int | None, int | None]:
    """Defensive (prompt, completion) token extraction from any provider
    response object or usage object. Never raises."""
    try:
        u = getattr(obj, "usage", None) or obj
        pt = getattr(u, "prompt_tokens", None)
        ct = getattr(u, "completion_tokens", None)
        if pt is None and isinstance(u, dict):
            pt, ct = u.get("prompt_tokens"), u.get("completion_tokens")
        return (int(pt) if pt is not None else None,
                int(ct) if ct is not None else None)
    except Exception:
        return None, None


def _record_call(kind: str, model: str, obj, latency_ms: float) -> None:
    """Telemetry hook — best effort, never raises."""
    pt, ct = _usage_of(obj)
    telemetry.record_llm_call(kind, model, pt, ct, latency_ms)


# ------------------------------------------------------------------ #
# Provider implementations — narrative                                 #
# ------------------------------------------------------------------ #
def _chat_groq(user_content: str, language: str, model: str,
               temperature: float = 0.6, kind: str = "narrative",
               json_mode: bool = False) -> str:
    try:
        fmt = {"type": "json_object"} if json_mode else None
        stream = _groq_client().chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _lang_block(language)},
                {"role": "user",   "content": user_content},
            ],
            temperature=temperature,
            max_tokens=7000,
            stream=True,
            **({"response_format": fmt} if fmt else {}),
        )
        chunks = []
        event_count = 0
        stream_usage = None
        t0 = time.perf_counter()
        for event in stream:
            event_count += 1
            if event.choices and event.choices[0].delta and event.choices[0].delta.content:
                chunks.append(event.choices[0].delta.content)
            u = getattr(event, "x_groq", None)
            if u is not None and getattr(u, "usage", None):
                stream_usage = u.usage

        result = "".join(chunks).strip()
        _record_call(kind, model, stream_usage,
                     (time.perf_counter() - t0) * 1000)
        if not result:
            # Reasoning models emit tokens in delta.reasoning_content during thinking
            # and may produce no delta.content — retry without streaming.
            resp = _groq_client().chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": _lang_block(language)},
                    {"role": "user",   "content": user_content},
                ],
                temperature=temperature,
                max_tokens=1500,
                stream=False,
                **({"response_format": fmt} if fmt else {}),
            )
            result = (resp.choices[0].message.content or "").strip()

        if not result:
            return f"⚠️ LLM returned empty response ({event_count} stream events, model={model})"
        return result

    except ReadTimeout:
        return _chat_groq(user_content, language, model)
    except Exception as e:
        return f"⚠️ Groq request failed: {e}"


def _chat_mistral(user_content: str, language: str, model: str,
                  temperature: float = 0.6, kind: str = "narrative",
                  json_mode: bool = False) -> str:
    try:
        kwargs: dict = dict(
            model=model,
            messages=[
                {"role": "system", "content": _lang_block(language)},
                {"role": "user",   "content": user_content},
            ],
            max_tokens=1500,
        )
        if _is_reasoning_model(model):
            # 5-series: temperature is API-rejected; reasoning tokens share
            # the completion budget.  Flash thinks for 3-4k tokens before
            # writing, so the budget must cover reasoning + report.
            kwargs["reasoning_effort"] = "low"
            kwargs["max_tokens"] = 8000
        else:
            kwargs["temperature"] = temperature
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        t0 = time.perf_counter()
        resp = _mistral_client().chat.complete(**kwargs)
        _record_call(kind, model, resp, (time.perf_counter() - t0) * 1000)
        result = _extract_text(resp.choices[0].message.content).strip()
        if not result:
            return f"⚠️ Mistral returned empty response (model={model})"
        return result
    except Exception as e:
        return f"⚠️ Mistral request failed: {e}"


# ------------------------------------------------------------------ #
# Provider implementations — JSON routing                              #
# ------------------------------------------------------------------ #
def _route_groq(messages: list, max_tokens: int = 256) -> str:
    t0 = time.perf_counter()
    resp = _groq_client().chat.completions.create(
        model=GROQ_ROUTER_MODEL,
        messages=messages,
        response_format={"type": "json_object"},
        temperature=0,
        max_tokens=max_tokens,
    )
    _record_call("router", GROQ_ROUTER_MODEL, resp,
                 (time.perf_counter() - t0) * 1000)
    return (resp.choices[0].message.content or "{}").strip()


def _route_mistral(messages: list, max_tokens: int = 256) -> str:
    kwargs: dict = dict(
        model=MISTRAL_ROUTER_MODEL,
        messages=messages,
        response_format={"type": "json_object"},
        max_tokens=max_tokens,
    )
    if _is_reasoning_model(MISTRAL_ROUTER_MODEL):
        kwargs["reasoning_effort"] = os.getenv(
            "ORIKTA_ROUTER_REASONING_EFFORT", "low")
        # Reasoning tokens share the completion budget — a small cap gets
        # consumed entirely by thinking, leaving no room for the JSON itself
        # (observed: empty responses on later turns with two observations in
        # context → "Malformed JSON twice" → forced termination).  Complex
        # multi-constraint queries (recommendations with named candidates,
        # two observations in context) can think past 4000 tokens and get
        # truncated mid-JSON; 8000 covers the worst observed thinking while
        # staying a ceiling, not a target — billed only when used.
        kwargs["max_tokens"] = max(max_tokens, 8000)
    else:
        kwargs["temperature"] = 0
    t0 = time.perf_counter()
    resp = _mistral_client().chat.complete(**kwargs)
    _record_call("router", MISTRAL_ROUTER_MODEL, resp,
                 (time.perf_counter() - t0) * 1000)
    # Empty output must NOT be masked as "{}" — let json.loads fail upstream
    # so the orchestrator's corrective-retry path handles it.
    return _extract_text(resp.choices[0].message.content).strip()


# ------------------------------------------------------------------ #
# Public API                                                           #
# ------------------------------------------------------------------ #
def _chat_mistral_stream(user_content: str, language: str, model: str,
                         temperature: float = 0.6, kind: str = "narrative"):
    """Mistral narrative call as a generator of text deltas."""
    kwargs: dict = dict(
        model=model,
        messages=[
            {"role": "system", "content": _lang_block(language)},
            {"role": "user",   "content": user_content},
        ],
        max_tokens=1500,
    )
    if _is_reasoning_model(model):
        kwargs["reasoning_effort"] = "low"
        kwargs["max_tokens"] = 8000
    else:
        kwargs["temperature"] = temperature
    t0 = time.perf_counter()
    usage_obj = None
    try:
        for chunk in _mistral_client().chat.stream(**kwargs):
            data = getattr(chunk, "data", None)
            u = getattr(data, "usage", None) or getattr(chunk, "usage", None)
            if u is not None:
                usage_obj = u
            choices = getattr(data, "choices", None) or []
            if not choices:
                continue
            delta = choices[0].delta
            text = _extract_text(delta.content) if delta and delta.content else ""
            if text:
                yield text
    finally:
        _record_call(kind, model, usage_obj,
                     (time.perf_counter() - t0) * 1000)


def _chat_groq_stream(user_content: str, language: str, model: str,
                      temperature: float = 0.6, kind: str = "narrative"):
    """Groq narrative call as a generator of text deltas."""
    stream = _groq_client().chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _lang_block(language)},
            {"role": "user",   "content": user_content},
        ],
        temperature=temperature,
        max_tokens=7000,
        stream=True,
    )
    t0 = time.perf_counter()
    usage_obj = None
    try:
        for event in stream:
            u = getattr(event, "x_groq", None)
            if u is not None and getattr(u, "usage", None):
                usage_obj = u.usage
            if event.choices and event.choices[0].delta and event.choices[0].delta.content:
                yield event.choices[0].delta.content
    finally:
        _record_call(kind, model, usage_obj,
                     (time.perf_counter() - t0) * 1000)


def llm_chat(user_content: str, language: str, model: str | None = None,
             temperature: float = 0.6, kind: str = "narrative",
             json_mode: bool = False) -> str:
    """Narrative LLM call. Dispatches to the active provider (LLM_PROVIDER).
    Default temperature 0.6 — these are factual scouting reports, not
    creative writing; higher values produce invented vocabulary.
    `kind` labels the telemetry record (narrative / rewriter / answer).
    `json_mode` requests a JSON-object response (used by the rewriter)."""
    resolved = model or ACTIVE_NARRATIVE_MODEL
    pipeline_log.log(f"[narrative] Calling LLM narrative ({LLM_PROVIDER}/{resolved})…")
    if LLM_PROVIDER == "mistral":
        return _chat_mistral(user_content, language, resolved,
                            temperature=temperature, kind=kind,
                            json_mode=json_mode)
    return _chat_groq(user_content, language, resolved,
                      temperature=temperature, kind=kind,
                      json_mode=json_mode)


def llm_chat_stream(user_content: str, language: str, model: str | None = None,
                    temperature: float = 0.6, kind: str = "narrative"):
    """Streaming narrative LLM call — yields text deltas as they arrive.
    Same dispatch and defaults as llm_chat.  Raises on transport errors;
    callers fall back to llm_chat when the stream yields nothing."""
    resolved = model or ACTIVE_NARRATIVE_MODEL
    pipeline_log.log(f"[narrative] Streaming LLM narrative ({LLM_PROVIDER}/{resolved})…")
    if LLM_PROVIDER == "mistral":
        yield from _chat_mistral_stream(user_content, language, resolved,
                                        temperature=temperature, kind=kind)
    else:
        yield from _chat_groq_stream(user_content, language, resolved,
                                     temperature=temperature, kind=kind)


def llm_route(messages: list, max_tokens: int = 256) -> str:
    """JSON-mode routing call. Returns the raw JSON string from the LLM."""
    if LLM_PROVIDER == "mistral":
        return _route_mistral(messages, max_tokens)
    return _route_groq(messages, max_tokens)


# Backward-compatibility alias (used by existing callers before centralization)
def _groq_chat(user_content: str, language: str, model: str | None = None) -> str:
    return llm_chat(user_content, language, model)
