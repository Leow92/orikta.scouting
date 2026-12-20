# utils/llm_client.py
#
# Centralized LLM client. Supports Groq and Mistral as providers.
# Provider is selected by the LLM_PROVIDER env var ("groq" or "mistral").
# Models are overridable via env vars — see constants below.

from __future__ import annotations
import os
from dotenv import load_dotenv
from requests.exceptions import ReadTimeout
from prompts.lang import lang_constraint as _lang_block
import utils.pipeline_log as pipeline_log

load_dotenv()

# ------------------------------------------------------------------ #
# Provider & model config (all overridable via .env)                  #
# ------------------------------------------------------------------ #
LLM_PROVIDER = "mistral"  # "groq" | "mistral"

GROQ_NARRATIVE_MODEL = os.getenv("GROQ_NARRATIVE_MODEL", "openai/gpt-oss-120b")
GROQ_ROUTER_MODEL    = os.getenv("GROQ_ROUTER_MODEL",    "llama-3.3-70b-versatile")

MISTRAL_NARRATIVE_MODEL = os.getenv("MISTRAL_NARRATIVE_MODEL", "mistral-small-2603")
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


# ------------------------------------------------------------------ #
# Provider implementations — narrative                                 #
# ------------------------------------------------------------------ #
def _chat_groq(user_content: str, language: str, model: str,
               temperature: float = 0.6) -> str:
    try:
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
        chunks = []
        event_count = 0
        for event in stream:
            event_count += 1
            if event.choices and event.choices[0].delta and event.choices[0].delta.content:
                chunks.append(event.choices[0].delta.content)

        result = "".join(chunks).strip()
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
                  temperature: float = 0.6) -> str:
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
        resp = _mistral_client().chat.complete(**kwargs)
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
    resp = _groq_client().chat.completions.create(
        model=GROQ_ROUTER_MODEL,
        messages=messages,
        response_format={"type": "json_object"},
        temperature=0,
        max_tokens=max_tokens,
    )
    return (resp.choices[0].message.content or "{}").strip()


def _route_mistral(messages: list, max_tokens: int = 256) -> str:
    kwargs: dict = dict(
        model=MISTRAL_ROUTER_MODEL,
        messages=messages,
        response_format={"type": "json_object"},
        max_tokens=max_tokens,
    )
    if _is_reasoning_model(MISTRAL_ROUTER_MODEL):
        kwargs["reasoning_effort"] = "low"
        # Reasoning tokens share the completion budget — 512 can be consumed
        # entirely by thinking, leaving no room for the JSON itself.
        kwargs["max_tokens"] = max(max_tokens, 2000)
    else:
        kwargs["temperature"] = 0
    resp = _mistral_client().chat.complete(**kwargs)
    # Empty output must NOT be masked as "{}" — let json.loads fail upstream
    # so the orchestrator's corrective-retry path handles it.
    return _extract_text(resp.choices[0].message.content).strip()


# ------------------------------------------------------------------ #
# Public API                                                           #
# ------------------------------------------------------------------ #
def _chat_mistral_stream(user_content: str, language: str, model: str,
                         temperature: float = 0.6):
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
    for chunk in _mistral_client().chat.stream(**kwargs):
        choices = getattr(getattr(chunk, "data", None), "choices", None) or []
        if not choices:
            continue
        delta = choices[0].delta
        text = _extract_text(delta.content) if delta and delta.content else ""
        if text:
            yield text


def _chat_groq_stream(user_content: str, language: str, model: str,
                      temperature: float = 0.6):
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
    for event in stream:
        if event.choices and event.choices[0].delta and event.choices[0].delta.content:
            yield event.choices[0].delta.content


def llm_chat(user_content: str, language: str, model: str | None = None,
             temperature: float = 0.6) -> str:
    """Narrative LLM call. Dispatches to the active provider (LLM_PROVIDER).
    Default temperature 0.6 — these are factual scouting reports, not
    creative writing; higher values produce invented vocabulary."""
    resolved = model or ACTIVE_NARRATIVE_MODEL
    pipeline_log.log(f"[narrative] Calling LLM narrative ({LLM_PROVIDER}/{resolved})…")
    if LLM_PROVIDER == "mistral":
        return _chat_mistral(user_content, language, resolved, temperature=temperature)
    return _chat_groq(user_content, language, resolved, temperature=temperature)


def llm_chat_stream(user_content: str, language: str, model: str | None = None,
                    temperature: float = 0.6):
    """Streaming narrative LLM call — yields text deltas as they arrive.
    Same dispatch and defaults as llm_chat.  Raises on transport errors;
    callers fall back to llm_chat when the stream yields nothing."""
    resolved = model or ACTIVE_NARRATIVE_MODEL
    pipeline_log.log(f"[narrative] Streaming LLM narrative ({LLM_PROVIDER}/{resolved})…")
    if LLM_PROVIDER == "mistral":
        yield from _chat_mistral_stream(user_content, language, resolved,
                                        temperature=temperature)
    else:
        yield from _chat_groq_stream(user_content, language, resolved,
                                     temperature=temperature)


def llm_route(messages: list, max_tokens: int = 256) -> str:
    """JSON-mode routing call. Returns the raw JSON string from the LLM."""
    if LLM_PROVIDER == "mistral":
        return _route_mistral(messages, max_tokens)
    return _route_groq(messages, max_tokens)


# Backward-compatibility alias (used by existing callers before centralization)
def _groq_chat(user_content: str, language: str, model: str | None = None) -> str:
    return llm_chat(user_content, language, model)
