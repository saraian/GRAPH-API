#!/usr/bin/env python3
# *****
# Date: 2026-11-25
# Editor: WangZX
# Remark: Text-only LLM call (system + user message, OpenAI-compatible chat API) for the HyLR anchor template
#         cache. It has its own config section `llm` (base_url, model, api_key_env, timeout, retries) so the
#         template LLM can be replaced without touching the perception VLM; every null field falls back to
#         the `vlm` section, which is today's setting.
# *****
"""Text LLM endpoint for the anchor template cache.

    llm:
      base_url: null      # null -> vlm.base_url
      model: null         # null -> vlm.model
      api_key_env: null   # env var name holding the key; null -> the vlm key lookup (cv_utils)
      timeout: 60
      retries: 2
      stream: true        # 2026-12-14: streamed, `timeout` is a wall-clock budget per attempt
"""

import os
import time

_CLIENTS = {}


def llm_settings(cfg=None):
    """Effective (base_url, model, timeout, retries, api_key_env) after the vlm fallback."""
    if cfg is None:
        from config import CFG as cfg
    llm = cfg.get("llm") or {}
    vlm = cfg.get("vlm") or {}
    return {"base_url": llm.get("base_url") or vlm.get("base_url"),
            "model": llm.get("model") or vlm.get("model"),
            "timeout": float(llm.get("timeout") or vlm.get("timeout") or 60),
            "retries": int(llm.get("retries") if llm.get("retries") is not None else 2),
            "api_key_env": llm.get("api_key_env"),
            "stream": bool(llm.get("stream", True)),          # 2026-12-14 WangZX: see _streamed
            "server_retries": int(llm.get("server_retries", 1)),   # 2026-12-14 WangZX: see _server_error
            "same_as_vlm": not (llm.get("base_url") or llm.get("model") or llm.get("api_key_env"))}


def _api_key(s):
    if s["api_key_env"]:
        key = os.environ.get(str(s["api_key_env"]), "")
        if not key:
            raise RuntimeError(f"llm.api_key_env names ${s['api_key_env']}, which is not set")
        return key
    try:
        from cv_utils import _resolve_api_key     # same lookup as the VLM (env vars, vlm.api_key, local)
        return _resolve_api_key()
    except ImportError:
        pass
    # *****
    # Date: 2026-11-25
    # Editor: WangZX
    # Remark: cv_utils imports ROS messages, so the offline build (no ROS sourced) falls back to the same
    #         lookup order in short: vlm.api_key, then the provider env vars, "ollama" for a local endpoint.
    # *****
    from config import CFG
    vlm = CFG.get("vlm") or {}
    key = vlm.get("api_key") or next((os.environ[n] for n in ("OPENAI_API_KEY", "REGOLO_API_KEY",
                                                               "OPENROUTER_API_KEY", "GEMINI_API_KEY")
                                      if os.environ.get(n)), "")
    if key:
        return key
    if any(h in str(s["base_url"]) for h in ("127.0.0.1", "localhost", "0.0.0.0")):
        return "ollama"
    raise RuntimeError(f"no API key for the LLM endpoint {s['base_url']!r}: set vlm.api_key, "
                       "$OPENAI_API_KEY or llm.api_key_env")


def _client(s):
    key = (s["base_url"], s["api_key_env"])
    if key not in _CLIENTS:
        from openai import OpenAI
        _CLIENTS[key] = OpenAI(base_url=s["base_url"], api_key=_api_key(s), timeout=s["timeout"], max_retries=0)
    return _CLIENTS[key]


# *****
# Date: 2026-11-25
# Editor: WangZX
# Remark: `retries` overrides llm.retries for one call (the online Prompt B uses a shorter budget than the
#         offline build) and `log`, when given, reports every failed attempt -- a slow endpoint was silent
#         for up to (retries + 1) x timeout before.
# *****
def llm_call(system, user, temperature=0.7, json_mode=True, timeout=None, cfg=None, retries=None, log=None,
             stream=None):
    """One chat completion. Returns (text, meta) where meta has model, latency_s, attempts (streamed: also
    ttft_s and token counts). `timeout` is the wall-clock budget of one attempt (streamed) or the HTTP
    timeout (not streamed); stream None = llm.stream. Transport errors are retried `retries` times, then raised."""
    s = dict(llm_settings(cfg))
    if retries is not None:
        s["retries"] = int(retries)
    if not s["base_url"] or not s["model"]:
        raise RuntimeError("no LLM endpoint: set llm.base_url/model or vlm.base_url/model")
    kwargs = {"model": s["model"], "temperature": float(temperature),
              "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    budget = float(timeout or s["timeout"])
    stream = s["stream"] if stream is None else bool(stream)
    t0, last = time.perf_counter(), None
    # 2026-12-14 WangZX: a fast server-side failure gets server_retries more attempts (see _server_error)
    max_attempts, extra, attempt = s["retries"] + 1, int(s.get("server_retries", 1)), -1
    while attempt + 1 < max_attempts:
        attempt += 1
        if attempt:
            time.sleep(min(2 ** (attempt - 1), 8))
        try:
            client = _client(s).with_options(timeout=budget)
            if stream:
                text, extra = _streamed(client, kwargs, budget)
            else:
                resp = client.chat.completions.create(**kwargs)
                text, extra = resp.choices[0].message.content or "", {}
            meta = {"model": s["model"], "base_url": s["base_url"], "attempts": attempt + 1,
                    "latency_s": round(time.perf_counter() - t0, 2)}
            meta.update(extra)
            if extra.get("stream_error") and log is not None:
                log(f"[HyLR][LLM] stream ended with {extra['stream_error']} after a complete reply; reply kept")
            return text, meta
        except Exception as exc:          # noqa: BLE001 - retried, then raised with the last cause
            last = exc
            if log is not None:
                log(f"[HyLR][LLM] attempt {attempt + 1}/{max_attempts} failed after "
                    f"{time.perf_counter() - t0:.1f}s: {type(exc).__name__}: {str(exc)[:160]}")
            if json_mode and "response_format" in str(exc):
                kwargs.pop("response_format", None)     # endpoint without JSON mode: the prompt asks for JSON
            if (attempt + 1 == max_attempts and extra > 0 and _server_error(exc)
                    and time.perf_counter() - t0 < budget / 2.0):
                extra -= 1
                max_attempts += 1
                if log is not None:
                    log("[HyLR][LLM] server-side error: one more attempt (llm.server_retries)")
    raise RuntimeError(f"LLM call failed after {max_attempts} attempts: {type(last).__name__}: {last}")


# *****
# Date: 2026-12-14
# Editor: WangZX
# Remark: A server-side failure (HTTP 5xx, dropped connection) usually answers in seconds and is transient; with
#         anchor.llm_retries 0 one 502 from the endpoint (run 152328z, 3.2 s) cost mode L for the whole episode.
#         Such an error gets llm.server_retries more attempts while less than half of the budget is spent. A
#         timeout (budget used up) or a client error (4xx: key, model, request) does not.
# *****
def _server_error(exc):
    if isinstance(exc, LLMDeadline):
        return False
    code = getattr(exc, "status_code", None)
    if isinstance(code, int):
        return code >= 500
    name = type(exc).__name__
    if name in ("APIConnectionError", "InternalServerError", "ConnectionError", "RemoteProtocolError"):
        return True
    return any(f"Error code: {c}" in str(exc) for c in ("500", "502", "503", "504"))


# *****
# Date: 2026-12-14
# Editor: WangZX
# Remark: Streamed completion with a wall-clock budget. Without streaming the server sends nothing until the
#         whole reply is generated, so the HTTP read timeout is a cap on the total generation time (Prompt B on
#         gpt-6-astra: 46-145 s, every online call timed out at 30 s). Streamed, the read timeout only bounds the
#         gap between chunks and `budget` bounds the whole call. A stream that breaks after a reply that already
#         closes its JSON object returns that reply (seen on the aijws endpoint); otherwise the error is raised.
# *****
class LLMDeadline(TimeoutError):
    pass


def _streamed(client, kwargs, budget):
    t0, parts, first, usage = time.perf_counter(), [], None, None
    kw = dict(kwargs, stream=True, stream_options={"include_usage": True})
    try:
        chunks = client.chat.completions.create(**kw)
    except Exception as exc:          # noqa: BLE001 - endpoint without usage reports in streams
        if "stream_options" not in str(exc):
            raise
        kw.pop("stream_options", None)
        chunks = client.chat.completions.create(**kw)
    try:
        for ch in chunks:
            if getattr(ch, "usage", None) is not None:
                usage = ch.usage
            delta = ch.choices[0].delta if getattr(ch, "choices", None) else None
            if delta is not None and getattr(delta, "content", None):
                if first is None:
                    first = time.perf_counter() - t0
                parts.append(delta.content)
            if time.perf_counter() - t0 > budget:
                close = getattr(chunks, "close", None)
                if callable(close):
                    close()
                raise LLMDeadline(f"no complete reply within {budget:.0f}s ({len(''.join(parts))} chars so far)")
    except LLMDeadline:
        raise
    except Exception as exc:          # noqa: BLE001 - a broken stream after a complete JSON reply is kept
        text = "".join(parts)
        if not text.strip().endswith("}"):
            raise
        return text, _stream_meta(first, usage, f"{type(exc).__name__}: {str(exc)[:80]}")
    return "".join(parts), _stream_meta(first, usage, None)


def _stream_meta(first, usage, error):
    meta = {"stream": True, "ttft_s": None if first is None else round(first, 2)}
    if usage is not None:
        meta["completion_tokens"] = getattr(usage, "completion_tokens", None)
        meta["prompt_tokens"] = getattr(usage, "prompt_tokens", None)
    if error:
        meta["stream_error"] = error
    return meta
