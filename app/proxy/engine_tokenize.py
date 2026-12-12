"""Ask the running engine for an exact token count, over loopback.

The fallback when no local tokenizer loads: the engine already holds the tokenizer it
really uses, so its own ``/tokenize`` is the exact answer. Two dialects, declared per
backend as ``BackendCapabilities.tokenize_dialect``:

* ``vllm``: ``POST /tokenize {"model", "prompt", "add_special_tokens": true}`` answers
  ``{"count", "max_model_len", "tokens", "token_strs"}``; ``count`` is read.
* ``llamacpp``: ``POST /tokenize {"content", "add_special": true}`` answers
  ``{"tokens": [...]}``; ``len(tokens)`` is the count (llama.cpp tools/server README,
  "POST /tokenize"; route registered in tools/server/server.cpp, build b12644).

The text is sent as ``prompt``/``content``, never as chat ``messages``: ``messages`` would
apply the chat template and count a different text than the local tokenizer does.

The caller passes the model's own engine ``base_url`` (loopback); nothing else is
contacted. Every failure is typed -- nothing else escapes ``engine_count`` -- and the type
says whose fault it is:

* ``EngineTokenizeUnsupported``: the engine has no route. Ask again much later.
* ``EngineTokenizeRejected``: THIS text could not be sent or was refused (a lone surrogate
  that cannot be UTF-8 encoded, an engine 4xx). A per-call fault: estimate this count only,
  never back off the engine for the model -- or any key holder could keep a model's
  accounting on estimates by sending one bad string every back-off window.
* ``EngineTokenizeFailed``: the engine side failed (connect, timeout, 5xx, an unreadable
  answer). Back off.
"""

import asyncio
import json
from typing import Any

import httpx

_UNSUPPORTED_STATUSES = frozenset({404, 405, 422})


class EngineTokenizeUnsupported(Exception):
    """The engine has no usable /tokenize (404/405/422): do not ask again soon."""


class EngineTokenizeFailed(Exception):
    """Any other failure (timeout, connection, 5xx, unreadable answer): retry later."""


class EngineTokenizeRejected(EngineTokenizeFailed):
    """This text, not the engine, is the problem: unencodable, or refused with a 4xx other
    than 404/405/422. Estimate the one count; the engine is fine for the next one."""


def _request(dialect: str, text: str, engine_model_id: str | None) -> dict[str, Any]:
    if dialect == "vllm":
        body: dict[str, Any] = {"prompt": text, "add_special_tokens": True}
        if engine_model_id is not None:
            body["model"] = engine_model_id
        return body
    if dialect == "llamacpp":
        return {"content": text, "add_special": True}
    raise EngineTokenizeFailed(f"unknown tokenize dialect {dialect!r}")


def _read(dialect: str, data: Any) -> int:
    if not isinstance(data, dict):
        raise EngineTokenizeFailed("tokenize answer is not an object")
    if dialect == "vllm":
        n = data.get("count")
    else:
        toks = data.get("tokens")
        n = len(toks) if isinstance(toks, list) else None
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise EngineTokenizeFailed("tokenize answer has no usable count")
    return n


async def engine_count(
    client: httpx.AsyncClient,
    base_url: str,
    dialect: str,
    text: str,
    *,
    engine_model_id: str | None,
    timeout_s: float,
) -> int:
    body = _request(dialect, text, engine_model_id)
    try:
        # Encoded here, not by httpx, so an input fault is told apart from a transport one.
        content = json.dumps(body, ensure_ascii=False).encode("utf-8")
    except (UnicodeError, ValueError, TypeError) as e:
        raise EngineTokenizeRejected(f"text cannot be sent: {type(e).__name__}") from e
    try:
        # wait_for is the hard wall-clock bound; httpx's timeout is per phase, so a
        # trickling engine could otherwise outlast it.
        resp = await asyncio.wait_for(
            client.post(
                f"{base_url.rstrip('/')}/tokenize",
                content=content,
                headers={"content-type": "application/json"},
                timeout=timeout_s,
            ),
            timeout_s,
        )
    except TimeoutError as e:
        raise EngineTokenizeFailed(f"no answer within {timeout_s}s") from e
    except Exception as e:  # noqa: BLE001 -- nothing escapes: typed failures only
        raise EngineTokenizeFailed(f"{type(e).__name__}: {e}") from e
    if resp.status_code in _UNSUPPORTED_STATUSES:
        raise EngineTokenizeUnsupported(f"engine answered {resp.status_code} on /tokenize")
    if 400 <= resp.status_code < 500:
        raise EngineTokenizeRejected(f"engine refused this text ({resp.status_code})")
    if resp.status_code != 200:
        raise EngineTokenizeFailed(f"engine answered {resp.status_code} on /tokenize")
    try:
        data = resp.json()
    except Exception as e:  # noqa: BLE001 -- unreadable answer: engine-side
        raise EngineTokenizeFailed("tokenize answer is not JSON") from e
    return _read(dialect, data)
