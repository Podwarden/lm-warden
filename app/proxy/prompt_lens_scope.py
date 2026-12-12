"""What a key holder's Prompt Lens stream may carry (G7, spec 2026-11-22 section 4).

The stream is already narrowed to the caller's own key (``event_matches`` with
the key from the sign-in, a filtered hub subscription and the key's own replay
window). ``for_key_holder`` then removes what an own event still says about
anyone else:

* ``client_ip`` and ``token_label`` (isolation rule 2; the label is their own
  key's name, so it is redundant);
* every any-key or fleet cache figure: ``reusable_any`` (kvsig), the raw engine
  ``cached_tokens`` and the ``cache`` observation (request_end), and the
  cache-observation names that live inside it (``reusable_tokens``,
  ``reusable_tokens_fleet``, ``cache_outcome``, ``divergence_cause``) and an
  ``other_key_label`` wherever they appear;
* the kvsig ``other`` part state (ruling G-R11): a key holder's parts are
  ``parts_key``, built as if no other key had cached anything
  (``prompt_lens_kvsig.build_kvsig_pair``), so no state, boundary or size says
  where another key's span ended. Without ``parts_key`` (no part was
  ``other``) the parts pass as they are. Should an ``other`` part still
  arrive, it reads ``new`` and merges with its ``new`` node neighbours, as a
  backstop;
* an admin-only cause in the kvsig ``lens`` block: ``misrouted`` (a fleet
  outcome, A-1) reads null. Nothing in the block names another key;
* the hub's global ``seq``, which counts every key's events, so the gap between
  two own events would tell how busy the other keys are. The key stream numbers
  its own frames instead (app/proxy/prompt_lens_stream.py).

Every other field passes. The result is a copy: the input is the ring's own
dict, shared with every other subscriber, and is never changed.
"""

from __future__ import annotations

from typing import Any

from app.proxy.prompt_lens import _MEDIA_MIME_ALLOW

#: Dropped from every event a key holder receives.
_DROP = frozenset(
    {
        "client_ip",
        "token_label",
        "reusable_any",
        "cached_tokens",
        "cache",
        "reusable_tokens",
        "reusable_tokens_fleet",
        "cache_outcome",
        "divergence_cause",
        "other_key_label",
        "seq",
        "parts_key",
    }
)


#: Layer 1 causes only the admin may see (app/lens/causes.py CAUSES).
_ADMIN_ONLY_CAUSES = frozenset({"misrouted"})


def _merge(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    roles = dict(a.get("roles") or {})
    for k, v in (b.get("roles") or {}).items():
        roles[k] = roles.get(k, 0) + v
    # A run's ids are its last node's (a node id fixes its whole prefix).
    return {
        **b,
        "from": a.get("from"),
        "chars": (a.get("chars") or 0) + (b.get("chars") or 0),
        "roles": roles,
    }


def _backstop(parts: Any) -> Any:
    if not isinstance(parts, list):
        return parts
    out: list[Any] = []
    for p in parts:
        if isinstance(p, dict) and p.get("state") == "other":
            p = {**p, "state": "new"}
        prev = out[-1] if out else None
        if (
            isinstance(p, dict)
            and isinstance(prev, dict)
            and p.get("p") == prev.get("p") == "nodes"
            and p.get("state") == prev.get("state") == "new"
        ):
            out[-1] = _merge(prev, p)
        else:
            out.append(p)
    return out


def admin_view(event: dict[str, Any]) -> dict[str, Any]:
    """An event as every admin route sends it (the stream and the kept
    capture): as published, without kvsig's ``parts_key`` (the key holder's
    parts, prompt_lens_kvsig.build_kvsig_pair), which never leaves the server."""
    if "parts_key" not in event:
        return event
    return {k: v for k, v in event.items() if k != "parts_key"}


#: Kept on every event ``text_free`` returns, when present: the admin dock keys its rows by them.
_IDS = ("type", "req_id", "token_id", "ts", "seq")
_DELTA = (*_IDS, "channel", "index", "call_id", "name")
#: Ids, counts and timings only: they pass as they are.
_COUNTS_ONLY = frozenset({"kvsig", "progress", "request_end"})
#: What a ``request_start`` keeps (besides ``_IDS``): an allowlist, so a key added later
#: is dropped until someone says it carries no text. ``restored`` marks a replayed start
#: (``PromptLensHub.restore``); ``media`` and ``prompt_parts`` are reduced below.
_START = (
    "request_id",
    "stream",
    "model",
    "served_name",
    "token_label",
    "session_id",
    "turn",
    "prompt_elided",
    "restored",
)
_PARTS = ("total_chars", "omitted", "collapsed", "older")
_MESSAGE = ("i", "role", "chars", "elided")
#: Counts a message may carry (image parts, tool calls past the budget): ints only.
_MESSAGE_COUNTS = ("images", "calls_omitted")
_MESSAGE_TOOL = ("tool_call_id", "tool_name")
_TOOLS = ("count", "chars", "names")
#: A media entry without its ``url`` (a remote image the client named); ``mime`` only when
#: it is one the media store accepts (a data URI's mime is the client's text).
_MEDIA = ("kind", "media_id", "chars", "dropped", "count")
#: What a media entry's mime outside the store's allowlist reads as.
OTHER_MIME = "image/other"


def _pick(d: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {k: d[k] for k in keys if k in d}


def _sys_size(sys: Any) -> dict[str, Any] | None:
    if isinstance(sys, dict):
        return {"chars": sys.get("chars")}
    if isinstance(sys, str):
        return {"chars": len(sys)}
    return None


def _message_size(m: Any) -> dict[str, Any]:
    if not isinstance(m, dict):
        return {}
    out = _pick(m, _MESSAGE)
    for k in _MESSAGE_COUNTS:
        v = m.get(k)
        if isinstance(v, int) and not isinstance(v, bool):
            out[k] = v
    calls = m.get("tool_calls")
    if isinstance(calls, list):
        out["tool_calls"] = [_pick(c, ("id", "name")) for c in calls if isinstance(c, dict)]
    out.update(_pick(m, _MESSAGE_TOOL))
    return out


def _media_size(m: dict[str, Any]) -> dict[str, Any]:
    out = _pick(m, _MEDIA)
    if "mime" in m:
        mime = m["mime"]
        out["mime"] = mime if isinstance(mime, str) and mime in _MEDIA_MIME_ALLOW else OTHER_MIME
    return out


def _parts_size(parts: Any) -> Any:
    if not isinstance(parts, dict):
        return None
    out = _pick(parts, _PARTS)
    if "messages" in parts:
        msgs = parts["messages"]
        out["messages"] = [_message_size(m) for m in msgs] if isinstance(msgs, list) else []
    if "tools" in parts:
        tools = parts["tools"]
        out["tools"] = _pick(tools, _TOOLS) if isinstance(tools, dict) else None
    if "sys" in parts:
        out["sys"] = _sys_size(parts["sys"])
    return out


def text_free(event: dict[str, Any]) -> dict[str, Any]:
    """``event`` without a string the client or the model wrote: its type, ids and counts.
    What the admin sees under the memory-only Lens policy (app/lens/text_policy.py). A new
    top-level dict; the input is never changed. Nested count values (kvsig ``parts``,
    request_end ``cache``, ``older``) are shared with the input, as ``admin_view`` shares
    them: the caller serialises and never changes them.

    * ``request_start``: the ids and ``_START`` only (no ``prompt``, no ``client_ip``, no key
      added later); ``prompt_parts`` keeps the sizes (each message's index, role, size, counts
      and tool-call ids and names; the tools' count, size and names; the system prompt's
      size), and ``media`` loses a remote image's url and any mime the store would refuse;
    * ``delta``: the ids, channel, call index, id and name, and ``chars``, the text's length;
    * ``kvsig``, ``progress``, ``request_end``: as they are (ids, counts and timings);
    * any other type: the ids only, so a new event type fails closed.
    """
    kind = event.get("type")
    if kind in _COUNTS_ONLY:
        return dict(event)
    if kind == "delta":
        out = _pick(event, _DELTA)
        text = event.get("text")
        out["chars"] = len(text) if isinstance(text, str) else 0
        return out
    if kind != "request_start":
        return _pick(event, _IDS)
    out = _pick(event, (*_IDS, *_START))
    if "prompt_parts" in event:
        out["prompt_parts"] = _parts_size(event["prompt_parts"])
    media = event.get("media")
    if isinstance(media, list):
        out["media"] = [_media_size(m) for m in media if isinstance(m, dict)]
    elif "media" in event:
        out["media"] = []
    return out


def for_key_holder(event: dict[str, Any]) -> dict[str, Any]:
    """``event`` as its key's holder may see it (module docstring). A copy."""
    out = {k: v for k, v in event.items() if k not in _DROP}
    if event.get("type") == "kvsig":
        key_parts = event.get("parts_key")
        parts = key_parts if isinstance(key_parts, list) else out.get("parts")
        if isinstance(parts, list) and any(
            isinstance(p, dict) and p.get("state") == "other" for p in parts
        ):
            parts = _backstop(parts)
        if parts is not None:
            out["parts"] = parts
        lens = out.get("lens")
        if isinstance(lens, dict) and lens.get("cause") in _ADMIN_ONLY_CAUSES:
            out["lens"] = {**lens, "cause": None}
    return out
