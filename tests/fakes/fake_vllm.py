"""A fake OpenAI-compatible engine, with a knob for every outcome class.

This started as a two-endpoint stub for the proxy integration tests. The stress
harness needs much more from it: the whole point of that design is that the
seven outcome classes, the crash/recover path and the wedge path are all
testable **with no GPU**, and the only way that is true is if a fake engine can
be told to produce each of them on demand and deterministically.

Two rules govern what is faked here.

**The shapes are recorded, not invented.** ``tests/fixtures/stress/llamacpp_recorded.json``
holds verbatim captures from llama-server b10731, and the error envelope, the
usage frame and the unknown-model behaviour below are copied from it rather
than guessed. In particular:

* a context refusal is ``error.type = "exceed_context_size_error"`` with exact
  ``n_prompt_tokens``/``n_ctx``, which is *structured* evidence a classifier can
  act on without parsing prose;
* usage arrives in a **final frame whose ``choices`` array is empty**, carrying
  ``prompt_tokens_details.cached_tokens``;
* an **unknown model name is not an error** — it returns 200 with empty content
  and ``finish_reason: "length"``. That is the nastiest trap in the whole
  feature, because it trips the REASONING_ONLY and ABRUPT gates and so publishes
  a harness bug as model degradation. It is on by default here precisely so a
  harness that forgets to send the real ``served_model_name`` fails its own
  tests.

**The engine answers the probes correctly when it is healthy.** A fake that
returned canned text would make every graded probe WRONG, every outcome
DEGRADED, and every end-to-end runner test vacuous. :func:`_answer` therefore
understands the six probes in ``app/stress/probes.py`` and answers them, so PASS
is reachable and a degradation knob means something.

Knobs resolve in three layers, widest first: environment (``VW_FAKE_*``, for the
subprocess form), the app's mutable knob object (``POST /_fake/knobs`` or
``FakeEngine.set``), then per-request query parameters. The last is what lets one
server serve a healthy probe and a refusing probe in the same test.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass, field, fields

from aiohttp import web
from multidict import CIMultiDict

# ---------------------------------------------------------------------------
# knobs
# ---------------------------------------------------------------------------

#: Every mode a probe can be answered in. The names match the outcome class or
#: quality gate they are there to produce, so a test reads as a statement about
#: the taxonomy rather than about this file.
MODES = (
    "ok",  # -> PASS
    "empty",  # -> DEGRADED(empty)
    "reasoning_only",  # -> DEGRADED(reasoning_only)
    "short",  # -> DEGRADED(short)
    "repeat",  # -> DEGRADED(repeating)
    "abrupt",  # -> DEGRADED(abrupt): finish_reason=length
    "truncated",  # -> DEGRADED(abrupt): stream stops with no terminal frame
    "wrong",  # -> DEGRADED(wrong)
    "rate_limit",  # -> BACKPRESSURE (429)
    "error",  # -> ERRORED (envelope, but no refusal confirmation)
    "hang",  # -> TIMEOUT
    "wedge",  # -> TIMEOUT forever, /health still 200
    "exit",  # -> CRASHED
)

#: Roughly the ratio ``app/stress/probes.py`` aims with. Keeping the same
#: constant here means a probe asking for ~4096 tokens is reported by this
#: engine as ~4096 prompt tokens, so a context ceiling knob is expressed in the
#: same unit the search reasons in.
CHARS_PER_TOKEN = 4


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    return default if v is None else v.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int | None) -> int | None:
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    return int(v)


def _env_float(name: str, default: float) -> float:
    v = os.environ.get(name)
    return default if v is None else float(v)


@dataclass
class Knobs:
    """What this engine does next. Every field is independently settable."""

    mode: str = "ok"

    #: Prompt-token count above which the engine refuses. This is the context
    #: ceiling; a search that never reaches it never sees a refusal.
    refuse_above_tokens: int | None = None
    #: Both are configurable because the two engines disagree: vLLM refuses at
    #: 400, llama.cpp at 500, and ``refusal_confidence`` is derived from which.
    refuse_status: int = 400
    refuse_error_type: str = "exceed_context_size_error"
    #: Reported as ``n_ctx`` in the refusal envelope. Defaults to the ceiling.
    n_ctx: int | None = None

    #: Die above a prompt size, with no refusal and no degradation first. This
    #: is the measured 2026-09-03 Quadro behaviour -- clean answers, then a dead
    #: process at ~2.2k tokens -- and it is why the crash cannot be demoted to
    #: an exception path.
    crash_above_tokens: int | None = None
    #: Degrade above a prompt size, which is the COMMON failure: still 200,
    #: still healthy, answers no longer usable.
    degrade_above_tokens: int | None = None
    degrade_mode: str = "short"

    #: Model a REASONING model: this many tokens of chain-of-thought are
    #: emitted before the answer can start. When the request's ``max_tokens``
    #: does not clear it, the engine returns 200 with reasoning only, empty
    #: content and ``finish_reason: "length"`` -- the measured gpt-oss-20b-gguf
    #: behaviour that made the first production run fail every probe on a
    #: healthy model (2026-09-04). Verbatim, on port 10007:
    #:     max_tokens=16 -> content='', reasoning truncated, finish=length
    #:     max_tokens=64 -> content='42', finish=stop
    reasoning_tokens: int | None = None

    #: For ``mode="error"``: an envelope that is NOT a context refusal, so the
    #: classifier has to fall through to ERRORED.
    error_status: int = 500
    error_type: str = "server_error"

    #: For ``mode="hang"``. ``wedge`` ignores this and hangs until cancelled.
    hang_s: float = 30.0
    #: Delay before the first token, for deadline arithmetic.
    first_token_delay_s: float = 0.0
    #: Paused before EVERY SSE content frame, so one response stretches over
    #: seconds — what lets the proxy's wall-clock reaper and the
    #: client-disconnect teardown be driven deterministically from a test.
    chunk_delay_s: float = 0.0

    #: Emit ``usage`` in a final ``choices: []`` frame. The recorded llama.cpp
    #: capture does this unconditionally; OpenAI gates it on stream_options.
    always_usage: bool = True
    #: Model the prefix cache. A repeated prompt prefix comes back with a high
    #: ``cached_tokens``, which is what makes the unique-preamble defeat
    #: checkable rather than a precaution taken on faith.
    prefix_cache: bool = True

    #: 200 for a live engine, 503 for a dead one. ``wedge`` deliberately leaves
    #: this at 200 while completions never return.
    health_status: int = 200

    #: The body of a non-200 ``/health`` answer.
    health_body: str = "unhealthy"

    #: An unknown model name returns 200 + empty content, as recorded. Turning
    #: this off is only ever for asserting what it costs.
    unknown_model_trap: bool = True

    #: Non-stream JSON responses carry a usage block. Some real engines answer
    #: 200 without one (older vLLM builds, some llama.cpp configurations) —
    #: the shape the proxy's tokenizer fallback has to survive.
    non_stream_usage: bool = True

    #: Non-stream JSON responses carry an EXPLICIT ``"usage": null``. Some
    #: OpenAI-compatible engines send the key present-but-null, which the
    #: proxy's usage read has to treat like an absent block (R36).
    non_stream_usage_null: bool = False

    #: Ollama-shaped /v1/models, as llama-server actually serves it.
    models_shape: str = "openai"

    #: Standalone only: the exit code passed to ``os._exit``.
    exit_code: int = 1

    #: Answer ``POST /tokenize`` like an engine that has the route. Off by default
    #: (404, as an engine without it), so existing users of the fake keep their
    #: behaviour. The count is the number of whitespace-separated words, NOT
    #: ``_count()``, so a test can tell an engine count from an estimate.
    tokenize: bool = False

    #: Seconds ``POST /tokenize`` waits before answering: a slow or hung tokenize route.
    tokenize_delay_s: float = 0.0

    #: Every ``/tokenize`` body received, newest last -- including the ones answered 404
    #: with ``tokenize`` off, so a test can count the requests an engine was sent.
    tokenize_seen: list[dict] = field(default_factory=list, repr=False)

    #: Every request served, newest last. Lets a test assert what was SENT —
    #: the model name above all.
    seen: list[dict] = field(default_factory=list, repr=False)

    @classmethod
    def from_env(cls) -> Knobs:
        return cls(
            mode=os.environ.get("VW_FAKE_MODE", "ok"),
            refuse_above_tokens=_env_int("VW_FAKE_REFUSE_ABOVE_TOKENS", None),
            refuse_status=_env_int("VW_FAKE_REFUSE_STATUS", 400) or 400,
            refuse_error_type=os.environ.get(
                "VW_FAKE_REFUSE_ERROR_TYPE", "exceed_context_size_error"
            ),
            n_ctx=_env_int("VW_FAKE_N_CTX", None),
            crash_above_tokens=_env_int("VW_FAKE_CRASH_ABOVE_TOKENS", None),
            degrade_above_tokens=_env_int("VW_FAKE_DEGRADE_ABOVE_TOKENS", None),
            degrade_mode=os.environ.get("VW_FAKE_DEGRADE_MODE", "short"),
            error_status=_env_int("VW_FAKE_ERROR_STATUS", 500) or 500,
            error_type=os.environ.get("VW_FAKE_ERROR_TYPE", "server_error"),
            hang_s=_env_float("VW_FAKE_HANG_S", 30.0),
            first_token_delay_s=_env_float("VW_FAKE_FIRST_TOKEN_DELAY_S", 0.0),
            chunk_delay_s=_env_float("VW_FAKE_CHUNK_DELAY_S", 0.0),
            always_usage=_env_bool("VW_FAKE_ALWAYS_USAGE", True),
            prefix_cache=_env_bool("VW_FAKE_PREFIX_CACHE", True),
            health_status=_env_int("VW_FAKE_HEALTH_STATUS", 200) or 200,
            unknown_model_trap=_env_bool("VW_FAKE_UNKNOWN_MODEL_TRAP", True),
            non_stream_usage=_env_bool("VW_FAKE_NON_STREAM_USAGE", True),
            non_stream_usage_null=_env_bool("VW_FAKE_NON_STREAM_USAGE_NULL", False),
            models_shape=os.environ.get("VW_FAKE_MODELS_SHAPE", "openai"),
            exit_code=_env_int("VW_FAKE_EXIT_CODE", 1) or 1,
            tokenize=_env_bool("VW_FAKE_TOKENIZE", False),
        )

    def apply(self, patch: dict) -> None:
        names = {f.name for f in fields(self)} - _RECORDS
        for k, v in patch.items():
            if k in names:
                setattr(self, k, v)


_RECORDS = {"seen", "tokenize_seen"}
_SETTABLE = {f.name for f in fields(Knobs)} - _RECORDS
_INT_FIELDS = {
    "refuse_above_tokens",
    "refuse_status",
    "n_ctx",
    "error_status",
    "health_status",
    "exit_code",
    "crash_above_tokens",
    "degrade_above_tokens",
}
_FLOAT_FIELDS = {"hang_s", "first_token_delay_s", "chunk_delay_s", "tokenize_delay_s"}
_BOOL_FIELDS = {
    "always_usage",
    "prefix_cache",
    "unknown_model_trap",
    "non_stream_usage",
    "non_stream_usage_null",
    "tokenize",
}


def _query_overrides(req) -> dict:
    """Per-request knobs from the query string.

    Coerced by field type rather than guessed, so ``?refuse_above_tokens=100``
    is an int and ``?prefix_cache=0`` is False rather than a truthy string.
    """
    out: dict = {}
    for k, v in req.query.items():
        if k not in _SETTABLE:
            continue
        if k in _INT_FIELDS:
            out[k] = None if v == "" else int(v)
        elif k in _FLOAT_FIELDS:
            out[k] = float(v)
        elif k in _BOOL_FIELDS:
            out[k] = v.strip().lower() in ("1", "true", "yes", "on")
        else:
            out[k] = v
    return out


def _effective(req) -> Knobs:
    base: Knobs = req.app["knobs"]
    over = _query_overrides(req)
    if not over:
        return base
    merged = Knobs(**{k: v for k, v in asdict(base).items() if k not in _RECORDS})
    merged.apply(over)
    return merged


# ---------------------------------------------------------------------------
# answering the actual probe suite
# ---------------------------------------------------------------------------

_ARITH = re.compile(r"What is (\d+) plus (\d+)\?")
_ECHO = re.compile(r"Repeat exactly, with no other text:\s*(\S+)")
_VAULT = re.compile(r"the vault code is ([A-Z0-9]+)")

_SUMMARY = (
    "The survey team recorded ambient conditions at each station before dawn, "
    "logging sediment cores by depth and cross-checking every reading. "
    "Wind held steady while the northern transect was rerouted around flooding."
)


def _answer(prompt: str) -> str:
    """The correct answer to whichever probe this is.

    Ordered most-specific first: the summary probe embeds the whole needle
    prompt, so a needle match would fire on it and answer the wrong question.
    """
    if "summarise what the survey team recorded" in prompt:
        return _SUMMARY
    if "What is the vault code?" in prompt:
        m = _VAULT.search(prompt)
        if m:
            return m.group(1)
    if (m := _ARITH.search(prompt)) is not None:
        return str(int(m.group(1)) + int(m.group(2)))
    if (m := _ECHO.search(prompt)) is not None:
        return m.group(1)
    if "exactly one word: yes or no" in prompt:
        return "yes"
    if "Output exactly this JSON and nothing else" in prompt:
        return '{"a": 1}'
    # Unrecognised: the pre-stress behaviour, which the proxy integration
    # tests assert on.
    return f"echo: {prompt}"


def _degrade(mode: str, answer: str) -> tuple[str, str, str]:
    """(content, reasoning_content, finish_reason) for a degradation mode."""
    if mode == "empty":
        return "", "", "stop"
    if mode == "reasoning_only":
        # Verbatim from the recorded unknown-model response: all output went to
        # reasoning, none to content, and it ran to the length cap.
        return "", "////", "length"
    if mode == "short":
        return answer[:2] or ".", "", "stop"
    if mode == "wrong":
        return "definitely not the answer", "", "stop"
    if mode == "abrupt":
        return answer, "", "length"
    if mode == "repeat":
        # >48 chars per cycle and many cycles, so a 48-char shingle recurs well
        # past repeat_max inside the detector's 4096-char window.
        return answer + " " + ("the loop continues and the loop continues. " * 24), "", "stop"
    return answer, "", "stop"


def _prompt_text(body: dict) -> str:
    msgs = body.get("messages")
    if isinstance(msgs, list) and msgs:
        parts = [str(m.get("content") or "") for m in msgs if isinstance(m, dict)]
        return "\n".join(parts)
    prompt = body.get("prompt", "")
    if isinstance(prompt, list):
        return str(prompt[0]) if prompt else ""
    return str(prompt)


def _count(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)


def _cached_for(app, knobs: Knobs, prompt: str, prompt_tokens: int) -> int:
    """Simulated prefix-cache reuse, keyed on the head of the prompt.

    Block-aligned from position 0, like the real thing — which is exactly why
    the harness has to put fresh entropy at position 0 rather than merely
    somewhere in the prompt.
    """
    if not knobs.prefix_cache:
        return 0
    key = prompt[:128]
    seen = app["_prefixes"]
    hit = key in seen
    seen.add(key)
    return max(0, prompt_tokens - 4) if hit else 0


# ---------------------------------------------------------------------------
# error envelopes
# ---------------------------------------------------------------------------


def _refusal(knobs: Knobs, prompt_tokens: int) -> web.Response:
    """The recorded llama.cpp over-context refusal, field for field."""
    n_ctx = knobs.n_ctx or knobs.refuse_above_tokens or 0
    return web.json_response(
        {
            "error": {
                "code": knobs.refuse_status,
                "message": (
                    f"request ({prompt_tokens} tokens) exceeds the available "
                    f"context size ({n_ctx} tokens), try increasing it"
                ),
                "type": knobs.refuse_error_type,
                "n_prompt_tokens": prompt_tokens,
                "n_ctx": n_ctx,
            }
        },
        status=knobs.refuse_status,
    )


def _envelope(status: int, err_type: str, message: str) -> web.Response:
    return web.json_response(
        {"error": {"code": status, "message": message, "type": err_type}},
        status=status,
    )


# ---------------------------------------------------------------------------
# handlers
# ---------------------------------------------------------------------------


async def health(req):
    knobs = _effective(req)
    if knobs.health_status == 200:
        return web.Response(status=200, text="ok")
    return web.Response(status=knobs.health_status, text=knobs.health_body)


async def tokenize(req):
    """vLLM's ``/tokenize`` (``{"model", "prompt", "add_special_tokens"}``)."""
    knobs = req.app["knobs"]
    try:
        body = await req.json()
    except ValueError:
        body = {}
    knobs.tokenize_seen.append(body)
    if knobs.tokenize_delay_s:
        await asyncio.sleep(knobs.tokenize_delay_s)
    if not knobs.tokenize:
        return web.Response(status=404, text="Not Found")
    n = len(str(body.get("prompt", "")).split())
    return web.json_response({"count": n, "max_model_len": 4096, "tokens": list(range(n))})


async def models(req):
    name = req.app["served_name"]
    knobs = _effective(req)
    if knobs.models_shape == "llamacpp":
        # Ollama-shaped, as recorded. A uniform /v1/models parser breaks here,
        # which is the point of being able to serve it.
        return web.json_response(
            {
                "models": [
                    {
                        "name": name,
                        "model": name,
                        "type": "model",
                        "capabilities": ["completion"],
                        "details": {"format": "gguf"},
                    }
                ]
            }
        )
    return web.json_response({"data": [{"id": name, "object": "model"}]})


async def set_knobs(req):
    """Retune a running engine without restarting it.

    A stress run changes what the engine does *mid-run* — it degrades, then
    refuses, then dies — so a test needs to move the knobs between probes
    against the same port.
    """
    patch = await req.json()
    req.app["knobs"].apply(patch)
    return web.json_response({"ok": True})


async def _die(req, knobs: Knobs, resp=None):
    """Stop serving, the way a crashed engine stops serving.

    Standalone, that is a real process exit — the subprocess integration path
    needs the port to actually go away. In-process it cannot be, because that
    would take pytest with it, so the connection is aborted and ``/health``
    flipped to 503: from the harness's side those are the same two observables
    (transport error, engine unhealthy) that classify CRASHED.
    """
    if req.app.get("standalone"):
        os._exit(knobs.exit_code)
    req.app["knobs"].health_status = 503
    transport = req.transport
    if transport is not None:
        transport.abort()
    raise ConnectionResetError("fake engine exited mid-request")


async def _stream(
    req, knobs: Knobs, *, content, reasoning, finish_reason, prompt_tokens, cached, chat: bool
):
    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await resp.prepare(req)

    async def frame(obj):
        await resp.write(f"data: {json.dumps(obj)}\n\n".encode())

    name = req.app["served_name"]
    if knobs.first_token_delay_s:
        await asyncio.sleep(knobs.first_token_delay_s)

    if chat:
        # Recorded first frame: role only, content explicitly null.
        await frame(
            {
                "choices": [
                    {
                        "finish_reason": None,
                        "index": 0,
                        "delta": {"role": "assistant", "content": None},
                    }
                ],
                "object": "chat.completion.chunk",
                "model": name,
            }
        )

    pieces = [("reasoning_content", reasoning)] if reasoning else []
    pieces += [("content", c) for c in _chunks(content)] if content else []

    for i, (key, text) in enumerate(pieces):
        if knobs.mode == "exit" and i == 1:
            await _die(req, knobs, resp)
        if knobs.chunk_delay_s:
            await asyncio.sleep(knobs.chunk_delay_s)
        if chat:
            await frame(
                {
                    "choices": [{"finish_reason": None, "index": 0, "delta": {key: text}}],
                    "object": "chat.completion.chunk",
                    "model": name,
                }
            )
        else:
            await frame({"choices": [{"text": text, "index": 0}], "model": name})

    if knobs.mode == "truncated":
        # No terminal frame, no finish_reason, no [DONE] — what the wall-clock
        # reaper and the disconnect path actually leave behind.
        return resp

    if chat:
        await frame(
            {
                "choices": [{"finish_reason": finish_reason, "index": 0, "delta": {}}],
                "object": "chat.completion.chunk",
                "model": name,
            }
        )
    else:
        await frame(
            {"choices": [{"text": "", "index": 0, "finish_reason": finish_reason}], "model": name}
        )

    if knobs.always_usage:
        completion_tokens = _count(content or reasoning or "")
        await frame(
            {
                "choices": [],
                "object": "chat.completion.chunk" if chat else "text_completion",
                "usage": {
                    "completion_tokens": completion_tokens,
                    "prompt_tokens": prompt_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                    "prompt_tokens_details": {"cached_tokens": cached},
                },
            }
        )
    await resp.write(b"data: [DONE]\n\n")
    return resp


def _chunks(text: str, size: int = 8) -> list[str]:
    """One SSE frame per few characters, so delta counts mean something."""
    return [text[i : i + size] for i in range(0, len(text), size)] or [""]


# ---------------------------------------------------------------------------
# scripted playback (opt-in)
# ---------------------------------------------------------------------------
#
# ``POST /_fake/script`` with an ``engine.jsonl`` body queues responses that
# are replayed byte for byte on /v1/chat/completions and /v1/completions. While
# the queue is empty none of this runs and the knobs above decide, so every
# existing user of the fake is unaffected. Grammar: a head line
# ``{"status": int, "headers": [[k, v], ...]}`` starts a response, and the lines
# after it are actions until the next head line: ``write`` (UTF-8 text),
# ``write_hex``, ``gate`` (wait for ``POST /_fake/release``), ``sleep_s``,
# ``abort`` (drop the connection, last line) and ``hang`` (never finish, last
# line; it ends, and the request's record is marked ``disconnected``, when the
# client closes the connection). ``{"reset": true}`` in place of a head line drops the connection before
# any response, and ``{"stall": true}`` in place of a head line holds the
# connection open without ever sending a head (aiohttp sends the head at
# ``prepare``, so ``hang`` after a head line cannot stall before it). Lines
# starting with ``#`` and blank lines are ignored.

_TERMINAL = ("abort", "hang")
_ACTIONS = ("write", "write_hex", "gate", "sleep_s", "abort", "hang")


@dataclass
class ScriptedResponse:
    reset: bool = False
    #: Never answers: no head, no body, the connection held open.
    stall: bool = False
    status: int = 200
    headers: list[tuple[str, str]] = field(default_factory=list)
    #: ``(kind, value)`` with value already decoded (bytes for writes).
    actions: list[tuple[str, object]] = field(default_factory=list)


def parse_script(text: str) -> list[ScriptedResponse]:
    """Parses ``engine.jsonl`` once, when it is posted, never in the frame loop.

    Raises ``ValueError`` naming the line for anything malformed.
    """
    out: list[ScriptedResponse] = []
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"line {n}: not JSON: {e}") from e
        if not isinstance(obj, dict):
            raise ValueError(f"line {n}: expected an object")
        if obj.get("reset") is True:
            out.append(ScriptedResponse(reset=True))
            continue
        if obj.get("stall") is True:
            out.append(ScriptedResponse(stall=True))
            continue
        if "status" in obj:
            headers = obj.get("headers", [])
            if not isinstance(obj["status"], int) or not isinstance(headers, list):
                raise ValueError(f"line {n}: bad head line")
            try:
                pairs = [(str(k), str(v)) for k, v in headers]
            except (TypeError, ValueError) as e:
                raise ValueError(f"line {n}: headers must be [[k, v], ...]") from e
            out.append(ScriptedResponse(status=obj["status"], headers=pairs))
            continue
        kind = next((k for k in _ACTIONS if k in obj), None)
        if kind is None:
            raise ValueError(f"line {n}: unknown line {line[:60]!r}")
        if not out or out[-1].reset or out[-1].stall:
            raise ValueError(f"line {n}: action before a head line")
        if out[-1].actions and out[-1].actions[-1][0] in _TERMINAL:
            raise ValueError(f"line {n}: action after {out[-1].actions[-1][0]}")
        value = obj[kind]
        try:
            if kind == "write":
                value = str(value).encode("utf-8")
            elif kind == "write_hex":
                value = bytes.fromhex(value)
            elif kind == "sleep_s":
                value = float(value)
        except (TypeError, ValueError) as e:
            raise ValueError(f"line {n}: bad {kind} value") from e
        out[-1].actions.append((kind, value))
    return out


def _abort(req) -> None:
    if req.transport is not None:
        req.transport.abort()


async def _pass_gate(gates: dict) -> None:
    async with gates["cond"]:
        await gates["cond"].wait_for(lambda: gates["open"] > 0)
        gates["open"] -= 1


#: How often a held handler looks at its connection (internal to the fake, not a test bound).
_CLOSED_POLL_S = 0.05


async def _hold_until_closed(req, entry: dict) -> None:
    """Holds the handler until the client (the proxy) closes the connection, then marks the
    request's record ``disconnected``. aiohttp 3.10 does not cancel a handler on disconnect,
    so without this a ``hang``/``stall`` would stay pending until the fake exits, and nobody
    could tell whether the proxy ever closed its upstream connection."""
    # A poll, not an Event: aiohttp offers a handler no callback for its connection closing.
    while req.transport is not None and not req.transport.is_closing():  # noqa: ASYNC110
        await asyncio.sleep(_CLOSED_POLL_S)
    entry["disconnected"] = True


async def _play(req, resp: ScriptedResponse, entry: dict) -> web.StreamResponse:
    """Plays one scripted response; every write is flushed as its own TCP send."""
    if resp.reset:
        _abort(req)
        return web.Response()
    if resp.stall:
        await _hold_until_closed(req, entry)
        return web.Response()
    out = web.StreamResponse(status=resp.status, headers=CIMultiDict(resp.headers))
    await out.prepare(req)
    for kind, value in resp.actions:
        if kind in ("write", "write_hex"):
            await out.write(value)
            await out.drain()
        elif kind == "sleep_s":
            await asyncio.sleep(value)
        elif kind == "gate":
            await _pass_gate(req.app["gates"])
        elif kind == "abort":
            _abort(req)
            return out
        elif kind == "hang":
            await _hold_until_closed(req, entry)
            return out
    await out.write_eof()
    return out


async def post_script(req):
    try:
        parsed = parse_script((await req.read()).decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as e:
        return web.json_response({"error": str(e)}, status=400)
    req.app["script"] = deque(parsed)
    # A new script starts with every gate shut: releases left over from an earlier script
    # (a failed test's cleanup, say) must not open this one's gates.
    req.app["gates"]["open"] = 0
    return web.json_response({"queued": len(parsed)})


async def get_requests(req):
    return web.json_response(list(req.app["requests"]))


async def clear_requests(req):
    req.app["requests"].clear()
    return web.json_response({"ok": True})


async def get_identity(req):
    """The token the engine was started with (``--identity``), so a harness can tell its own
    engine from another server's that answers on the same port."""
    return web.json_response({"identity": req.app["identity"]})


async def post_release(req):
    raw = await req.read()
    n = int(json.loads(raw).get("n", 1)) if raw.strip() else 1
    gates = req.app["gates"]
    async with gates["cond"]:
        gates["open"] += n
        gates["released"] += n
        gates["cond"].notify_all()
        return web.json_response({"released": gates["released"]})


async def _serve(req, *, chat: bool):
    raw_body = await req.read()
    # Recorded before any knob or script logic, so a request that is reset,
    # refused or hung is still on the record by the time the client sees it.
    entry = {
        "method": req.method,
        "path": req.path_qs,
        "headers": [[k.decode("latin-1"), v.decode("latin-1")] for k, v in req.raw_headers],
        "body_b64": base64.b64encode(raw_body).decode("ascii"),
        # Set by a held (hang/stall) scripted response once its connection is closed.
        "disconnected": False,
    }
    req.app["requests"].append(entry)
    if req.app["script"]:
        return await _play(req, req.app["script"].popleft(), entry)
    return await _serve_knobs(req, chat=chat)


async def _serve_knobs(req, *, chat: bool):
    knobs = _effective(req)
    body = await req.json()
    prompt = _prompt_text(body)
    prompt_tokens = _count(prompt)
    requested_model = body.get("model")
    req.app["knobs"].seen.append(
        {
            "model": requested_model,
            "prompt_tokens": prompt_tokens,
            "stream": bool(body.get("stream")),
            "max_tokens": body.get("max_tokens"),
        }
    )

    if knobs.mode == "wedge":
        # /health stays 200 — that is the whole pathology. Sleep forever and
        # let the harness's own deadline be the thing that ends it.
        await asyncio.sleep(3600)

    if knobs.mode == "hang":
        await asyncio.sleep(knobs.hang_s)

    if knobs.mode == "rate_limit":
        return _envelope(429, "rate_limit_error", "server is busy, retry later")

    if knobs.mode == "error":
        return _envelope(knobs.error_status, knobs.error_type, "internal failure")

    if knobs.refuse_above_tokens is not None and prompt_tokens > knobs.refuse_above_tokens:
        return _refusal(knobs, prompt_tokens)

    if knobs.crash_above_tokens is not None and prompt_tokens > knobs.crash_above_tokens:
        await _die(req, knobs)

    if knobs.mode == "exit" and not body.get("stream"):
        await _die(req, knobs)

    # THE TRAP, recorded verbatim: an unknown model name is not an error. The
    # engine serves whatever is loaded and returns 200 with empty content and
    # finish_reason=length, which reads as REASONING_ONLY + ABRUPT.
    if (
        knobs.unknown_model_trap
        and requested_model is not None
        and requested_model != req.app["served_name"]
    ):
        content, reasoning, finish = "", "////", "length"
    else:
        mode = knobs.mode
        if knobs.degrade_above_tokens is not None and prompt_tokens > knobs.degrade_above_tokens:
            mode = knobs.degrade_mode
        content, reasoning, finish = _degrade(mode, _answer(prompt))

    # A reasoning model spends its budget thinking first. If the caller did not
    # allow room for the chain AND the answer, the answer never starts -- the
    # engine is behaving correctly and the harness is the one at fault.
    if knobs.reasoning_tokens is not None and content:
        budget = body.get("max_tokens")
        chain = " ".join(["think"] * knobs.reasoning_tokens)
        if budget is not None and budget <= knobs.reasoning_tokens:
            content, reasoning, finish = "", " ".join(["think"] * budget), "length"
        else:
            reasoning = chain

    cached = _cached_for(req.app, knobs, prompt, prompt_tokens)

    if body.get("stream"):
        return await _stream(
            req,
            knobs,
            content=content,
            reasoning=reasoning,
            finish_reason=finish,
            prompt_tokens=prompt_tokens,
            cached=cached,
            chat=chat,
        )

    completion_tokens = _count(content or reasoning or "")
    usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {"cached_tokens": cached},
    }
    if chat:
        message = {"role": "assistant", "content": content}
        if reasoning:
            message["reasoning_content"] = reasoning
        payload = {
            "id": "fake-1",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.app["served_name"],
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        }
    else:
        payload = {
            "id": "fake-1",
            "object": "text_completion",
            "created": int(time.time()),
            "model": req.app["served_name"],
            "choices": [{"index": 0, "text": content, "finish_reason": finish}],
        }
    if knobs.non_stream_usage_null:
        payload["usage"] = None
    elif knobs.non_stream_usage:
        payload["usage"] = usage
    return web.json_response(payload)


async def chat_completions(req):
    return await _serve(req, chat=True)


async def completions(req):
    return await _serve(req, chat=False)


# ---------------------------------------------------------------------------
# wiring
# ---------------------------------------------------------------------------


def make_app(
    *,
    served_model_name: str,
    knobs: Knobs | None = None,
    standalone: bool = False,
    identity: str | None = None,
) -> web.Application:
    app = web.Application()
    app["identity"] = identity
    app["served_name"] = served_model_name
    app["knobs"] = knobs or Knobs.from_env()
    app["standalone"] = standalone
    app["_prefixes"] = set()
    app["script"] = deque()
    app["requests"] = []
    app["gates"] = {"cond": asyncio.Condition(), "open": 0, "released": 0}
    app.router.add_get("/health", health)
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/chat/completions", chat_completions)
    app.router.add_post("/v1/completions", completions)
    app.router.add_post("/tokenize", tokenize)
    app.router.add_post("/_fake/knobs", set_knobs)
    app.router.add_post("/_fake/script", post_script)
    app.router.add_get("/_fake/requests", get_requests)
    app.router.add_post("/_fake/requests/clear", clear_requests)
    app.router.add_post("/_fake/release", post_release)
    app.router.add_get("/_fake/identity", get_identity)
    return app


class FakeEngine:
    """The fake, in-process, on an ephemeral port.

    In-process because the stress runner's hardest paths are crash → recover →
    **re-resolve the port**, and reproducing that with subprocesses would make a
    unit test slow, flaky and platform-dependent. :meth:`crash` closes the
    listener the way a dead engine closes it, and :meth:`restart` deliberately
    comes back on a *different* port — a runner that cached the old one fails
    here rather than in production.
    """

    def __init__(
        self,
        *,
        served_model_name: str = "fake-model",
        knobs: Knobs | None = None,
        identity: str | None = None,
    ) -> None:
        self.served_model_name = served_model_name
        self.identity = identity
        self.knobs = knobs or Knobs()
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None
        self.port: int | None = None

    async def start(self) -> int:
        app = make_app(
            served_model_name=self.served_model_name, knobs=self.knobs, identity=self.identity
        )
        # A wedged engine's handler sleeps for an hour on purpose; the default
        # 60s graceful-shutdown wait would make every wedge test take a minute.
        self._runner = web.AppRunner(app, shutdown_timeout=0.1)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await self._site.start()
        sock = next(iter(self._site._server.sockets))  # noqa: SLF001
        self.port = sock.getsockname()[1]
        return self.port

    async def crash(self) -> None:
        """Stop serving without any tidy shutdown handshake."""
        await self.stop()
        self.knobs.health_status = 503

    async def restart(self) -> int:
        """Come back on a NEW port, as ``watchdog._restart`` does."""
        await self.stop()
        self.knobs.health_status = 200
        self.knobs.mode = "ok"
        return await self.start()

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
        self._runner = None
        self._site = None
        self.port = None

    def set(self, **patch) -> None:
        self.knobs.apply(patch)

    async def __aenter__(self) -> FakeEngine:
        await self.start()
        return self

    async def __aexit__(self, *exc) -> None:
        await self.stop()


#: The worker ``--spawn-worker`` starts: a second process in the engine's process
#: group (as vLLM's TP workers are), ignoring SIGTERM when the engine does.
_WORKER_CODE = (
    "import signal, sys, time\n"
    "if sys.argv[1] == 'ignore-term':\n"
    "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    "time.sleep(3600)\n"
)


def _dump_process(path: str) -> None:
    """Writes this process's environment and open file descriptors (fd -> target) to
    ``path`` as JSON, atomically, so a reader never sees half a file."""
    fds: dict[str, str] = {}
    for name in os.listdir("/proc/self/fd"):
        try:
            fds[name] = os.readlink(f"/proc/self/fd/{name}")
        except OSError:
            pass  # the directory fd listdir used, closed by now
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump({"pid": os.getpid(), "env": dict(os.environ), "fds": fds}, f)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18001)
    ap.add_argument("--served-model-name", default="fake-model")
    # Process-level knobs for the contract suite's engine shim
    # (tests/contract/fake_engine_shim.py), standalone only.
    ap.add_argument("--ignore-term", action="store_true", help="ignore SIGTERM")
    ap.add_argument(
        "--spawn-worker", action="store_true", help="start a worker in this process group"
    )
    ap.add_argument("--env-dump", default=None, help="write env and fds here at start")
    ap.add_argument("--identity", default=None, help="what GET /_fake/identity answers")
    args = ap.parse_args()

    if args.env_dump:
        _dump_process(args.env_dump)
    if args.ignore_term:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    worker = None
    if args.spawn_worker:
        mode = "ignore-term" if args.ignore_term else "default"
        worker = subprocess.Popen(  # noqa: S603
            [
                sys.executable,
                "-c",
                _WORKER_CODE,
                mode,
                f"fake-engine-worker {args.served_model_name}",
            ]
        )

    app = make_app(
        served_model_name=args.served_model_name,
        knobs=Knobs.from_env(),
        standalone=True,
        identity=args.identity,
    )
    # Bind here (not in aiohttp) so --port 0 can report the real port.
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", args.port))
    port = sock.getsockname()[1]
    print(
        f"fake engine {args.served_model_name}: listening on 127.0.0.1:{port}"
        + (f", worker {worker.pid}" if worker is not None else ""),
        flush=True,
    )
    # aiohttp's own SIGTERM handler would undo SIG_IGN.
    web.run_app(
        app,
        sock=sock,
        print=None,
        handle_signals=not args.ignore_term,
    )


if __name__ == "__main__":
    main()
