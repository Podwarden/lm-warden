"""Under memory-only, the admin's Prompt Lens is text-free (``text_free``).

``text_free`` keeps an event's type, ids and counts and drops every string the client or the
model wrote. Under memory-only (``LMW_LENS_POLICY=holder-memory:<seconds>``) the admin stream
and a kept capture's events go through it; the admin section and media reads answer 403, the
media read 409 first while Prompt Lens is off. Under ``stored`` every route is today's.

The admin Lens surfaces that are text-free by construction (codes, counts, sizes and keyed
hashes, A-10) are pinned by name: a new admin Lens route or tool fails the inventory test
until someone says which it is.
"""

from __future__ import annotations

import base64
import copy
import json
from pathlib import Path
from typing import Any

import pytest

from app.lens import mcp as lens_mcp
from app.lens.text_policy import ADMIN_TEXT_REFUSED, STORED, LensPolicy
from app.proxy.prompt_lens import PromptLensHub
from app.proxy.prompt_lens_scope import admin_view, text_free
from app.proxy.routes_prompt_lens import DISABLED, STREAM_PATH
from tests import route_buckets
from tests.asgi_stream import open_stream
from tests.conftest import wait_until_async
from tests.unit.tokens.test_me_prompt_lens_kept import _flush, _forget_memory, _keep, _request
from tests.unit.tokens.test_me_prompt_lens_stream import A, Env, env

__all__ = ["env"]  # the fixture, re-used

MEMORY = LensPolicy(memory_only=True, window_s=900.0, admin_sees_text=False)
GOLDENS = Path(__file__).resolve().parents[2] / "fixtures" / "dataplane"
#: Kept on every event ``text_free`` returns, when present: the admin dock keys rows by them.
IDS = ("type", "req_id", "token_id", "ts", "seq")
#: Keys whose string leaves are text the client or the model wrote.
TEXT_KEYS = frozenset({"prompt", "text", "args", "sys"})
SECRET = f"secret-of-{A}-0"
PNG_B64 = base64.b64encode(b"\x89PNG fake bytes").decode()


def _golden_events(view: str) -> list[tuple[str, dict[str, Any]]]:
    """(case, event) for every ``view`` event of the S2-0 Lens goldens. Reads files only."""
    out = []
    for path in sorted(GOLDENS.glob("lens_*/lens.jsonl")):
        for n, line in enumerate(path.read_text().splitlines()):
            if not line.strip():
                continue
            row = json.loads(line)
            if row["view"] == view:
                out.append((f"{path.parent.name}:{n}:{row['event']['type']}", row["event"]))
    return out


ADMIN_EVENTS = _golden_events("admin")
TEXT_EVENTS = [(c, e) for c, e in ADMIN_EVENTS if e["type"] in ("request_start", "delta")]
COUNT_EVENTS = [(c, e) for c, e in ADMIN_EVENTS if e["type"] in ("kvsig", "request_end")]


def _text_leaves(value: Any, under: bool = False) -> list[str]:
    """Every string leaf below a key in TEXT_KEYS."""
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in _text_leaves(v, under or k in TEXT_KEYS)]
    if isinstance(value, list):
        return [s for v in value for s in _text_leaves(v, under)]
    return [value] if under and isinstance(value, str) else []


# -- the projection ---------------------------------------------------------------------


def test_the_goldens_have_text_and_count_events() -> None:
    kinds = {e["type"] for _c, e in ADMIN_EVENTS}
    assert {"request_start", "delta", "kvsig", "request_end"} <= kinds
    assert any(len(s) >= 8 for _c, e in TEXT_EVENTS for s in _text_leaves(e))


@pytest.mark.parametrize("event", [e for _c, e in TEXT_EVENTS], ids=[c for c, _e in TEXT_EVENTS])
def test_text_free_has_no_client_or_model_text(event: dict[str, Any]) -> None:
    out = text_free(admin_view(event))
    dumped = json.dumps(out)
    for leaf in _text_leaves(event):
        if len(leaf) >= 8:
            assert leaf not in dumped, leaf
    assert "prompt" not in out and "text" not in out and "client_ip" not in out
    for k in IDS:
        if k in event:
            assert out[k] == event[k], k


@pytest.mark.parametrize("event", [e for _c, e in COUNT_EVENTS], ids=[c for c, _e in COUNT_EVENTS])
def test_count_events_pass_unchanged(event: dict[str, Any]) -> None:
    assert _text_leaves(event) == []
    assert text_free(admin_view(event)) == admin_view(event)


def test_progress_passes_unchanged() -> None:
    e = {
        "type": "progress",
        "req_id": "r",
        "token_id": "t",
        "ts": 1.0,
        "seq": 4,
        "phase": "running",
        "frames": {"content": 3, "reasoning": 0, "tool_call": 1},
        "completion_tokens": 12,
    }
    assert text_free(e) == e


@pytest.mark.parametrize("event", [e for _c, e in ADMIN_EVENTS], ids=[c for c, _e in ADMIN_EVENTS])
def test_text_free_does_not_mutate(event: dict[str, Any]) -> None:
    before = copy.deepcopy(event)
    out = text_free(event)
    assert event == before
    assert out is not event


def test_unknown_type_fails_closed() -> None:
    assert text_free({"type": "new_thing", "req_id": "r", "secret": "x"}) == {
        "type": "new_thing",
        "req_id": "r",
    }
    assert text_free({"secret": "x"}) == {}


def test_delta_keeps_its_length() -> None:
    e = {
        "type": "delta",
        "req_id": "r",
        "token_id": "t",
        "ts": 1.0,
        "seq": 2,
        "channel": "tool_call",
        "index": 0,
        "call_id": "c0",
        "name": "bash",
        "text": "héllo",
        "extra": "dropped",
    }
    out = text_free(e)
    assert out == {
        "type": "delta",
        "req_id": "r",
        "token_id": "t",
        "ts": 1.0,
        "seq": 2,
        "channel": "tool_call",
        "index": 0,
        "call_id": "c0",
        "name": "bash",
        "chars": 5,
    }


def test_request_start_keeps_sizes_and_ids_only() -> None:
    e = {
        "type": "request_start",
        "req_id": "r",
        "token_id": "t",
        "ts": 1.0,
        "seq": 1,
        "token_label": "key-name",
        "client_ip": "10.0.0.5",
        "model": "qwen",
        "served_name": "qwen",
        "prompt": "flat prompt words",
        "prompt_elided": False,
        "restored": True,
        "future_text": "a key added later, with words",
        "media": [
            {"kind": "image", "media_id": "a" * 16, "mime": "image/png", "chars": 40},
            {"kind": "image", "url": "https://example.test/private-path?q=words"},
            {
                "kind": "image",
                "mime": "image/x-words-the-client-wrote",
                "chars": 9,
                "dropped": "too_large",
            },
            {"kind": "image", "dropped": "count", "count": 2},
        ],
        "prompt_parts": {
            "sys": {"chars": 9, "text": "sys words", "elided": False},
            "tools": {"count": 1, "chars": 30, "names": ["bash"], "text": "tool schema words"},
            "messages": [
                {
                    "i": 0,
                    "role": "assistant",
                    "chars": 20,
                    "text": "assistant words",
                    "reasoning": "thinking words",
                    "elided": False,
                    "tool_calls": [{"id": "c0", "name": "bash", "args": '{"cmd": "ls words"}'}],
                    "calls_omitted": 2,
                    "images": 1,
                },
                {
                    "i": 1,
                    "role": "tool",
                    "chars": 11,
                    "text": "tool result words",
                    "elided": True,
                    "tool_call_id": "c0",
                    "tool_name": "bash",
                    "images": "words in place of a count",
                },
            ],
            "older": {"from": 0, "roles": "us", "chars": [3, 4]},
            "collapsed": 2,
            "omitted": 0,
            "total_chars": 70,
        },
        "session_id": "s",
        "turn": 3,
    }
    out = text_free(e)
    assert "words" not in json.dumps(out)
    assert "prompt" not in out and "client_ip" not in out and "future_text" not in out
    assert out["media"] == [
        {"kind": "image", "media_id": "a" * 16, "mime": "image/png", "chars": 40},
        {"kind": "image"},
        {"kind": "image", "mime": "image/other", "chars": 9, "dropped": "too_large"},
        {"kind": "image", "dropped": "count", "count": 2},
    ]
    assert out["prompt_parts"] == {
        "sys": {"chars": 9},
        "tools": {"count": 1, "chars": 30, "names": ["bash"]},
        "messages": [
            {
                "i": 0,
                "role": "assistant",
                "chars": 20,
                "elided": False,
                "images": 1,
                "calls_omitted": 2,
                "tool_calls": [{"id": "c0", "name": "bash"}],
            },
            {
                "i": 1,
                "role": "tool",
                "chars": 11,
                "elided": True,
                "tool_call_id": "c0",
                "tool_name": "bash",
            },
        ],
        "older": {"from": 0, "roles": "us", "chars": [3, 4]},
        "collapsed": 2,
        "omitted": 0,
        "total_chars": 70,
    }
    for k in (
        "token_label",
        "model",
        "served_name",
        "prompt_elided",
        "session_id",
        "turn",
        "restored",
    ):
        assert out[k] == e[k], k


def test_request_start_is_an_allowlist() -> None:
    e = {"type": "request_start", "req_id": "r", "brand_new_key": "some text the client wrote"}
    assert text_free(e) == {"type": "request_start", "req_id": "r"}


def test_every_golden_start_key_is_known() -> None:
    # A key the proxy publishes today that the allowlist would drop needs a decision.
    known = {"prompt", "client_ip", *IDS, "request_id", "stream", "model", "served_name"}
    known |= {"token_label", "session_id", "turn", "prompt_elided", "prompt_parts", "media"}
    for _c, e in ADMIN_EVENTS:
        if e["type"] == "request_start":
            assert set(e) <= known, set(e) - known


@pytest.mark.parametrize("mime", ["image/png", "image/jpeg", "image/webp", "image/gif"])
def test_a_known_image_mime_is_kept(mime: str) -> None:
    out = text_free({"type": "request_start", "media": [{"kind": "image", "mime": mime}]})
    assert out["media"] == [{"kind": "image", "mime": mime}]


@pytest.mark.parametrize("mime", ["image/svg+xml", "image/password-hunter2", 7, ["image/png"]])
def test_any_other_mime_reads_other(mime: Any) -> None:
    out = text_free({"type": "request_start", "media": [{"kind": "image", "mime": mime}]})
    assert out["media"] == [{"kind": "image", "mime": "image/other"}]


@pytest.mark.parametrize(
    ("sys", "want"),
    [
        (None, None),
        ("a plain system prompt", {"chars": 21}),
        ({"chars": 4, "text": "abcd"}, {"chars": 4}),
    ],
)
def test_sys_is_its_size(sys: Any, want: Any) -> None:
    out = text_free({"type": "request_start", "prompt_parts": {"sys": sys}})
    assert out["prompt_parts"]["sys"] == want


# -- the routes -------------------------------------------------------------------------


def _policy(env: Env, policy: LensPolicy) -> None:
    env.app.state.lens_policy = policy


async def _kept_before_the_upgrade(env: Env) -> str:
    """A kept capture written under ``stored`` (before the upgrade), no longer in memory."""
    await _keep(env, A, True)
    rid = _request(env, A, 0, keep=True)
    await _flush(env)
    _forget_memory(env)
    return rid


async def test_media_is_refused_under_memory_only(env: Env) -> None:
    env.app.state.prompt_lens_media.put("a" * 16, "image/png", PNG_B64)
    path = "/api/admin/prompt-lens/media/" + "a" * 16
    stored = await env.http.get(path, headers=env.admin)
    assert stored.status_code == 200 and stored.content == base64.b64decode(PNG_B64)
    _policy(env, MEMORY)
    r = await env.http.get(path, headers=env.admin)
    assert (r.status_code, r.json()) == (403, {"detail": ADMIN_TEXT_REFUSED})
    env.prompt_lens(False)
    off = await env.http.get(path, headers=env.admin)
    assert (off.status_code, off.json()) == (409, {"detail": DISABLED})


async def test_section_is_refused_under_memory_only_whatever_the_switch(env: Env) -> None:
    rid = _request(env, A, 1, keep=False)
    path = f"/api/admin/prompt-lens/requests/{rid}/section/reply"
    stored = await env.http.get(path, headers=env.admin)
    assert stored.status_code == 200 and SECRET.replace("-0", "-1") in stored.json()["text"]
    _policy(env, MEMORY)
    r = await env.http.get(path, headers=env.admin)
    assert (r.status_code, r.json()) == (403, {"detail": ADMIN_TEXT_REFUSED})
    env.prompt_lens(False)
    off = await env.http.get(path, headers=env.admin)
    assert (off.status_code, off.json()) == (403, {"detail": ADMIN_TEXT_REFUSED})


async def test_kept_sections_from_before_the_upgrade_are_refused(env: Env) -> None:
    rid = await _kept_before_the_upgrade(env)
    path = f"/api/admin/prompt-lens/requests/{rid}/section/prompt"
    stored = await env.http.get(path, headers=env.admin)
    assert stored.status_code == 200 and SECRET in stored.text
    _policy(env, MEMORY)
    for on in (True, False):
        env.prompt_lens(on)
        r = await env.http.get(path, headers=env.admin)
        assert (r.status_code, r.json()) == (403, {"detail": ADMIN_TEXT_REFUSED}), on
    # Off under stored: today's answer, the kept capture.
    _policy(env, STORED)
    r = await env.http.get(path, headers=env.admin)
    assert r.status_code == 200 and r.json()["kept"] is True


async def test_kept_capture_from_before_the_upgrade_is_text_free(env: Env) -> None:
    rid = await _kept_before_the_upgrade(env)
    path = f"/api/admin/prompt-lens/kept/{rid}"
    stored = await env.http.get(path, headers=env.admin)
    assert stored.status_code == 200 and SECRET in stored.text
    _policy(env, MEMORY)
    r = await env.http.get(path, headers=env.admin)
    assert r.status_code == 200, r.text
    body = r.json()
    assert SECRET not in r.text
    assert not any("prompt" in e for e in body["events"])
    assert [e["type"] for e in body["events"]] == ["request_start", "kvsig", "request_end"]
    assert body["events"] == [text_free(e) for e in stored.json()["events"]]
    # Sizes only, as before.
    assert body["sections"] == stored.json()["sections"]
    assert body["sections"]["reply"]["chars"] == len(f"reply {SECRET}")
    # The list is text-free already and unchanged.
    lst = await env.http.get("/api/admin/prompt-lens/kept", headers=env.admin)
    assert lst.status_code == 200 and SECRET not in lst.text
    assert [k["req_id"] for k in lst.json()["kept"]] == [rid]


async def _first_start(env: Env) -> dict[str, Any]:
    """The admin stream's first data frame after a published request_start."""
    r = await env.http.post("/api/auth/sse-ticket", json={"path": STREAM_PATH}, headers=env.admin)
    assert r.status_code == 200, r.text
    async with open_stream(env.app, f"{STREAM_PATH}?ticket={r.json()['ticket']}", {}) as s:
        assert s.status == 200
        _request(env, A, 7, keep=False)

        def start() -> dict[str, Any] | None:
            for block in s.body.decode().split("\n\n"):
                if block.startswith("data: "):
                    frame = json.loads(block[len("data: ") :])
                    if frame.get("type") == "request_start":
                        return dict(frame)
            return None

        await wait_until_async(lambda: start() is not None, timeout_s=30.0, what="request_start")
        got = start()
        assert got is not None
        return got


async def test_stream_is_text_free_under_memory_only(env: Env) -> None:
    _policy(env, MEMORY)
    frame = await _first_start(env)
    assert "prompt" not in frame and "client_ip" not in frame
    assert all("text" not in m for m in frame["prompt_parts"]["messages"])
    assert frame["req_id"] == f"gm-{A}-k-7" and frame["token_id"] == A


async def test_a_restored_start_keeps_its_mark(env: Env) -> None:
    """A reconnect's replay: a live request whose start left the ring comes back first,
    marked ``restored``, and still text-free."""
    _policy(env, MEMORY)
    hub = PromptLensHub(ring_events=2)
    env.app.state.prompt_lens_hub = hub
    hub.publish(
        {
            "type": "request_start",
            "req_id": "gm-live",
            "token_id": A,
            "ts": 1.0,
            "request_id": "req-live",
            "prompt": f"prompt {SECRET}",
            "client_ip": "10.0.0.5",
        }
    )
    for n in range(3):
        hub.publish({"type": "delta", "req_id": "gm-live", "token_id": A, "text": f"{SECRET}{n}"})
    assert not any(e["type"] == "request_start" for e in hub.events())
    r = await env.http.post("/api/auth/sse-ticket", json={"path": STREAM_PATH}, headers=env.admin)
    assert r.status_code == 200, r.text
    async with open_stream(env.app, f"{STREAM_PATH}?ticket={r.json()['ticket']}", {}) as s:
        assert s.status == 200

        def frames() -> list[dict[str, Any]]:
            return [
                json.loads(b[len("data: ") :])
                for b in s.body.decode().split("\n\n")
                if b.startswith("data: ")
            ]

        await wait_until_async(
            lambda: any(f.get("type") == "delta" for f in frames()),
            timeout_s=30.0,
            what="the replayed deltas",
        )
        got = frames()
    start = next(f for f in got if f.get("type") == "request_start")
    assert start["restored"] is True and start["request_id"] == "req-live"
    assert SECRET not in json.dumps(got)


async def test_stream_under_stored_carries_the_prompt(env: Env) -> None:
    frame = await _first_start(env)
    assert frame["prompt"] == f"prompt secret-of-{A}-7"


# -- every admin route, classified for prompt text (F16) -----------------------------------
#
# Every route an admin credential opens -- the ``admin`` and ``session`` buckets of
# app/auth/policy.py, as the auth matrix sorts them (tests/route_buckets.py), plus the Lens
# MCP door -- and every MCP tool an admin is listed is classified in
# tests/unit/lens/admin_text_policy.json, keyed "METHOD /path" or "mcp:<tool>":
#
#   "text-free"    it never returns a key holder's request or reply text;
#   "gated"        under memory-only it is text-free or refuses (403, 404). Name the test
#                  that pins it in GATED_PINS below;
#   "own-content"  it returns the admin's own content (the playground's chats, the guard's
#                  test input), never a key holder's.
#
# A new admin route or tool fails test_every_admin_route_is_classified until it has an
# entry with a "why"; a removed one fails until its entry goes. Read what the route returns
# before you pick: a route that can return a key holder's text under memory-only must be
# gated, with a behavioural test, before it is "gated" here.

POLICY_FILE = Path(__file__).resolve().parents[1] / "lens" / "admin_text_policy.json"
CLASSES = {"text-free", "gated", "own-content"}
#: The buckets an admin credential opens (app/auth/policy.py).
ADMIN_BUCKETS = {"admin", "session", "lens_mcp"}
#: Each gated route and what pins its memory-only behaviour.
GATED_PINS = {
    "GET /api/admin/prompt-lens/media/{media_id}": "test_media_is_refused_under_memory_only",
    "GET /api/admin/prompt-lens/requests/{req_id}/section/{kind}": (
        "test_section_is_refused_under_memory_only_whatever_the_switch"
    ),
    "GET /api/admin/prompt-lens/kept/{req_id}": (
        "test_kept_capture_from_before_the_upgrade_is_text_free"
    ),
    "GET /api/admin/prompt-lens/stream": "test_stream_is_text_free_under_memory_only",
    "GET /api/capture/{request_id}": "test_capture_reads_nothing_under_memory_only",
    "GET /api/models/{model_id}/logs/stream": "test_engine_log_stream_has_no_prompt_under_memory_only",
}


def _policy_file() -> dict[str, dict[str, str]]:
    return dict(json.loads(POLICY_FILE.read_text()))


def _admin_surfaces(app: Any) -> set[str]:
    routes = {
        f"{method} {path}"
        for method, path, _r in route_buckets.endpoints(app)
        if route_buckets.bucket(app, method, path) in ADMIN_BUCKETS
    }
    tools = {
        f"mcp:{name}"
        for name, _t in lens_mcp._listed(
            lens_mcp.Caps(lens=True, engine=True, admin=True, token_id=None)
        )
    }
    return routes | tools


def test_every_admin_route_is_classified(client: Any) -> None:
    policy = _policy_file()
    surfaces = _admin_surfaces(client.app)
    assert sorted(surfaces - set(policy)) == [], "classify these in admin_text_policy.json"
    assert sorted(set(policy) - surfaces) == [], "these are gone: remove them"
    for key, entry in policy.items():
        assert entry["class"] in CLASSES and entry["why"].strip(), key
    gated = {k for k, e in policy.items() if e["class"] == "gated"}
    assert gated == set(GATED_PINS)
    for pin in GATED_PINS.values():
        assert callable(globals().get(pin)), pin
    # The tools an admin is listed: the lens-tagged ones by the registry's tag.
    lens_tools = {lens_mcp._admin_name(t.name) for t in lens_mcp._TOOLS if t.needs == "lens"}
    assert {f"mcp:{n}" for n in lens_tools} <= set(policy)


def test_a_new_admin_route_must_be_classified(client: Any) -> None:
    from fastapi import Depends

    from app.auth.deps import require_jwt

    async def conversations(_user: str = Depends(require_jwt)) -> None:
        return None

    client.app.add_api_route("/api/anything/conversations", conversations, methods=["GET"])
    missing = _admin_surfaces(client.app) - set(_policy_file())
    assert missing == {"GET /api/anything/conversations"}


async def test_capture_reads_nothing_under_memory_only(
    monkeypatch: pytest.MonkeyPatch, tmp_data_dir: Path, migrated_db_template: Path
) -> None:
    """Debug captures written before the upgrade stay unread: no capture store."""
    from tests.unit.proxy.test_prompt_lens_memory_policy import MEMORY as MEMORY_ENV
    from tests.unit.proxy.test_prompt_lens_memory_policy import _admin, _app

    async with _app(monkeypatch, tmp_data_dir, migrated_db_template, MEMORY_ENV) as app:
        assert app.state.capture_store is None
        async with _admin(app) as http:
            r = await http.get("/api/capture/req-before-the-upgrade")
            assert (r.status_code, r.json()) == (404, {"detail": "not captured"})


def test_the_admin_stream_uses_the_projection() -> None:
    # The pointer the compliance pack quotes (Task 8).
    src = Path(__file__).resolve().parents[3] / "app" / "proxy" / "routes_prompt_lens.py"
    assert "text_free(admin_view(" in src.read_text()


async def test_status_names_memory_only_for_the_settings_page(env: Env) -> None:
    from app.lens.text_policy import ADMIN_MEMORY_NOTE

    stored = await env.http.get("/api/admin/prompt-lens/status", headers=env.admin)
    assert stored.status_code == 200
    # Today's body: every field, nulls included, and no note.
    assert set(stored.json()) == {
        "enabled",
        "source",
        "setting",
        "env_var",
        "env_value",
        "last_change",
    }
    _policy(env, MEMORY)
    r = await env.http.get("/api/admin/prompt-lens/status", headers=env.admin)
    assert r.status_code == 200
    assert r.json()["memory_note"] == ADMIN_MEMORY_NOTE
    assert ADMIN_MEMORY_NOTE == "This edition keeps Prompt Lens in memory only."
    assert {k: v for k, v in r.json().items() if k != "memory_note"} == stored.json()


# -- the engine log (GET /api/models/{model_id}/logs/stream) --------------------------------

ENGINE_PROMPT = "engine-log-marker-7f3a"


def _stand_in_engine_log(argv: list[str], version: tuple[int, ...], log: Path) -> None:
    """What a vLLM of ``version`` started with ``argv`` writes to its log for one request:
    the prompt when request logging is on (before 0.10.1 unless --disable-log-requests,
    from 0.10.1 only with --enable-log-requests), else no request text."""
    if version < (0, 10, 1):
        logs_requests = "--disable-log-requests" not in argv
    else:
        logs_requests = "--enable-log-requests" in argv
    lines = ["INFO: Started server process", "INFO: Application startup complete."]
    if logs_requests:
        lines.append(f"INFO: Received request chatcmpl-1: prompt: '{ENGINE_PROMPT}'")
    lines.append('INFO: 127.0.0.1 - "POST /v1/chat/completions HTTP/1.1" 200 OK')
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("\n".join(lines) + "\n")


async def _engine_log_lines(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    pin: str,
    policy: str | None,
    extra_args: tuple[str, ...] = (),
) -> tuple[list[str], str | None]:
    """Load a vLLM row pinned to ``pin`` (with ``extra_args``, as a row stored before the
    upgrade may carry) through the supervisor's normal path under ``policy``. If the load
    starts an engine, the stand-in engine serves one request with the argv it was given.
    Returns the log's backlog read through ``GET /api/models/{id}/logs/stream``, and the
    load's refusal (None when it started)."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock

    from app.auth.stream_registry import StreamRegistry
    from app.lens import text_policy
    from app.models.routes_logs import stream_logs
    from tests.unit.runtime.lmw_sup import Row, make_supervisor, stop_watchers

    if policy is None:
        monkeypatch.delenv(text_policy.ENV, raising=False)
    else:
        monkeypatch.setenv(text_policy.ENV, policy)
    data_dir = tmp_path / policy_dir(policy) / pin
    data_dir.mkdir(parents=True)
    (data_dir / "hf-token").write_text("hf_xxx")
    settings = SimpleNamespace(
        load_max_s=7200.0,
        engine_driver="local",
        data_dir=str(data_dir),
        hf_token_path=str(data_dir / "hf-token"),
        hf_cache_dir=str(data_dir / "hf"),
    )
    sup, _fake = make_supervisor(settings, monkeypatch)
    row = Row("m1", [0])
    # The docker-driver image path: the upstream image of that version.
    row.engine_channel = "cuda-stable"  # type: ignore[attr-defined]
    row.engine_vllm_version = pin  # type: ignore[attr-defined]
    row.extra_args = list(extra_args)  # type: ignore[attr-defined]
    refused: str | None = None
    try:
        await sup.load(row, port=10001)
    except ValueError as exc:
        refused = str(exc)
    finally:
        await stop_watchers()
    spec = sup._driver.spec
    assert (spec is None) == (refused is not None)
    (data_dir / "logs").mkdir(exist_ok=True)
    if spec is not None:
        version = tuple(int(p) for p in pin.lstrip("v").split("."))
        _stand_in_engine_log(spec.argv, version, data_dir / "logs" / "m1.log")

    request = MagicMock()
    request.app.state.settings = SimpleNamespace(data_dir=data_dir)
    request.app.state.stream_registry = StreamRegistry()
    request.is_disconnected = AsyncMock(return_value=True)
    resp = await stream_logs("m1", request, user="admin")
    lines: list[str] = []
    # The caller is gone (is_disconnected), so the stream ends after the backlog.
    async for chunk in resp.body_iterator:
        text = chunk if isinstance(chunk, str) else bytes(chunk).decode()
        if text.startswith("data: "):
            lines.append(json.loads(text[len("data: ") :])["line"])
    return lines, refused


def policy_dir(policy: str | None) -> str:
    return "stored" if policy is None else policy.replace(":", "-")


@pytest.mark.parametrize("pin", ["v0.10.0", "v0.32.0"])
async def test_engine_log_stream_has_no_prompt_under_memory_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pin: str
) -> None:
    """Under memory-only an engine started through the normal load path has request
    logging off (before vLLM 0.10.1 the supervisor's argv says --disable-log-requests),
    so the engine log an admin streams holds no prompt text."""
    lines, refused = await _engine_log_lines(monkeypatch, tmp_path, pin, "holder-memory:900")
    assert refused is None
    assert lines and not any(ENGINE_PROMPT in line for line in lines), lines
    # A row stored before the upgrade with request logging on: refused at load, so no
    # engine starts and the stream holds no prompt text.
    lines, refused = await _engine_log_lines(
        monkeypatch, tmp_path / "stored-row", pin, "holder-memory:900", ("--enable-log-requests",)
    )
    assert refused is not None and refused.startswith("--enable-log-requests is not allowed")
    assert not any(ENGINE_PROMPT in line for line in lines), lines


async def test_engine_log_stream_under_stored_is_unchanged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The control: under stored the same pre-0.10.1 engine logs the prompt, as today."""
    lines, _ = await _engine_log_lines(monkeypatch, tmp_path, "v0.10.0", None)
    assert any(ENGINE_PROMPT in line for line in lines), lines
    # ...and a v0.32.0 row with request logging turned on logs it too.
    lines, refused = await _engine_log_lines(
        monkeypatch, tmp_path / "on", "v0.32.0", None, ("--enable-log-requests",)
    )
    assert refused is None
    assert any(ENGINE_PROMPT in line for line in lines), lines
