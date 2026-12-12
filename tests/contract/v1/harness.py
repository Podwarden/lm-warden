"""The /v1 data-plane harness: one engine server with one fake model, and the case player.

``open_dataplane`` starts an engine server of the contract target (lmw only: slice 1 is done)
with the fixed kvsig network key seeded into its data dir before boot, loads the fake model
``contract-v1`` (``hf_repo`` ``contract/contract-v1``, with the ``_tokenizer/`` files in its
snapshot) on GPU 0 and points the alias ``contract-alias`` at it. The fake engine runs in script
mode (tests/fakes/fake_vllm.py): a case posts its ``engine.jsonl`` to the engine's port before it
sends anything, and reads back what the engine received.

``play_case`` plays one golden case (tests/contract/v1/goldens.py) on a fresh key and returns
what a client, the engine, the database and (a ``lens`` case) the two Prompt Lens streams saw,
for ``normalise``. Both the contract tests and
tests/fixtures/dataplane/generate.py use it, so a golden is recorded and checked the same way.

Flake rules (the S2-0 plan's): no elapsed-time assertion, ordering by engine gates, every poll
has a deadline of at least 30 s and reports the last state it saw, database reads are
synchronous read-only ``sqlite3`` (one SELECT per poll, closed after each), and no new free-port
helper: the engine port comes from lmw's pool.
"""

from __future__ import annotations

import base64
import json
import queue
import secrets
import socket
import sqlite3
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx
import pytest
from tokenizers import Tokenizer

from tests.contract.conftest import (
    NEEDS_LMW_REASON,
    EngineServer,
    contract_target,
    start_engine_server,
)
from tests.contract.test_engine_spawn import Engines, FakeModel
from tests.contract.v1.goldens import DATAPLANE, CaseSpec, case_names, load_case

#: The kvsig network key every data-plane server boots with: 32 bytes 0x40..0x5f.
NETWORK_KEY_HEX = bytes(range(0x40, 0x60)).hex()
#: app/kvsig_layer/keys.py's KEY_FILENAME, next to the database.
NETWORK_KEY_FILE = "kvsig_network_key"
MODEL_NAME = "contract-v1"
ALIAS_NAME = "contract-alias"
TOKENIZER_DIR = DATAPLANE / "_tokenizer"
#: app/proxy/tokenizers.py's _CHARS_PER_TOKEN, restated (no app/ import): the proxy's estimate
#: for a model with no tokenizer is ``max(1, len(text) // CHARS_PER_TOKEN)``.
CHARS_PER_TOKEN = 4


def tokenizer() -> Tokenizer:
    """The cases' WordLevel tokenizer (``contract-v1``'s), as the proxy loads it."""
    return Tokenizer.from_file(str(TOKENIZER_DIR / "tokenizer.json"))


def cases_on(server: str) -> list[str]:
    """The golden cases recorded on ``server`` (``main`` or ``tuned``), sorted."""
    return [c for c in case_names() if load_case(c).server == server]


#: Every poll's deadline (the flake rules' floor).
DEADLINE_S = 30.0
POLL_S = 0.2
#: The client's read timeout: a case that hangs fails instead of wedging the run.
CLIENT_TIMEOUT_S = 60.0
#: TokenCreate's fields (app/tokens/routes_api.py). A case's other key settings are
#: update-only and go in a PATCH after the create.
CREATE_FIELDS = frozenset(
    {
        "expires_in_days",
        "priority",
        "anthropic_relay",
        "thinking_policy",
        "guard",
        "prompt_lens",
        "engine_facts",
        "reasoning_budget",
        "reasoning_budget_mode",
    }
)
#: The tuned server's environment (the ``tuned_dp`` fixture).
TUNED_ENV = {
    "VW_RUNAWAY_MODE": "enforce",
    "VW_RUNAWAY_THINK_BUDGET": "16",
    "VW_UPSTREAM_IDLE_S": "5",
}


class TmpDirs(Protocol):
    """pytest's ``tmp_path_factory``, or ``TempfileDirs`` outside pytest (generate.py)."""

    def mktemp(self, name: str) -> Path: ...


class TempfileDirs:
    """``TmpDirs`` over ``tempfile``: fresh directories under ``root``."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def mktemp(self, name: str) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix=f"{name}-", dir=self.root))


@dataclass(frozen=True)
class Key:
    id: str
    secret: str
    #: ``{"Authorization": "Bearer <secret>"}``.
    headers: dict[str, str]


@dataclass(frozen=True)
class DataPlane:
    es: EngineServer
    engines: Engines
    model: FakeModel
    engine_port: int
    base: str
    #: The admin's ``Authorization``.
    admin: dict[str, str]
    db: Path


@dataclass(frozen=True)
class EngineRequest:
    """One request the fake engine received, as it received it."""

    method: str
    path: str
    headers: list[tuple[str, str]]
    body: bytes
    #: The 1-based case step that caused it (``play_case`` reads the engine after each step).
    step: int = 1


@dataclass
class Step:
    """What the client saw for one step of a case."""

    status: int
    #: As received: original case and order.
    headers: list[tuple[str, str]]
    body: bytes
    #: ``X-LMW-Request-Id``, when the response carried one.
    request_id: str | None
    #: ``"incomplete"`` when the server closed the connection before the body's end (a
    #: chunked body with no last chunk); ``body`` is then what arrived before it.
    body_end: str | None = None
    #: The ids of the step's history rows: ``[request_id]``, or for a step whose answer
    #: carried no id, the rows found by the case's key (``rows_without_request_id``).
    row_ids: list[str] = field(default_factory=list)


@dataclass
class Recorded:
    steps: list[Step]
    engine: list[EngineRequest]
    history: list[dict[str, Any]]
    #: A ``lens`` case's Prompt Lens events, ``{"view": "holder" | "admin", "event": {...}}``:
    #: every holder event in arrival order, then every admin event in arrival order, as sent
    #: (``progress``, ``ring`` and the holder's per-connection ``seq`` included).
    lens: list[dict[str, Any]]
    #: The case's key id and the model row id, which ``normalise`` names ``<key:1>``/``<model:1>``.
    key_id: str | None = None
    model_id: str | None = None
    #: A ``lens_sections`` case: kind -> ``{"status", "body"}`` of the key holder's
    #: ``GET /api/me/prompt-lens/requests/{req_id}/section/{kind}``, every kind.
    sections: dict[str, Any] | None = None
    #: A ``keep_captures`` case: the key holder's ``kept`` list and ``kept/{req_id}``
    #: (``{"list", "capture"}``), the admin's ``kept/{req_id}``, and how many
    #: ``prompt_lens_kept`` rows the key has.
    kept: dict[str, Any] | None = None
    kept_admin: dict[str, Any] | None = None
    kept_rows: int | None = None


def seed_network_key(data_dir: Path) -> None:
    """Writes the fixed network key where the server reads it at boot (``v1:<hex>``)."""
    path = data_dir / NETWORK_KEY_FILE
    path.write_text(f"v1:{NETWORK_KEY_HEX}\n")
    path.chmod(0o600)


def tokenizer_files() -> dict[str, bytes]:
    """The ``_tokenizer/`` files generate.py writes, for the model's snapshot."""
    if not TOKENIZER_DIR.is_dir():
        raise RuntimeError(f"{TOKENIZER_DIR} is missing: run make dataplane-goldens to write it")
    return {p.name: p.read_bytes() for p in sorted(TOKENIZER_DIR.iterdir()) if p.is_file()}


def check_identity(port: int, identity: str) -> None:
    """The engine answering on ``port`` is the one this server started.

    Every lmw hands out engine ports from the same fixed range, lowest first, and a load is
    ``loaded`` once *something* healthy answers on its port: a second server's engine could be
    crossed with the first's silently. Both serve ``contract-v1``, so only a per-server token
    tells them apart."""
    r = httpx.get(f"http://127.0.0.1:{port}/_fake/identity", timeout=DEADLINE_S)
    got = r.json().get("identity") if r.status_code == 200 else None
    assert got == identity, (
        f"the engine on port {port} is not this server's (identity {got!r}, want {identity!r}): "
        "another data-plane or engine server holds the port"
    )


@contextmanager
def open_dataplane(tmp: TmpDirs, extra_env: dict[str, str] | None = None) -> Iterator[DataPlane]:
    """An engine server with ``contract-v1`` loaded and ``contract-alias`` on it. Only one may
    run at a time (see ``check_identity``): ``Switcher`` and generate.py open them in turn."""
    if contract_target() != "lmw":
        pytest.skip(NEEDS_LMW_REASON)
    files = tokenizer_files()
    identity = secrets.token_hex(8)
    with start_engine_server(
        "lmw",
        tmp,  # type: ignore[arg-type]  # only mktemp is used
        extra_env,
        seed=seed_network_key,
    ) as es:
        engines = Engines(es)
        try:
            model = engines.model(name=MODEL_NAME, snapshot_files=files, identity=identity)
            port = engines.load(model)
            check_identity(port, identity)
            base = es.server.base_url
            r = httpx.post(
                f"{base}/api/aliases",
                json={"name": ALIAS_NAME, "targets": [model.id]},
                headers=es.headers,
                timeout=DEADLINE_S,
            )
            assert r.status_code == 201, (r.status_code, r.text)
            assert es.server.data_dir is not None
            yield DataPlane(
                es=es,
                engines=engines,
                model=model,
                engine_port=port,
                base=base,
                admin=es.headers,
                db=es.server.data_dir / "vllm-warden.db",
            )
        finally:
            engines.cleanup()


#: A second model with no tokenizer files in its snapshot: the proxy's token counts for it
#: fall back to the character estimate. On GPU 1, so ``contract-v1`` keeps GPU 0. Its engine
#: answers no ``/tokenize`` (knob ``tokenize=False``), so after #369's engine fallback it still
#: pins "the engine cannot count" rather than whatever the fake's default happens to be.
NOTOK_NAME = "contract-v1-notok"
#: The extra models a case may name in ``request.json`` ``models``: served name -> (GPUs,
#: shim knobs).
EXTRA_MODELS: dict[str, tuple[tuple[int, ...], dict[str, Any]]] = {
    NOTOK_NAME: ((1,), {"tokenize": False}),
}


@contextmanager
def extra_model(dp: DataPlane, name: str) -> Iterator[FakeModel]:
    """Loads extra model ``name`` (no tokenizer files) beside ``contract-v1``, checks that its
    engine is this server's, and force-unloads it on exit (back to ``pulled``), so its GPUs are
    free for whatever runs next."""
    if name not in EXTRA_MODELS:
        raise ValueError(f"unknown extra model {name!r}; known: {sorted(EXTRA_MODELS)}")
    identity = secrets.token_hex(8)
    gpus, knobs = EXTRA_MODELS[name]
    model = dp.engines.model(name=name, gpus=gpus, identity=identity, **knobs)
    try:
        port = dp.engines.load(model)
        check_identity(port, identity)
        _EXTRA_PORTS[model.id] = port
        yield model
    finally:
        _EXTRA_PORTS.pop(model.id, None)
        dp.engines.unload(model, force=True)
        dp.engines.wait_status(model, "pulled")


#: Model row id -> engine port of each loaded ``extra_model``.
_EXTRA_PORTS: dict[str, int] = {}


def extra_engine_port(model: FakeModel) -> int:
    """The engine port of a model ``extra_model`` has loaded (for ``engine_script(port=…)``)."""
    if model.id not in _EXTRA_PORTS:
        raise ValueError(f"{model.name} is not a loaded extra model")
    return _EXTRA_PORTS[model.id]


@contextmanager
def extra_models(dp: DataPlane, names: tuple[str, ...]) -> Iterator[list[FakeModel]]:
    """``extra_model`` for each of ``names`` (a case's ``models``), in order."""
    with ExitStack() as stack:
        yield [stack.enter_context(extra_model(dp, n)) for n in names]


#: Each ``request.json`` ``server``'s environment.
SERVERS: dict[str, dict[str, str]] = {
    "main": {},
    "tuned": TUNED_ENV,
    "lens_memory": {"VW_CONTENT_LOG_ENABLED": "1"},
}


def open_server(tmp: TmpDirs, server: str) -> AbstractContextManager[DataPlane]:
    """The data-plane server a case's ``server`` names (the fixtures and generate.py)."""
    return open_dataplane(tmp, SERVERS[server] or None)


class Switcher:
    """At most one data-plane server alive: ``get`` closes the open one before it opens
    another, as generate.py records the server kinds in turn. Two alive at once would share
    engine port 10000 (see ``check_identity``)."""

    def __init__(self, tmp: TmpDirs) -> None:
        self.tmp = tmp
        self.kind: str | None = None
        self._stack: ExitStack | None = None
        self._dp: DataPlane | None = None

    def get(self, server: str) -> DataPlane:
        if self.kind != server or self._dp is None:
            self.close()
            stack = ExitStack()
            self._dp = stack.enter_context(open_server(self.tmp, server))
            self._stack, self.kind = stack, server
        return self._dp

    def close(self) -> None:
        if self._stack is not None:
            stack, self._stack, self._dp, self.kind = self._stack, None, None, None
            stack.close()


# --- keys -----------------------------------------------------------------------------------


def make_key(dp: DataPlane, name: str, **settings: Any) -> Key:
    """A fresh key: ``POST /api/tokens`` with the create fields, then a ``PATCH`` with the
    update-only ones (when there are any)."""
    create = {k: v for k, v in settings.items() if k in CREATE_FIELDS}
    update = {k: v for k, v in settings.items() if k not in CREATE_FIELDS}
    r = httpx.post(
        f"{dp.base}/api/tokens", json={"name": name, **create}, headers=dp.admin, timeout=DEADLINE_S
    )
    assert r.status_code == 201, (r.status_code, r.text)
    body = r.json()
    if update:
        p = httpx.patch(
            f"{dp.base}/api/tokens/{body['id']}", json=update, headers=dp.admin, timeout=DEADLINE_S
        )
        assert p.status_code == 200, (p.status_code, p.text)
    secret = body["plaintext"]
    return Key(id=body["id"], secret=secret, headers={"Authorization": f"Bearer {secret}"})


def allow_models(dp: DataPlane, key: Key, names: list[str]) -> None:
    """Sets ``key``'s allow-list (``api_tokens.allowed_models``, a CSV) to ``names``.

    No API writes the column today: ``TokenCreate``/``TokenUpdate``
    (app/tokens/routes_api.py:95-123, 135-178) do not carry it, and pydantic ignores an
    unknown field, so a ``make_key(..., allowed_models=...)`` would be a silent no-op. The
    one write here is what ``TokenRepo.create`` stores (app/db/repos/tokens.py:286), made
    BEFORE the key is first presented: ``require_bearer`` caches a row only once it has looked
    it up (app/proxy/auth.py:101-111), so the proxy reads the restricted row. The admin API
    reads it back, so a write that did not land fails here, not in the test."""
    conn = sqlite3.connect(f"file:{dp.db}?mode=rw", uri=True, timeout=30)
    try:
        with conn:
            conn.execute(
                "UPDATE api_tokens SET allowed_models = ? WHERE id = ?", (",".join(names), key.id)
            )
    finally:
        conn.close()
    r = httpx.get(f"{dp.base}/api/tokens/{key.id}", headers=dp.admin, timeout=DEADLINE_S)
    assert r.status_code == 200, (r.status_code, r.text)
    assert r.json()["allowed_models"] == names, r.json()["allowed_models"]


def wire(body: Any) -> bytes:
    """Starlette's ``JSONResponse`` rendering of ``body`` (compact, UTF-8)."""
    return json.dumps(
        body, ensure_ascii=False, allow_nan=False, indent=None, separators=(",", ":")
    ).encode()


def call(
    dp: DataPlane,
    method: str,
    path: str,
    headers: dict[str, str] | None = None,
    body: Any = None,
    content: bytes | None = None,
) -> httpx.Response:
    """One plain request to the data-plane server (no redirect following)."""
    with httpx.Client(base_url=dp.base, timeout=CLIENT_TIMEOUT_S, follow_redirects=False) as c:
        if body is not None:
            content = json.dumps(body, separators=(",", ":")).encode()
            headers = {"Content-Type": "application/json", **(headers or {})}
        return c.request(method, path, headers=headers, content=content)


# --- the fake engine --------------------------------------------------------------------------


def _engine(dp: DataPlane, path: str, port: int | None = None) -> str:
    return f"http://127.0.0.1:{dp.engine_port if port is None else port}{path}"


def engine_script(dp: DataPlane, jsonl: str, port: int | None = None) -> None:
    """Replaces the engine's response queue with ``jsonl`` (empty: clears it). ``port``: an
    ``extra_engine_port`` instead of ``contract-v1``'s engine."""
    r = httpx.post(
        _engine(dp, "/_fake/script", port), content=jsonl.encode("utf-8"), timeout=DEADLINE_S
    )
    assert r.status_code == 200, (r.status_code, r.text)


#: A non-stream chat completion answer: ``json_script``'s default.
JSON_REPLY = {
    "id": "chatcmpl-fake-auth",
    "object": "chat.completion",
    "created": 1700000000,
    "model": MODEL_NAME,
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "logprobs": None,
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 9, "total_tokens": 10, "completion_tokens": 1},
}


def json_script(reply: dict[str, Any] = JSON_REPLY) -> str:
    """One non-stream 200 JSON answer, as engine.jsonl text."""
    head = {"status": 200, "headers": [["content-type", "application/json"]]}
    write = {"write": json.dumps(reply, separators=(",", ":"))}
    return json.dumps(head) + "\n" + json.dumps(write) + "\n"


def engine_requests(dp: DataPlane, clear: bool = True) -> list[EngineRequest]:
    """What the engine received on its completion routes, oldest first. The fake records a
    request before it answers, so every request a client has an answer for is here."""
    r = httpx.get(_engine(dp, "/_fake/requests"), timeout=DEADLINE_S)
    assert r.status_code == 200, (r.status_code, r.text)
    out = [
        EngineRequest(
            method=e["method"],
            path=e["path"],
            headers=[(k, v) for k, v in e["headers"]],
            body=base64.b64decode(e["body_b64"]),
        )
        for e in r.json()
    ]
    if clear:
        c = httpx.post(_engine(dp, "/_fake/requests/clear"), timeout=DEADLINE_S)
        assert c.status_code == 200, (c.status_code, c.text)
    return out


def wait_engine_disconnected(dp: DataPlane, index: int = 0) -> None:
    """Polls (30 s) until the engine's record ``index`` (oldest first, not cleared) says the
    proxy closed that request's connection. The fake marks it only for a held response
    (``hang``/``stall``) whose connection closes (tests/fakes/fake_vllm.py)."""
    deadline = time.monotonic() + DEADLINE_S
    last: Any = None
    while True:
        r = httpx.get(_engine(dp, "/_fake/requests"), timeout=DEADLINE_S)
        assert r.status_code == 200, (r.status_code, r.text)
        reqs = r.json()
        last = [{"path": e["path"], "disconnected": e.get("disconnected")} for e in reqs]
        if len(reqs) > index and reqs[index].get("disconnected"):
            return
        if time.monotonic() > deadline:
            raise AssertionError(
                f"the engine connection of request {index} was not closed in {DEADLINE_S:.0f} s; "
                f"engine records: {last}"
            )
        time.sleep(POLL_S)


def release(dp: DataPlane, n: int = 1) -> None:
    """Opens ``n`` engine gates."""
    r = httpx.post(_engine(dp, "/_fake/release"), json={"n": n}, timeout=DEADLINE_S)
    assert r.status_code == 200, (r.status_code, r.text)


# --- the database (read-only, synchronous, one SELECT per poll) ------------------------------


def db_select(db: Path, sql: str, args: tuple[Any, ...]) -> list[sqlite3.Row]:
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=30)
    try:
        conn.row_factory = sqlite3.Row
        return conn.execute(sql, args).fetchall()
    finally:
        conn.close()


def history_row(dp: DataPlane, request_id: str, timeout_s: float = DEADLINE_S) -> dict[str, Any]:
    """The request's history row, polled until the writer's batch (every 1 s) has it."""
    timeout_s = max(timeout_s, DEADLINE_S)
    deadline = time.monotonic() + timeout_s
    while True:
        rows = db_select(dp.db, "SELECT * FROM request_history WHERE id = ?", (request_id,))
        if rows:
            return dict(rows[0])
        if time.monotonic() > deadline:
            last = db_select(
                dp.db, "SELECT id FROM request_history ORDER BY finished_at DESC LIMIT 5", ()
            )
            raise AssertionError(
                f"no history row {request_id} after {timeout_s}s; "
                f"the newest rows: {[r['id'] for r in last]}"
            )
        time.sleep(POLL_S)


def table_columns(dp: DataPlane, table: str) -> list[str]:
    """``PRAGMA table_info(<table>)``'s column names, in table order (one read)."""
    if not table.isidentifier():
        raise ValueError(f"not a table name: {table!r}")
    return [str(r["name"]) for r in db_select(dp.db, f"PRAGMA table_info({table})", ())]


def token_counters(dp: DataPlane, token_id: str) -> list[dict[str, Any]]:
    """Every ``counters`` row of the key, whatever the model (one read)."""
    rows = db_select(
        dp.db,
        "SELECT model_id, requests, prompt_tokens, completion_tokens FROM counters "
        "WHERE token_id = ? ORDER BY model_id",
        (token_id,),
    )
    return [dict(r) for r in rows]


def _counters(dp: DataPlane, model_id: str, token_id: str) -> tuple[int, int, int] | None:
    """``(requests, prompt_tokens, completion_tokens)`` of the pair, or None. One read: the
    ledger flushes every 1 s, so a test reads through ``wait_counters``."""
    rows = db_select(
        dp.db,
        "SELECT requests, prompt_tokens, completion_tokens FROM counters "
        "WHERE model_id = ? AND token_id = ?",
        (model_id, token_id),
    )
    if not rows:
        return None
    r = rows[0]
    return (int(r[0]), int(r[1]), int(r[2]))


def wait_counters(dp: DataPlane, model_id: str, token_id: str, want: tuple[int, int, int]) -> None:
    """Polls ``_counters`` until the pair reads ``want`` (30 s), reporting the last read."""
    deadline = time.monotonic() + DEADLINE_S
    last: tuple[int, int, int] | None = None
    while True:
        last = _counters(dp, model_id, token_id)
        if last == want:
            return
        if time.monotonic() > deadline:
            raise AssertionError(
                f"counters of key {token_id} on {model_id}: want {want}, the last read {last}"
            )
        time.sleep(POLL_S)


# --- Prompt Lens -------------------------------------------------------------------------------

#: The two views ``play_case`` records a ``lens`` case in, in ``lens.jsonl``'s order.
LENS_VIEWS: tuple[Literal["holder", "admin"], ...] = ("holder", "admin")
#: The key holder's sign-in, ticket and stream (app/stats/routes_forest.py:147,
#: app/tokens/routes_me_prompt_lens.py:162-207).
FOREST_LOGIN = "/api/forest/login"
ME_LENS = "/api/me/prompt-lens"
#: The admin's ticket and stream (app/auth/routes.py:182, app/proxy/routes_prompt_lens.py).
SSE_TICKET = "/api/auth/sse-ticket"
ADMIN_LENS = "/api/admin/prompt-lens"
#: Every section kind (app/proxy/prompt_lens_sections.py ``SectionKind``).
SECTION_KINDS = ("thinking", "reply", "tool_calls", "tool_results", "prompt")
#: Put on a reader's queue when its stream has ended, for whatever reason.
_STREAM_ENDED: Any = object()


class LensReader:
    """One Prompt Lens stream, read on a daemon thread into a queue.

    ``holder``: the key's own stream. The key signs in (``POST /api/forest/login``, bearer =
    the key), mints a ticket (``POST /api/me/prompt-lens/ticket``) and opens
    ``GET /api/me/prompt-lens/stream?ticket=`` with no credential header (one is refused
    there). ``admin``: ``POST /api/auth/sse-ticket`` with the admin's session, then
    ``GET /api/admin/prompt-lens/stream?ticket=&token_ids=<key id>``.

    The constructor returns once the stream has sent its ``: connected`` comment: the hub
    subscribes the stream before that first frame (app/proxy/prompt_lens_stream.py), so every
    event published afterwards reaches this reader. ``headers`` is the view's credential for
    its other reads (the holder's forest sign-in; the admin's session). ``close`` shuts the
    socket down, which ends the blocking read at once, and joins the thread."""

    def __init__(self, dp: DataPlane, view: Literal["holder", "admin"], key: Key) -> None:
        self.view = view
        if view == "holder":
            r = httpx.post(f"{dp.base}{FOREST_LOGIN}", headers=key.headers, timeout=DEADLINE_S)
            assert r.status_code == 200, ("forest login", r.status_code, r.text)
            self.headers = {"Authorization": f"Bearer {r.json()['token']}"}
            t = httpx.post(f"{dp.base}{ME_LENS}/ticket", headers=self.headers, timeout=DEADLINE_S)
            assert t.status_code == 200, ("holder ticket", t.status_code, t.text)
            path, params = f"{ME_LENS}/stream", {"ticket": t.json()["ticket"]}
        elif view == "admin":
            self.headers = dict(dp.admin)
            path = f"{ADMIN_LENS}/stream"
            t = httpx.post(
                f"{dp.base}{SSE_TICKET}", json={"path": path}, headers=dp.admin, timeout=DEADLINE_S
            )
            assert t.status_code == 200, ("admin ticket", t.status_code, t.text)
            params = {"ticket": t.json()["ticket"], "token_ids": key.id}
        else:
            raise ValueError(f"unknown view {view!r}")
        self._queue: queue.Queue[Any] = queue.Queue()
        self._received: list[dict[str, Any]] = []
        self._ended = False
        self._connected = threading.Event()
        self._closing = threading.Event()
        self._sock: socket.socket | None = None
        self._failure: str | None = None
        self._thread = threading.Thread(
            target=self._run, args=(dp.base, path, params), name=f"lens-{view}", daemon=True
        )
        self._thread.start()
        if not self._connected.wait(DEADLINE_S) or self._failure is not None:
            failure = self._failure or f"no ': connected' in {DEADLINE_S:.0f} s"
            opened = AssertionError(f"the {view} Prompt Lens stream did not open: {failure}")
            try:
                self.close()
            except AssertionError as stuck:
                # A hung connect has no socket to shut down yet: the open failure stays
                # the one reported, with the stuck reader chained to it.
                raise opened from stuck
            raise opened

    def _run(self, base: str, path: str, params: dict[str, str]) -> None:
        try:
            timeout = httpx.Timeout(DEADLINE_S, read=None)  # a quiet stream is not an error
            with (
                httpx.Client(base_url=base, timeout=timeout) as c,
                c.stream("GET", path, params=params) as r,
            ):
                if r.status_code != 200:
                    self._failure = f"{r.status_code} {r.read()!r}"
                    return
                stream = r.extensions.get("network_stream")
                self._sock = stream.get_extra_info("socket") if stream is not None else None
                if self._sock is None:
                    self._failure = "no socket to shut down on close"
                    return
                for line in r.iter_lines():
                    if line == ": connected":
                        self._connected.set()
                    elif line.startswith("data: "):
                        self._queue.put(json.loads(line[len("data: ") :]))
        except Exception as exc:  # noqa: BLE001 -- reported by the reading test
            if not self._closing.is_set():
                self._failure = f"{type(exc).__name__}: {exc}"
        finally:
            self._connected.set()
            self._queue.put(_STREAM_ENDED)

    def _take(self, timeout: float) -> bool:
        """Moves one queued event (waiting up to ``timeout``) to ``_received``; False when
        none came or the stream has ended."""
        if self._ended:
            return False
        try:
            item = self._queue.get(timeout=timeout)
        except queue.Empty:
            return False
        if item is _STREAM_ENDED:
            self._ended = True
            return False
        self._received.append(item)
        return True

    def events(self) -> list[dict[str, Any]]:
        """Every event received so far, in arrival order."""
        while self._take(0):
            pass
        return list(self._received)

    def events_until_end(
        self, request_id: str, timeout_s: float = DEADLINE_S
    ) -> list[dict[str, Any]]:
        """The events of the request whose ``X-LMW-Request-Id`` is ``request_id``, in arrival
        order, once its ``request_end`` has arrived (its ``request_start`` names the request
        id; every event of it carries the start's ``req_id``). Polls the queue for at least
        30 s and reports what it saw."""
        deadline = time.monotonic() + max(timeout_s, DEADLINE_S)
        while True:
            self.events()
            lens_id = next(
                (
                    e.get("req_id")
                    for e in self._received
                    if e.get("type") == "request_start" and e.get("request_id") == request_id
                ),
                None,
            )
            mine = [e for e in self._received if lens_id is not None and e.get("req_id") == lens_id]
            if any(e.get("type") == "request_end" for e in mine):
                return mine
            left = deadline - time.monotonic()
            if self._ended or left <= 0:
                seen = [(e.get("type"), e.get("req_id")) for e in self._received]
                raise AssertionError(
                    f"no {self.view} request_end for request {request_id} "
                    f"({'the stream ended: ' + str(self._failure) if self._ended else 'timed out'}); "
                    f"events seen: {seen}"
                )
            self._take(min(left, POLL_S))

    def close(self) -> None:
        """Ends the stream: shuts the socket down (the blocked read returns) and joins."""
        self._closing.set()
        if self._sock is not None:
            try:
                self._sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        self._thread.join(DEADLINE_S)
        if self._thread.is_alive():
            raise AssertionError(f"the {self.view} Prompt Lens reader did not stop")

    def __enter__(self) -> LensReader:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def kept_rows(dp: DataPlane, token_id: str) -> int:
    """How many ``prompt_lens_kept`` rows the key has (one read)."""
    rows = db_select(dp.db, "SELECT COUNT(*) FROM prompt_lens_kept WHERE token_id = ?", (token_id,))
    return int(rows[0][0])


def wait_kept_rows(dp: DataPlane, token_id: str, n: int) -> int:
    """Polls (30 s) until the key has at least ``n`` kept rows; returns the count then.

    The kept writer is a background task with a queue per key (app/proxy/prompt_lens_kept.py
    ``KeptCaptures``), fed at the request's ``request_end``, so the row lands some time after
    the end event: polled, never read once."""
    deadline = time.monotonic() + DEADLINE_S
    while True:
        got = kept_rows(dp, token_id)
        if got >= n:
            return got
        if time.monotonic() > deadline:
            raise AssertionError(
                f"the key {token_id} has {got} prompt_lens_kept rows after {DEADLINE_S:.0f} s, "
                f"want {n}"
            )
        time.sleep(POLL_S)


def _json_reply(r: httpx.Response) -> dict[str, Any]:
    try:
        body: Any = r.json()
    except ValueError:
        body = {"text": r.text}
    return {"status": r.status_code, "body": body}


def _record_lens(
    dp: DataPlane, spec: CaseSpec, key: Key, rec: Recorded, readers: list[LensReader]
) -> None:
    """A ``lens`` case's Lens reads, after its steps and history rows: each view's events
    until every step's ``request_end``, then the sections (``lens_sections``) and the kept
    capture (a ``keep_captures`` key) of the case's one request."""
    lens_ids: list[str] = []
    for st in rec.steps:
        if st.request_id is None:
            continue
        for reader in readers:
            mine = reader.events_until_end(st.request_id)
            if reader.view == "holder":
                lens_ids.append(str(mine[0]["req_id"]))
    rec.lens = [{"view": r.view, "event": e} for r in readers for e in r.events()]
    holder = next(r for r in readers if r.view == "holder")
    wants_kept = bool(spec.key.get("keep_captures"))
    if (spec.lens_sections or wants_kept) and len(lens_ids) != 1:
        raise ValueError(f"{spec.name}: sections and kept reads need exactly one Lens request")
    if spec.lens_sections:
        rec.sections = {
            kind: _json_reply(
                httpx.get(
                    f"{dp.base}{ME_LENS}/requests/{lens_ids[0]}/section/{kind}",
                    headers=holder.headers,
                    timeout=DEADLINE_S,
                )
            )
            for kind in SECTION_KINDS
        }
    if wants_kept:
        wait_kept_rows(dp, key.id, 1)

        def get(path: str, headers: dict[str, str]) -> dict[str, Any]:
            return _json_reply(httpx.get(f"{dp.base}{path}", headers=headers, timeout=DEADLINE_S))

        rec.kept = {
            "list": get(f"{ME_LENS}/kept", holder.headers),
            "capture": get(f"{ME_LENS}/kept/{lens_ids[0]}", holder.headers),
        }
        rec.kept_admin = get(f"{ADMIN_LENS}/kept/{lens_ids[0]}", dp.admin)
        rec.kept_rows = kept_rows(dp, key.id)


# --- playing a case ---------------------------------------------------------------------------


def _request_bytes(step: dict[str, Any]) -> bytes:
    if "body_raw" in step:
        return str(step["body_raw"]).encode("utf-8")
    # Compact and UTF-8, so a body Python re-serialises (json.dumps defaults: ", ", ": ",
    # \\u escapes) is told apart from one it passes through.
    return json.dumps(step.get("body", {}), separators=(",", ":"), ensure_ascii=False).encode()


def _headers(key: Key, step: dict[str, Any]) -> dict[str, str]:
    """The key's credential, then the step's headers (a null value removes one).

    ``auth`` says where the key goes: ``"bearer"`` (the default, ``Authorization: Bearer``)
    or ``"x-api-key"`` (the Anthropic SDKs' header, read on the Anthropic routes only)."""
    auth = step.get("auth", "bearer")
    if auth == "bearer":
        out = dict(key.headers)
    elif auth == "x-api-key":
        out = {"x-api-key": key.secret}
    else:
        raise ValueError(f"unknown auth {auth!r}")
    for k, v in step.get("headers", {}).items():
        for existing in [e for e in out if e.lower() == k.lower()]:
            del out[existing]
        if v is not None:
            out[k] = v
    if not any(k.lower() == "content-type" for k in out) and ("body" in step or "body_raw" in step):
        out["Content-Type"] = "application/json"
    return out


def send_step(client: httpx.Client, key: Key, step: dict[str, Any]) -> Step:
    """Sends one ``request.json`` step and reads its answer as ``stream_read`` says."""
    mode = step.get("stream_read", "all")
    limit: int | None = None
    if mode.startswith("disconnect_after_bytes:"):
        limit = int(mode.split(":", 1)[1])
    elif mode != "all":
        raise ValueError(f"unknown stream_read {mode!r}")
    with client.stream(
        step.get("method", "POST"),
        step["path"],
        headers=_headers(key, step),
        content=_request_bytes(step) if ("body" in step or "body_raw" in step) else None,
    ) as r:
        buf = bytearray()
        body_end: str | None = None
        try:
            for chunk in r.iter_raw():
                buf += chunk
                if limit is not None and len(buf) >= limit:
                    break
        except httpx.RemoteProtocolError:
            body_end = "incomplete"
        # Leaving the block closes the connection: on a disconnect step, mid-stream.
        headers = [(k.decode("latin-1"), v.decode("latin-1")) for k, v in r.headers.raw]
        body = bytes(buf if limit is None else buf[:limit])
        return Step(
            status=r.status_code,
            headers=headers,
            body=body,
            request_id=r.headers.get("x-lmw-request-id"),
            body_end=body_end,
        )


#: Starlette's ServerErrorMiddleware answer to an exception no handler caught.
UNHANDLED_500 = b"Internal Server Error"


#: The served name of no model: ``rows_without_request_id``'s barrier asks for it.
BARRIER_MODEL = "contract-barrier-unserved"


def rows_without_request_id(
    dp: DataPlane, client: httpx.Client, key: Key, seen: set[str]
) -> list[dict[str, Any]]:
    """The history rows of a step whose answer carried no ``X-LMW-Request-Id``: the rows of
    the case's key (fresh per case) that no earlier step or barrier owns, oldest first
    (``seen`` gains the barrier's id).

    History is written by one background writer, in order, in batches every 1 s
    (app/stats/request_history.py:448). A barrier request on the same key, a model nobody
    serves, answers 404 with an id and records its own row (app/proxy/unavailable.py:361-391).
    Once that row is readable, every row the step enqueued before it is too, so "no row"
    is a finding, not a read made too early. The barrier row is not the step's, and the
    unavailable answer is never counted (test_usage_counters.py)."""
    r = client.post(
        "/v1/chat/completions",
        headers={**key.headers, "Content-Type": "application/json"},
        content=b'{"model":"%s","messages":[{"role":"user","content":"barrier"}]}'
        % BARRIER_MODEL.encode(),
    )
    barrier = r.headers.get("x-lmw-request-id")
    assert r.status_code == 404 and barrier, ("barrier", r.status_code, r.text)
    history_row(dp, barrier)
    seen.add(barrier)
    rows = db_select(
        dp.db,
        "SELECT * FROM request_history WHERE token_id = ? ORDER BY started_iso, id",
        (key.id,),
    )
    return [dict(row) for row in rows if row["id"] not in seen]


def play_case(dp: DataPlane, case: str) -> Recorded:
    """Plays golden case ``case`` on a fresh key: the engine script first, then each step in
    order; then what the engine received and each step's history row.

    A ``lens`` case's key gets ``prompt_lens=true`` (the holder's stream needs it), both
    ``LensReader`` views are open before the first step, and after the history rows the
    readers wait for every step's ``request_end`` (``_record_lens``)."""
    spec = load_case(case)
    settings = {**spec.key, "prompt_lens": True} if spec.lens else spec.key
    key = make_key(dp, f"case {case}"[:64], **settings)
    engine_requests(dp, clear=True)  # nothing of an earlier case's
    engine_script(dp, spec.script)
    steps: list[Step] = []
    engine: list[EngineRequest] = []
    seen: set[str] = set()
    found: dict[str, dict[str, Any]] = {}
    with (
        ExitStack() as lens_stack,
        httpx.Client(base_url=dp.base, timeout=CLIENT_TIMEOUT_S, follow_redirects=False) as c,
    ):
        # Both views subscribe before the first step (each has answered ": connected").
        readers = (
            [lens_stack.enter_context(LensReader(dp, v, key)) for v in LENS_VIEWS]
            if spec.lens
            else []
        )
        for n, s in enumerate(spec.steps, 1):
            steps.append(send_step(c, key, s))
            # Read after each step (the fake records a request before it answers), so every
            # engine request is tied to its step: none, one, or a retry's two.
            engine += [replace(r, step=n) for r in engine_requests(dp, clear=True)]
            rid = steps[-1].request_id
            if rid:
                steps[-1].row_ids = [rid]
                seen.add(rid)
            else:
                rows = rows_without_request_id(dp, c, key, seen)
                steps[-1].row_ids = [r["id"] for r in rows]
                seen.update(steps[-1].row_ids)
                found.update({r["id"]: r for r in rows})
        history = [
            found[i] if i in found else history_row(dp, i) for st in steps for i in st.row_ids
        ]
        rec = Recorded(
            steps=steps,
            engine=engine,
            history=history,
            lens=[],
            key_id=key.id,
            model_id=dp.model.id,
        )
        if readers:
            _record_lens(dp, spec, key, rec, readers)
    return rec


#: ``recorded_case``'s recordings: (the server's database, case) -> what ``play_case`` saw.
_RECORDED: dict[tuple[str, str], Recorded] = {}


def recorded_case(dp: DataPlane, case: str, *, load_models: bool = False) -> Recorded:
    """``play_case``, at most once per case and server: a later test on the same server reads
    the first recording instead of playing the case again (the history, counter and kvsig
    tests compare the golden tests' recordings column by column, at no extra request).

    Only a completed recording is kept. When the case is not recorded yet, its ``models``
    are the caller's business, as for ``play_case``, unless ``load_models`` asks for them to
    be loaded around the play (a reader run on its own; a model that a fixture already
    loaded cannot be loaded twice)."""
    k = (str(dp.db), case)
    if k not in _RECORDED:
        models = load_case(case).models if load_models else ()
        if models:
            with extra_models(dp, models):
                _RECORDED[k] = play_case(dp, case)
        else:
            _RECORDED[k] = play_case(dp, case)
    return _RECORDED[k]
