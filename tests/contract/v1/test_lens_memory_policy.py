"""The memory-only Prompt Lens policy end to end, through a real lmw and its Python child.

An lmw build answers ``lmw --lens-policy`` with the policy it hands its child in
``LMW_LENS_POLICY``: ``stored`` (today's behaviour) or ``holder-memory:<seconds>``. This module
runs only against a ``holder-memory`` build (``LMW_BIN``); against a ``stored`` build every test
skips, unless ``LMW_CONTRACT_LENS_POLICY`` names the policy the run expects, which then must be
the binary's answer.

One request carries a fresh ``MARKER`` in every text the client sends (the user message, an
earlier tool call's arguments, the tool result) and every text the engine streams back
(reasoning, content, the arguments of a tool call). Then:

- the key's holder sees the marker in their own stream and their reply section, so the
  request was captured and the checks below are not vacuous;
- no admin surface returns it: the admin's live stream, the admin section (403), and every
  route the admin text inventory (tests/unit/lens/admin_text_policy.json) classes ``gated``
  or ``text-free`` that a read can exercise, plus every ``lens_admin_*`` MCP tool;
- no file holds it: the data dir (the database and its ``-wal``, the engine logs, any
  capture or content-log file), the server log, and every other file the run wrote;
- the keep and capture switches cannot be turned on, and a model row cannot ask the engine
  to log prompts.

The refusal texts are restated here, not imported from ``app/``: the binary must produce them.

The window itself (text forgotten a window after ``request_end``) is not waited for here:
the build's window is fixed by the build (the env cannot shorten it), so waiting would mean
a 15-minute sleep. The app's sweep and window are pinned with an injected clock in
tests/unit (the hub, media and section stores' ``sweep``). This module checks the window
the child really runs with: the holder's capture note names it.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import subprocess
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.contract.conftest import REPO, needs_lmw, start_engine_server
from tests.contract.fake_engine_shim import set_knobs, write_shim
from tests.contract.test_engine_spawn import Engines
from tests.contract.v1.harness import (
    ADMIN_LENS,
    ALIAS_NAME,
    CLIENT_TIMEOUT_S,
    DEADLINE_S,
    ME_LENS,
    MODEL_NAME,
    SECTION_KINDS,
    SERVERS,
    SSE_TICKET,
    DataPlane,
    Key,
    LensReader,
    Switcher,
    TmpDirs,
    check_identity,
    engine_script,
    history_row,
    make_key,
    seed_network_key,
    send_step,
    tokenizer_files,
)

pytestmark = [pytest.mark.contract, needs_lmw]

#: In every text the test sends or scripts. Fresh per run, so no file written before the
#: run (the harness's seeded network key, the engine shims, the tokenizer files) can hold it.
MARKER = "zq-lens-memory-" + secrets.token_hex(6)
MARKER_BYTES = MARKER.encode("utf-8")

#: The server kind (harness.SERVERS) this module runs on: the content log switched on in
#: the environment, which memory-only must ignore.
SERVER = "lens_memory"
STORED_SKIP = "this lmw build keeps Prompt Lens text stored"
POLICY_RE = re.compile(r"^holder-memory:(\d+)$")

#: app/lens/text_policy.py, restated.
ADMIN_TEXT_REFUSED = "Prompt Lens text is shown only to the key's holder in this edition"
KEEP_REFUSED = (
    "keep_captures is not available in this edition: Prompt Lens text is kept in memory only"
)
CAPTURE_REFUSED = (
    "debug capture is not available in this edition: request text is not written to disk"
)
CONTENT_LOG_IGNORED = (
    "VW_CONTENT_LOG_ENABLED is ignored: this edition does not write request text to disk"
)
#: The holder's capture note names the window, in minutes ("15 minutes" for 900 s).
HOLDER_NOTE_WINDOW = "Prompt Lens keeps this key's requests in server memory for {window} only."
#: app/runtime/backends/prompt_logging.py, restated.
ENGINE_LOGGING_REFUSED = (
    "{what} is not allowed in this edition: it makes the engine write prompt text to its log; "
    "remove it from the model's {field}"
)

#: Task 6's classification of every admin-bucket route and MCP tool: ``text-free``,
#: ``gated`` or ``own-content``. The sweep below is driven by it, so a route added to the
#: inventory is swept without an edit here.
ADMIN_TEXT_POLICY = REPO / "tests" / "unit" / "lens" / "admin_text_policy.json"
#: The shared prompt-logging cases (the Python and the lmw checks read them too).
PROMPT_LOGGING_CASES = REPO / "tests" / "fixtures" / "prompt_logging" / "cases.json"
SWEPT_CLASSES = frozenset({"text-free", "gated"})
#: Reads whose answer comes from outside the test's reach, and the status they answer
#: with here: model discovery asks the Hugging Face Hub, which the offline server cannot
#: reach (502 discovery_failed). Its body is still checked for the marker.
OFFLINE = {"/api/models/discover": 502}
MCP_PATH = "/api/lens/mcp"

# --- the policy and the server -----------------------------------------------------------------


@pytest.fixture(scope="module")
def lens_policy() -> str:
    """``lmw --lens-policy``: skips on a ``stored`` build unless the run names a policy."""
    lmw_bin = os.environ.get("LMW_BIN")
    if not lmw_bin:
        pytest.skip("LMW_BIN is unset")
    out = subprocess.run(
        [lmw_bin, "--lens-policy"], capture_output=True, text=True, timeout=DEADLINE_S
    )
    assert out.returncode == 0, (out.returncode, out.stdout, out.stderr)
    answer = out.stdout.strip()
    want = os.environ.get("LMW_CONTRACT_LENS_POLICY")
    if want:
        assert answer == want, f"LMW_CONTRACT_LENS_POLICY={want!r}, but {lmw_bin} says {answer!r}"
    elif answer == "stored":
        pytest.skip(STORED_SKIP)
    return answer


#: The fake engine's bundled pin. ``harness.open_dataplane`` pins ``contract-v1`` by name,
#: which names no vLLM version; a memory-only build refuses to load a vLLM row whose
#: version it does not know (it picks the flags that keep request logging off by version).
#: So this module pins the same fake engine under a version id. The served name, the
#: tokenizer snapshot and the alias are ``open_dataplane``'s.
ENGINE_PIN = "0.32.0"


@contextmanager
def open_memory_dataplane(tmp: TmpDirs, extra_env: dict[str, str]) -> Iterator[DataPlane]:
    """``harness.open_dataplane`` with the engine pinned to ``ENGINE_PIN``."""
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
            shim, knobs = write_shim(es.engines_root, ENGINE_PIN)
            set_knobs(knobs, identity=identity)
            model = engines.model(
                shim=False,
                name=MODEL_NAME,
                snapshot_files=files,
                row={"engine_vllm_version": ENGINE_PIN},
            )
            # So that cleanup finds the engine by its shim, as for a shimmed model.
            model = replace(model, shim=shim, knobs=knobs)
            engines.models[-1] = model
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


@pytest.fixture(scope="module")
def memory_dp(
    lens_policy: str, dataplanes: Switcher, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[DataPlane]:
    """The data-plane server with the content log switched on in its environment
    (``harness.SERVERS["lens_memory"]``). It takes ``lens_policy`` first, so a ``stored``
    build skips before any server starts, and it stops the package's server first: one
    data-plane server at a time (they share the engine port range)."""
    dataplanes.close()
    with open_memory_dataplane(tmp_path_factory, SERVERS[SERVER]) as dp:
        yield dp


# --- the request -------------------------------------------------------------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    }
]


def _request_body() -> dict[str, Any]:
    """A streaming chat: the user message, an earlier tool call's arguments and the tool
    result all carry the marker (tool names and ids do not: they are identifiers)."""
    return {
        "model": MODEL_NAME,
        "stream": True,
        "stream_options": {"include_usage": True},
        "tools": TOOLS,
        "messages": [
            {"role": "user", "content": f"the weather where {MARKER} lives"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_memory_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": json.dumps({"city": MARKER}),
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_memory_1", "content": f"rain over {MARKER}"},
        ],
    }


def _chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
    return {
        "id": "chatcmpl-fake-lens-memory",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": MODEL_NAME,
        "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}],
    }


def _engine_script() -> str:
    """Reasoning, content and one tool call, each carrying the marker, then usage."""
    frames: list[dict[str, Any]] = [
        _chunk({"role": "assistant", "content": ""}),
        _chunk({"reasoning_content": f"thinking about {MARKER}"}),
        _chunk({"content": f"asking again for {MARKER}"}),
        _chunk(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_memory_2",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": ""},
                    }
                ]
            }
        ),
        _chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"city": '}}]}),
        _chunk({"tool_calls": [{"index": 0, "function": {"arguments": json.dumps(MARKER) + "}"}}]}),
        _chunk({"content": ""}, finish="tool_calls"),
        {
            "id": "chatcmpl-fake-lens-memory",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": MODEL_NAME,
            "choices": [],
            "usage": {"prompt_tokens": 9, "total_tokens": 21, "completion_tokens": 12},
        },
    ]
    head = {"status": 200, "headers": [["content-type", "text/event-stream; charset=utf-8"]]}
    lines = [json.dumps(head)]
    lines += [
        json.dumps({"write": f"data: {json.dumps(f, separators=(',', ':'))}\n\n"}) for f in frames
    ]
    lines.append(json.dumps({"write": "data: [DONE]\n\n"}))
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class Played:
    dp: DataPlane
    key: Key
    #: X-LMW-Request-Id: the history row's id.
    request_id: str
    #: The Prompt Lens request id (``req_id`` of every event).
    lens_id: str
    #: The history row (read once its 1 s batch committed).
    row: dict[str, Any]
    holder: list[dict[str, Any]]
    admin: list[dict[str, Any]]
    #: The holder's sign-in, for their own reads.
    holder_headers: dict[str, str]
    #: time.time() before the request was sent: a file holding the marker was written after
    #: it, so outside the session's temp dir the scan reads only files modified since.
    since: float


@pytest.fixture(scope="module")
def played(memory_dp: DataPlane) -> Iterator[Played]:
    """One request with both Lens views open, read to its ``request_end`` and its history
    row (the barrier: the request is finished and its history batch is committed)."""
    since = time.time() - 1.0
    dp = memory_dp
    key = make_key(dp, "lens memory", prompt_lens=True)
    engine_script(dp, _engine_script())
    holder = LensReader(dp, "holder", key)
    try:
        admin = LensReader(dp, "admin", key)
        try:
            with httpx.Client(
                base_url=dp.base, timeout=CLIENT_TIMEOUT_S, follow_redirects=False
            ) as c:
                step = send_step(
                    c,
                    key,
                    {"method": "POST", "path": "/v1/chat/completions", "body": _request_body()},
                )
            assert step.status == 200 and step.request_id, (step.status, step.body[:500])
            rid = step.request_id
            holder_events = holder.events_until_end(rid)
            admin_events = admin.events_until_end(rid)
        finally:
            admin.close()
    finally:
        holder.close()
    row = history_row(dp, rid)
    yield Played(
        dp=dp,
        key=key,
        request_id=rid,
        lens_id=str(holder_events[0]["req_id"]),
        row=row,
        holder=holder_events,
        admin=admin_events,
        holder_headers=holder.headers,
        since=since,
    )


# --- the disk scan -----------------------------------------------------------------------------

#: Directories the scan does not descend into outside the run's own temp dir: version
#: control, dependencies and build output, which the running server never writes.
_PRUNE = frozenset({".git", "node_modules", "target", ".cargo-home", ".mypy_cache", ".ruff_cache"})


def _holds_marker(path: Path) -> bool:
    with path.open("rb") as f:
        tail = b""
        while chunk := f.read(1 << 20):
            if MARKER_BYTES in tail + chunk:
                return True
            tail = chunk[-len(MARKER_BYTES) :]
    return False


def _walk(root: Path, *, since: float | None) -> Iterator[Path]:
    """Every regular file under ``root`` (no symlinks followed); with ``since``, only those
    modified at or after it, and the ``_PRUNE`` directories are skipped."""
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        if since is not None:
            dirnames[:] = [d for d in dirnames if d not in _PRUNE]
        for name in filenames:
            p = Path(dirpath) / name
            try:
                st = p.lstat()
            except OSError:
                continue  # removed while walking
            if not p.is_file() or p.is_symlink():
                continue
            if since is not None and st.st_mtime < since:
                continue
            yield p


def scan_disk(played: Played, base: Path) -> list[Path]:
    """Asserts no file the run could have written holds the marker, as UTF-8 bytes; returns
    every file read.

    Scanned in full: the session's temp dir ``base``, which holds the server's data dir
    (the database, its ``-wal``, ``logs/<model id>.log`` and its rotations, ``capture/``,
    ``logs/content.jsonl``, the KV cache files if any), the server log, the engine installs
    and the model cache. Scanned for files modified since the request was sent: the system
    temp dir (a spooled body, a temp file) and the repo (the server's working directory);
    there, a file this user cannot read is not the run's and is passed over.

    Not excluded, and why: the KV cache's disk tiers are allowed on this build (owner
    decision 12-10: llama.cpp saved slots hold token ids, the KV store holds encrypted
    tensors). Token ids and ciphertext are not text, so this byte scan neither looks for
    nor forbids them; the marker's text in the clear in any of those files fails it like
    any other file. No pre-existing file is excluded either: the marker is fresh per run,
    so a file written before the request cannot hold it."""
    es = played.dp.es
    data_dir = es.server.data_dir
    assert data_dir is not None
    for must in (data_dir, es.server.log, es.engines_root, es.hf_cache):
        assert base in Path(must).resolve().parents, (must, base)
    read: list[Path] = []
    found: list[str] = []
    unreadable: list[str] = []
    seen: set[Path] = set()
    roots: list[tuple[Path, float | None]] = [
        (base, None),
        (Path(tempfile.gettempdir()).resolve(), played.since),
        (REPO, played.since),
    ]
    for root, since in roots:
        for p in _walk(root, since=since):
            rp = p.resolve()
            if rp in seen or (since is not None and base in rp.parents):
                continue
            seen.add(rp)
            try:
                hit = _holds_marker(p)
            except OSError as exc:
                if since is None:
                    unreadable.append(f"{p}: {exc}")
                continue
            read.append(rp)
            if hit:
                found.append(str(p))
    assert not unreadable, f"files of the run the scan could not read: {unreadable}"
    assert not found, f"the marker {MARKER!r} is on disk in: {found}"
    # Not vacuous: the database, the server log and the model's engine log were read.
    engine_log = data_dir / "logs" / f"{played.dp.model.id}.log"
    for must in (data_dir / "vllm-warden.db", es.server.log, engine_log):
        assert must.resolve() in read, f"{must} was not scanned; read: {sorted(map(str, read))}"
    return read


def test_scan_disk_finds_the_marker_in_an_engine_log_and_a_wal() -> None:
    """The scan's negative control, with no server: the marker planted in the model's engine
    log and in a database ``-wal`` fails the scan, naming both files. The fake engine never
    logs the marker, so this is what proves the engine-log arm."""
    # Not under pytest's temp dir: the real scans read all of it, and must not find these.
    with tempfile.TemporaryDirectory(prefix="lens-scan-control-") as tmp:
        _scan_control(Path(tmp).resolve())


def _scan_control(tmp_path: Path) -> None:
    from types import SimpleNamespace

    data_dir = tmp_path / "data"
    (data_dir / "logs").mkdir(parents=True)
    engine_log = data_dir / "logs" / "m1.log"
    wal = data_dir / "vllm-warden.db-wal"
    engine_log.write_bytes(b"INFO prompt: " + MARKER_BYTES + b"\n")
    wal.write_bytes(b"\x00" * 64 + MARKER_BYTES + b"\x00" * 64)
    (data_dir / "vllm-warden.db").write_bytes(b"SQLite format 3\x00")
    server_log = tmp_path / "server.log"
    server_log.write_text("started\n")
    for d in ("engines", "hf"):
        (tmp_path / d).mkdir()
    es = SimpleNamespace(
        server=SimpleNamespace(data_dir=data_dir, log=server_log),
        engines_root=tmp_path / "engines",
        hf_cache=tmp_path / "hf",
    )
    # ``since`` in the future: outside ``tmp_path`` (the system temp dir, the repo) nothing
    # is read, so the control looks only at what it planted.
    played = SimpleNamespace(
        dp=SimpleNamespace(es=es, model=SimpleNamespace(id="m1")), since=time.time() + 3600
    )
    with pytest.raises(AssertionError) as exc:
        scan_disk(played, tmp_path)  # type: ignore[arg-type]
    msg = str(exc.value)
    assert f"the marker {MARKER!r} is on disk in" in msg, msg
    assert str(engine_log) in msg and str(wal) in msg, msg


# --- the tests ---------------------------------------------------------------------------------


def test_lmw_reports_the_policy(lens_policy: str) -> None:
    m = POLICY_RE.match(lens_policy)
    assert m is not None, lens_policy
    assert 1 <= int(m.group(1)) <= 86400, lens_policy


def _window_minutes(seconds: int) -> str:
    minutes = round(seconds / 60, 2)
    return f"{minutes:g} minute" + ("" if minutes == 1 else "s")


def test_holder_sees_text_and_nothing_reaches_disk_or_the_admin(
    played: Played, lens_policy: str, tmp_path_factory: pytest.TempPathFactory
) -> None:
    dp = played.dp
    # The holder saw the marker: the request was captured, so what follows is not vacuous.
    assert MARKER in json.dumps(played.holder), [e.get("type") for e in played.holder]
    # No admin event carries it, and each is still a whole event.
    assert played.admin, "the admin stream sent no event of the request"
    for e in played.admin:
        assert MARKER not in json.dumps(e), e
        assert {"type", "req_id", "seq"} <= set(e), e
    assert any(e["type"] == "request_end" for e in played.admin), played.admin

    # The reply section: refused to the admin, served to the holder.
    r = httpx.get(
        f"{dp.base}{ADMIN_LENS}/requests/{played.lens_id}/section/reply",
        headers=dp.admin,
        timeout=DEADLINE_S,
    )
    assert r.status_code == 403, (r.status_code, r.text)
    assert r.json()["detail"] == ADMIN_TEXT_REFUSED, r.text
    assert MARKER_BYTES not in r.content
    h = httpx.get(
        f"{dp.base}{ME_LENS}/requests/{played.lens_id}/section/reply",
        headers=played.holder_headers,
        timeout=DEADLINE_S,
    )
    assert h.status_code == 200, (h.status_code, h.text)
    assert MARKER in h.text, h.text

    # The child runs with the window the binary reports: the holder's capture note names it.
    m = POLICY_RE.match(lens_policy)
    assert m is not None
    note = httpx.get(f"{dp.base}/api/me/key", headers=played.holder_headers, timeout=DEADLINE_S)
    assert note.status_code == 200, (note.status_code, note.text)
    want = HOLDER_NOTE_WINDOW.format(window=_window_minutes(int(m.group(1))))
    assert want in str(note.json().get("capture_note")), note.json().get("capture_note")

    # Nothing on disk (the history row, read by the fixture, is the barrier).
    scan_disk(played, tmp_path_factory.getbasetemp().resolve())

    # The content log: switched on in the environment, ignored, and said so once at start.
    # (The file's absence follows from the scan and from the warning; the server's
    # VW_CONTENT_LOG_TOKENS is unset, so it is a corollary, not the proof.)
    data_dir = dp.es.server.data_dir
    assert data_dir is not None
    assert not (data_dir / "logs" / "content.jsonl").exists()
    log = dp.es.server.log.read_text(errors="replace")
    assert log.count(CONTENT_LOG_IGNORED) == 1, log[-4000:]


# --- the admin surfaces ------------------------------------------------------------------------

_PARAM = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)(?::[a-z]+)?\}")


def _policy() -> dict[str, dict[str, str]]:
    data: dict[str, dict[str, str]] = json.loads(ADMIN_TEXT_POLICY.read_text())
    return data


def _swept_reads() -> list[str]:
    """Every ``GET`` path the inventory classes ``text-free`` or ``gated``.

    The inventory's writes (POST, PUT, PATCH, DELETE) are not swept: each changes the
    server (a key, a model, a rule, the admin's own session) under the reads that follow,
    and answers with what it was sent or a setting. The writes this module sends on
    purpose (a key, the keep and capture switches, a refused model row) are checked where
    they are sent. ``own-content`` routes (the admin's own playground chats) are not a
    key holder's text."""
    return sorted(
        k.split(" ", 1)[1]
        for k, v in _policy().items()
        if k.startswith("GET ") and v["class"] in SWEPT_CLASSES
    )


def _mcp_tools() -> set[str]:
    return {
        k.removeprefix("mcp:")
        for k, v in _policy().items()
        if k.startswith("mcp:") and v["class"] in SWEPT_CLASSES
    }


def _path_values(played: Played) -> dict[str, list[str]]:
    """Each path parameter's values: every id the request has, under each of the names a
    route may give it (a Lens route's ``req_id`` is the Lens id on one family and the
    history id on the other, so both are tried)."""
    ref = played.row["kvsig_sess_ref"]
    assert ref, played.row
    r = httpx.get(f"{played.dp.base}/api/aliases", headers=played.dp.admin, timeout=DEADLINE_S)
    assert r.status_code == 200, (r.status_code, r.text)
    body = r.json()
    aliases = body if isinstance(body, list) else body.get("aliases", body.get("items", []))
    alias_ids = [str(a["id"]) for a in aliases if isinstance(a, dict) and "id" in a]
    assert alias_ids, body
    return {
        "token_id": [played.key.id],
        "req_id": [played.lens_id, played.request_id],
        "request_id": [played.request_id],
        "ref": [ref, f"s_{ref}"],
        "session_id": [f"s_{ref}"],
        "model_id": [played.dp.model.id],
        "alias_id": alias_ids,
        "kind": list(SECTION_KINDS),
        "media_id": [secrets.token_hex(8)],
    }


def _query_values(played: Played) -> dict[str, str]:
    """The query parameters the sweep fills: a route's required ones, and the ones that
    narrow an admin read to the test's key or request."""
    version = str(played.row.get("lens_version") or "v")
    return {
        "key": played.key.id,
        "token_id": played.key.id,
        "token_ids": played.key.id,
        "ids": f"{played.request_id},{played.lens_id}",
        "a": version,
        "b": version,
        # The price catalogue's model search (no request text): any provider name.
        "provider": "openai",
        # A key's usage series: every bin since the epoch (to 2100-01-01).
        "from": "0",
        "to": "4102444800",
        # The model discovery read: the fake model's own repo, in the offline cache.
        "repo_id": f"contract/{MODEL_NAME}",
    }


def _openapi_params(dp: DataPlane) -> dict[str, list[dict[str, Any]]]:
    r = httpx.get(f"{dp.base}/api/openapi.json", headers=dp.admin, timeout=DEADLINE_S)
    assert r.status_code == 200, (r.status_code, r.text[:300])
    out: dict[str, list[dict[str, Any]]] = {}
    for path, ops in r.json().get("paths", {}).items():
        get = ops.get("get")
        if get is not None:
            out[path] = [p for p in get.get("parameters", []) if p.get("in") == "query"]
    return out


def _enum_of(schema: dict[str, Any]) -> list[Any]:
    if "enum" in schema:
        return list(schema["enum"])
    for alt in schema.get("anyOf", []):
        if "enum" in alt:
            return list(alt["enum"])
    return []


def _expand(template: str, values: dict[str, list[str]], missing: list[str]) -> list[str]:
    paths = [template]
    for name in _PARAM.findall(template):
        if name not in values:
            missing.append(f"{template}: path parameter {name!r}")
            return []
        paths = [
            _PARAM.sub(lambda m, v=v, n=name: v if m.group(1) == n else m.group(0), p)
            for p in paths
            for v in values[name]
        ]
    return paths


def _queries(
    template: str, params: list[dict[str, Any]], known: dict[str, str], missing: list[str]
) -> list[dict[str, str]]:
    """The route's defaults (required parameters filled, the narrowing ones added), then
    one call per value of each enum parameter (a report's ``format``, say). A required
    parameter with no known value goes on ``missing`` (the test fails naming it)."""
    base: dict[str, str] = {}
    for p in params:
        name = p["name"]
        if name == "ticket":
            continue
        if name in known:
            base[name] = known[name]
        elif p.get("required"):
            missing.append(f"{template}: required query {name!r}")
    out = [base]
    for p in params:
        for value in _enum_of(p.get("schema", {})):
            out.append({**base, p["name"]: str(value)})
    return out


@dataclass
class Read:
    status: int
    body: bytes


def _sse_until(lines: Iterator[str], stop: Any) -> bytes:
    """The stream's lines up to the first ``data:`` frame ``stop`` accepts (``stop`` None:
    the first data frame, or a keepalive, which a quiet stream sends instead)."""
    got: list[str] = []
    for line in lines:
        got.append(line)
        if line.startswith("data: ") and (stop is None or stop(line[len("data: ") :])):
            break
        if stop is None and line == ": keepalive":
            break
    return "\n".join(got).encode()


def _admin_read(dp: DataPlane, path: str, query: dict[str, str], lens_id: str) -> Read:
    """One admin ``GET``. A stream that wants a ticket (EventSource cannot send headers)
    gets one minted for its path. A stream is read up to a frame, not to its end (it has
    none): the admin Lens stream up to the replayed ``request_end`` of the request, any
    other stream up to its first data frame (each sends one at once: a log backlog line,
    a metrics frame)."""

    def is_our_end(data: str) -> bool:
        try:
            e = json.loads(data)
        except ValueError:
            return False
        return isinstance(e, dict) and e.get("type") == "request_end" and e.get("req_id") == lens_id

    timeout = httpx.Timeout(CLIENT_TIMEOUT_S)
    with httpx.Client(base_url=dp.base, timeout=timeout, follow_redirects=False) as c:
        headers, params = dict(dp.admin), dict(query)
        for attempt in (1, 2):
            with c.stream("GET", path, params=params, headers=headers) as r:
                if (
                    r.status_code == 401
                    and attempt == 1
                    and "ticket" in r.read().decode(errors="replace")
                ):
                    t = c.post(SSE_TICKET, json={"path": path}, headers=dp.admin)
                    assert t.status_code == 200, (path, t.status_code, t.text)
                    headers, params = {}, {**query, "ticket": t.json()["ticket"]}
                    continue
                if r.headers.get("content-type", "").startswith("text/event-stream"):
                    stop = is_our_end if path == f"{ADMIN_LENS}/stream" else None
                    return Read(r.status_code, _sse_until(r.iter_lines(), stop))
                return Read(r.status_code, r.read())
    raise AssertionError(f"{path}: no answer after a ticket")


def _mcp(dp: DataPlane, method: str, params: dict[str, Any], n: int) -> httpx.Response:
    return httpx.post(
        f"{dp.base}{MCP_PATH}",
        json={"jsonrpc": "2.0", "id": n, "method": method, "params": params},
        headers=dp.admin,
        timeout=CLIENT_TIMEOUT_S,
    )


#: The MCP admin tools (with whether the session variant) that read a session's score, which the
#: quiet-session scorer writes only after ``lens_quiet_s`` (600 s) without a request: in this
#: run the key has no scored session, so they answer ``MCP_NOT_FOUND`` (isError) and are not
#: exercised (a follow-up: a scorer knob for the contract server).
SCORED_ONLY = frozenset(
    {
        ("lens_admin_compare_versions", False),
        ("lens_admin_findings", True),
        ("lens_admin_scorecard", True),
        ("lens_admin_session_cost", True),
    }
)
#: app/lens/mcp.py ``_NOT_FOUND``.
MCP_NOT_FOUND = "no such request or session of yours"


def _mcp_args(played: Played) -> dict[str, Any]:
    """The values an admin tool's arguments take (filtered to each tool's schema): the key,
    the request, its session, the prompt version, a read-only ``wontfix`` action, and an
    ``after`` that a finished request already satisfies (no wait)."""
    version = str(played.row.get("lens_version") or "v")
    return {
        "key": played.key.id,
        "request_id": played.request_id,
        "session_id": f"s_{played.row['kvsig_sess_ref']}",
        "a": version,
        "b": version,
        "action": "list",
        "after": 0,
    }


def test_no_admin_surface_returns_text(
    played: Played, tmp_path_factory: pytest.TempPathFactory
) -> None:
    dp = played.dp
    reads = _swept_reads()
    assert (
        f"{ADMIN_LENS}/stream" in reads
        and f"{ADMIN_LENS}/requests/{{req_id}}/section/{{kind}}" in reads
    )
    params = _openapi_params(dp)
    values, known = _path_values(played), _query_values(played)
    leaks: list[str] = []
    broken: list[str] = []
    unscored: list[str] = []
    missing: list[str] = []
    calls = 0
    for template in reads:
        for path in _expand(template, values, missing):
            for query in _queries(template, params.get(template, []), known, missing):
                got = _admin_read(dp, path, query, played.lens_id)
                calls += 1
                where = f"GET {path} {query} -> {got.status}"
                if MARKER_BYTES in got.body:
                    leaks.append(where)
                if (got.status == 429 or got.status >= 500) and OFFLINE.get(template) != got.status:
                    broken.append(f"{where}: {got.body[:200]!r}")

    # The Prompt Lens MCP endpoint, as the admin: every tool the inventory classes, called.
    listed = _mcp(dp, "tools/list", {}, 1)
    assert listed.status_code == 200, (listed.status_code, listed.text)
    tools = {t["name"]: t for t in listed.json()["result"]["tools"]}
    assert MARKER_BYTES not in listed.content
    assert set(tools) == _mcp_tools(), (
        "the admin's MCP tools and the inventory differ: "
        f"listed only {sorted(set(tools) - _mcp_tools())}, "
        f"inventory only {sorted(_mcp_tools() - set(tools))}"
    )
    assert any(name.startswith("lens_admin_") for name in tools), sorted(tools)
    args = _mcp_args(played)
    skills = _mcp(dp, "tools/call", {"name": "list_skills", "arguments": {}}, 2)
    assert skills.status_code == 200, skills.text
    first_skill = skills.json()["result"]["structuredContent"]["skills"][0]["name"]
    args["name"] = first_skill
    # The key's own session and prompt version, as the admin tools list them (the history
    # row's ref is not the id these tools take).
    found = _mcp(
        dp,
        "tools/call",
        {"name": "lens_admin_list_sessions", "arguments": {"key": played.key.id}},
        3,
    )
    sessions = (found.json().get("result") or {}).get("structuredContent", {}).get("sessions", [])
    found = _mcp(
        dp, "tools/call", {"name": "lens_admin_versions", "arguments": {"key": played.key.id}}, 4
    )
    versions = (found.json().get("result") or {}).get("structuredContent", {}).get("versions", [])
    if sessions:
        args["session_id"] = sessions[0]["session_id"]
    if versions:
        args["a"] = args["b"] = versions[0]["version"]
    n = 5
    for name, tool in sorted(tools.items()):
        props = set(tool["inputSchema"]["properties"])
        call = {k: v for k, v in args.items() if k in props}
        # A tool that takes either a session or a request (lens_admin_findings) gets each.
        variants = (
            [{k: v for k, v in call.items() if k != drop} for drop in ("session_id", "request_id")]
            if {"session_id", "request_id"} <= props
            else [call]
        )
        for arguments in variants:
            r = _mcp(dp, "tools/call", {"name": name, "arguments": arguments}, n)
            n += 1
            calls += 1
            where = f"MCP {name} {arguments} -> {r.status_code}"
            if MARKER_BYTES in r.content:
                leaks.append(where)
            body = r.json() if r.status_code == 200 else {}
            result = body.get("result") or {}
            # A JSON-RPC error, or a tool result flagged isError (a wrong argument, say), means
            # the tool was not exercised, so its scan would be vacuous. The one exception: a
            # tool that reads a scored session, while the key has none yet (see SCORED_ONLY).
            if (
                not sessions
                and (name, "session_id" in arguments) in SCORED_ONLY
                and result.get("isError") is True
                and result.get("content") == [{"type": "text", "text": MCP_NOT_FOUND}]
            ):
                unscored.append(name)
            elif r.status_code != 200 or "error" in body or result.get("isError") is True:
                broken.append(f"{where}: {r.text[:200]}")

    assert not leaks, f"admin surfaces returned the marker {MARKER!r}: {leaks}"
    assert not missing, f"the sweep has no value for: {missing}"
    assert not broken, f"admin surfaces the sweep could not read ({calls} calls): {broken}"
    # And the sweep wrote nothing with the marker either.
    scan_disk(played, tmp_path_factory.getbasetemp().resolve())


def test_keep_and_capture_cannot_be_turned_on(played: Played) -> None:
    dp, key = played.dp, played.key

    def patch(body: dict[str, Any]) -> httpx.Response:
        return httpx.patch(
            f"{dp.base}/api/tokens/{key.id}", json=body, headers=dp.admin, timeout=DEADLINE_S
        )

    r = patch({"keep_captures": True})
    assert r.status_code == 409 and r.json()["detail"] == KEEP_REFUSED, (r.status_code, r.text)
    r = patch({"capture_hours": 1})
    assert r.status_code == 409 and r.json()["detail"] == CAPTURE_REFUSED, (r.status_code, r.text)
    r = patch({"keep_captures": False, "capture_hours": 0})
    assert r.status_code == 200, (r.status_code, r.text)


def _model_ids(dp: DataPlane) -> list[str]:
    r = httpx.get(f"{dp.base}/api/models", headers=dp.admin, timeout=DEADLINE_S)
    assert r.status_code == 200, (r.status_code, r.text)
    body = r.json()
    rows = body if isinstance(body, list) else body.get("models", body.get("items", []))
    return sorted(str(m["id"]) for m in rows)


def _messages(r: httpx.Response) -> str:
    detail = r.json().get("detail")
    if isinstance(detail, list):
        return "\n".join(str(d.get("msg", d)) if isinstance(d, dict) else str(d) for d in detail)
    return str(detail)


def test_engine_prompt_logging_cannot_be_turned_on(played: Played) -> None:
    """A model row cannot ask its engine to log prompts: the two flags named in the plan,
    then every refused case the Python and lmw checks share."""
    dp = played.dp
    shared = json.loads(PROMPT_LOGGING_CASES.read_text())
    assert shared["texts"]["logging"] == ENGINE_LOGGING_REFUSED
    cases: list[dict[str, Any]] = [
        {"backend": "vllm", "args": ["--enable-log-requests"], "env": {},
         "what": "--enable-log-requests", "field": "extra_args", "text": "logging"},
        {"backend": "llamacpp", "args": ["--verbose"], "env": {},
         "what": "--verbose", "field": "extra_args", "text": "logging"},
    ]  # fmt: skip
    cases += [c for c in shared["refused"] if c["backend"] in ("vllm", "llamacpp")]
    before = _model_ids(dp)
    wrong: list[str] = []
    for i, case in enumerate(cases):
        r = httpx.post(
            f"{dp.base}/api/models",
            json={
                "served_model_name": f"refused-{i}",
                "hf_repo": "contract/refused",
                "gpu_indices": [0],
                "backend": case["backend"],
                "extra_args": case["args"],
                "extra_env": case["env"],
            },
            headers=dp.admin,
            timeout=DEADLINE_S,
        )
        text = shared["texts"][case["text"]].format(what=case["what"], field=case["field"])
        if r.status_code != 422 or text not in _messages(r):
            wrong.append(
                f"{case['backend']} {case['args']} {case['env']}: {r.status_code} {r.text[:300]}"
            )
    assert not wrong, "\n".join(wrong)
    assert _model_ids(dp) == before, "a refused model row was created"
