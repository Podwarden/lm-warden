import asyncio
import json
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from unittest.mock import AsyncMock, patch

import pytest

from app.runtime import lmw_supervisor
from app.runtime.lmw_supervisor import LmwSupervisor, LoadOutcome
from app.system import lmw_internal
from tests.conftest import csrf_header, jwt_login, seed_admin_user, wait_until
from tests.unit.runtime.fake_lmw import FakeLmw

SECRET = "9a" * 32


class _Runner:
    """lmw's load runner as these route tests see it: the outcome it records
    (``kind``, ``stopped`` unless a test sets another) and ``asked``, set once
    the warden long-polls for it (the load is past the spawn)."""

    def __init__(self) -> None:
        self.kind = "stopped"
        self.asked = threading.Event()


@pytest.fixture(autouse=True)
def lmw(client, monkeypatch) -> FakeLmw:
    """lmw's internal API, answered by the stand-in (claims, marks, unloads).
    The routes' ``LmwSupervisor.load`` is patched per test; the load runner's
    outcome, ``load-end`` and the engine check are the ``_Runner``'s."""
    monkeypatch.setenv(lmw_internal.ENV_BEHIND, "1")
    monkeypatch.setenv(lmw_internal.ENV_URL, "http://127.0.0.1:9")
    monkeypatch.setenv(lmw_internal.ENV_SECRET, SECRET)
    lmw_internal.take_env()
    fake = FakeLmw(secret=SECRET)
    monkeypatch.setattr(lmw_internal, "_transport", fake.transport())
    monkeypatch.setattr(lmw_supervisor, "RETRY_S", 0.0)
    runner = _Runner()

    async def wait_load_outcome(self, model_id, generation, *, skip=None):
        runner.asked.set()
        return LoadOutcome(kind=runner.kind, reason=None, fatal=False, elapsed_s=0.0)

    async def engine_still_running(self, model_id, generation):
        return False

    async def end_load(self, model_id, generation):
        return None

    monkeypatch.setattr(LmwSupervisor, "wait_load_outcome", wait_load_outcome)
    monkeypatch.setattr(LmwSupervisor, "engine_still_running", engine_still_running)
    monkeypatch.setattr(LmwSupervisor, "end_load", end_load)
    fake.runner = runner  # type: ignore[attr-defined]
    return fake


@dataclass
class _FakeGpuLive:
    index: int
    memory_total_mib: int = 16376


@dataclass
class _FakeSnap:
    gpus: list = field(default_factory=list)
    apps: list = field(default_factory=list)
    probe_error: str | None = None


class _FakeProbeCache:
    def __init__(self, snap):
        self._snap = snap

    async def get(self):
        return self._snap


def _stub_probe(client, indices):
    """Install a probe cache reporting exactly ``indices`` as present.

    The load pre-flight now fails closed (#175): a configured GPU absent
    from the probe — or no probe at all — 422s. Tests that exercise the
    happy load path must therefore stub a probe that confirms their
    configured GPUs are present.
    """
    client.app.state.gpu_probe_cache = _FakeProbeCache(
        _FakeSnap(gpus=[_FakeGpuLive(index=i) for i in indices])
    )


def _seed_done_with_pulled_model(db_path, *, allowed, model_id="qwen", gpus=None):
    """Seed setup-done admin + a pre-pulled model with given gpu_indices.

    #55 fix — admin user + setup_state via shared barrier-aware helper.
    """
    seed_admin_user(db_path, allowed_gpu_indices=allowed)
    if gpus is not None:
        with sqlite3.connect(db_path) as db:
            db.execute(
                "INSERT INTO models(id, served_model_name, hf_repo, hf_revision, "
                "gpu_indices, tensor_parallel_size, dtype, max_model_len, "
                "gpu_memory_utilization, trust_remote_code, extra_args, status, "
                "pulled_bytes, pulled_total, last_error) "
                "VALUES (?, ?, 'o/r', 'main', ?, ?, NULL, NULL, 0.9, 0, '[]', 'pulled', 0, NULL, NULL)",
                (model_id, model_id, json.dumps(gpus), len(gpus)),
            )
            db.commit()


def _jwt_login(client, username="admin", password="hunter2"):
    # #55 fix — delegate to the barrier+retry helper.
    return jwt_login(client, username=username, password=password)


def test_load_validates_gpus_against_allowed_set(tmp_data_dir, client):
    """If gpu_indices ⊄ allowed_gpu_indices, must return 422."""
    client.get("/healthz")
    _seed_done_with_pulled_model(tmp_data_dir / "vllm-warden.db", allowed=[1, 2, 3], gpus=[0, 1])
    auth = _jwt_login(client)
    r = client.post("/api/models/qwen/load", headers={**auth, **csrf_header(client)})
    assert r.status_code == 422
    assert "allowed" in r.json()["detail"].lower()


def test_unload_returns_404_for_unknown_model(tmp_data_dir, client):
    client.get("/healthz")
    _seed_done_with_pulled_model(tmp_data_dir / "vllm-warden.db", allowed=[0, 1])
    auth = _jwt_login(client)
    r = client.post("/api/models/missing/unload", headers={**auth, **csrf_header(client)})
    assert r.status_code == 404


class _RecordingPortAllocator:
    """A port pool (10000-10999, lowest first, a released port first in line
    again, as lmw's) plus a record of every ``release`` call, so a test can
    assert the port came back through the public API instead of peeking at the
    free list."""

    def __init__(self) -> None:
        self._free: list[int] = list(range(10000, 11000))
        self._used: set[int] = set()
        self.released: list[int] = []

    def allocate(self) -> int:
        port = self._free.pop(0)
        self._used.add(port)
        return port

    def release(self, port: int) -> None:
        self.released.append(port)
        if port in self._used:
            self._used.discard(port)
            self._free.insert(0, port)


def _drive_engine_crash(client, lmw, db_path, auth, *, model_id, rc, serving):
    """Load ``model_id`` through the route, fire ``on_exit(rc)`` from INSIDE
    the supervisor stub -- on the app's own event loop -- and snapshot every
    side effect ``on_exit`` owns at the moment it returns.

    Two things about the shape are deliberate:

    * ``on_exit`` runs where the real supervisor would run it. The previous
      version of this test captured the callback and drove it from the test
      thread with ``asyncio.get_event_loop().run_until_complete(...)``, which
      raises ``RuntimeError: There is no current event loop`` the moment any
      earlier ``asyncio.run()`` has touched the main thread's policy (the
      session-scoped ``migrated_db_template`` fixture does exactly that).
      Same pattern as ``test_load_crash_reports_diagnosed_last_error``.
    * The DB and allocator are read inside the stub, not from the test
      thread. Once ``sup.load`` returns the runner keeps going (it waits for
      lmw's load outcome, which may lead to its own write on the same row),
      so a read from outside
      would race those writes. A ``threading.Event`` hands the snapshot back;
      the wait for it is a bounded ``wait_until`` (R20) budgeted at the 30 s
      ``busy_timeout`` every aiosqlite connection sets (app/db/database.py),
      because the ``on_exit`` closure's write can legitimately hold the DB's
      lock that long under xdist load (R30).

    ``serving=True`` flips the row to 'loaded' first, as the driver does once
    the engine is up; ``False`` lands the crash on a row still 'loading' -- an
    engine that never came up.
    """
    alloc = _RecordingPortAllocator()
    client.app.state.port_allocator = alloc
    seen: dict = {}
    fired = threading.Event()

    async def fake_load(self, model, *, port, on_exit=None, overrides=None, runner=None):
        with sqlite3.connect(db_path) as db:
            if serving:
                db.execute("UPDATE models SET status='loaded' WHERE id=?", (model_id,))
            # What a live engine leaves in model_runtime; on_exit must clear it.
            db.execute(
                "INSERT INTO model_runtime(model_id, pid, port) VALUES (?, 4242, ?)",
                (model_id, port),
            )
            db.commit()
        seen["port"] = port
        seen["released_before"] = list(alloc.released)
        try:
            await on_exit(rc)
        finally:
            with sqlite3.connect(db_path) as db:
                seen["row"] = db.execute(
                    "SELECT status, last_error, prior_status FROM models WHERE id=?",
                    (model_id,),
                ).fetchone()
                (seen["runtime_rows"],) = db.execute(
                    "SELECT COUNT(*) FROM model_runtime WHERE model_id=?", (model_id,)
                ).fetchone()
            seen["released_after"] = list(alloc.released)
            fired.set()

    # The engine is gone: lmw's runner records ``stopped`` (the fixture's
    # default) and the warden's runner finishes without a write of its own.
    with patch("app.runtime.lmw_supervisor.LmwSupervisor.load", new=fake_load):
        r = client.post(f"/api/models/{model_id}/load", headers={**auth, **csrf_header(client)})
        assert r.status_code == 202, r.text
        # R30: the bare 10 s Event.wait flaked because the on_exit closure's
        # aiosqlite write can hold the DB's lock up to the 30 s busy_timeout
        # (app/db/database.py) under xdist load; the budget matches that.
        # Which connection holds the lock is not identified (open question).
        wait_until(
            fired.is_set,
            timeout_s=30,
            what="on_exit to fire inside the supervisor stub",
        )
        wait_until(
            lmw.runner.asked.is_set,
            timeout_s=30,
            what="the load runner to wait for lmw's outcome",
        )
    return seen


def test_on_exit_callback_flips_status_to_failed_and_releases_port(tmp_data_dir, client, lmw):
    """When the supervisor fires ``on_exit`` for an engine that WAS serving,
    the closure in ``start_engine`` owns three side effects, and each one is
    load-bearing for recovery:

    * ``status='failed'`` with the rc in ``last_error`` (the operator's view);
    * ``prior_status='loaded'`` -- the machine-readable "was serving" flag
      ``watchdog.wants_restart`` keys on. The 2026-08-18 11.5-hour outage was
      this write missing in effect: on_exit wrote a diagnosed last_error, the
      old string sentinel was displaced, and nothing ever restarted the model;
    * the ``model_runtime`` row cleared, or the UI keeps showing a dead pid. (The port goes back
      to the pool from the supervisor itself: lmw/tests/supervisor_models.rs::exit_releases_port_and_gpus.)

    Until now only ``wants_restart(prior_status=...)`` was tested -- the
    consumer -- which passes whether or not anything ever sets the flag.
    """
    client.get("/healthz")
    db_path = tmp_data_dir / "vllm-warden.db"
    _seed_done_with_pulled_model(db_path, allowed=[0, 1, 2, 3], gpus=[0, 1], model_id="crash-model")
    _stub_probe(client, [0, 1])
    auth = _jwt_login(client)

    seen = _drive_engine_crash(
        client, lmw, db_path, auth, model_id="crash-model", rc=139, serving=True
    )

    status, last_error, prior_status = seen["row"]
    assert status == "failed", f"expected failed, got {status!r}"
    assert "rc=139" in (last_error or ""), f"rc must reach last_error, got {last_error!r}"
    assert prior_status == "loaded", (
        "on_exit must record that the row WAS serving, or wants_restart() never "
        "picks it up and the engine stays dead until a human loads it"
    )
    assert seen["runtime_rows"] == 0, "model_runtime must not keep advertising a dead pid"
    assert seen["released_before"] == [], "sanity: nothing released before on_exit"
    # Verified finding #3: the supervisor returns the port when the engine exits (before on_exit);
    # on_exit releasing it again could free a port a newer engine already holds.
    assert seen["released_after"] == [], "on_exit must not release the port a second time"


def test_on_exit_during_a_first_load_does_not_flag_the_row_for_restart(tmp_data_dir, client, lmw):
    """The other half of the guard in ``on_exit``: a row that was still
    'loading' when the engine died never came up, so it earns no automatic
    restart -- retrying a bad config is a crash loop with a nicer name. The
    row still fails with the rc, the runtime row still goes, and the port
    still comes back."""
    client.get("/healthz")
    db_path = tmp_data_dir / "vllm-warden.db"
    _seed_done_with_pulled_model(db_path, allowed=[0, 1, 2, 3], gpus=[0, 1], model_id="never-up")
    _stub_probe(client, [0, 1])
    auth = _jwt_login(client)

    seen = _drive_engine_crash(client, lmw, db_path, auth, model_id="never-up", rc=1, serving=False)

    status, last_error, prior_status = seen["row"]
    assert status == "failed"
    assert "rc=1" in (last_error or "")
    assert (
        prior_status is None
    ), "a load that never reached 'loaded' must not be marked as having served"
    assert seen["runtime_rows"] == 0
    assert seen["released_after"] == []  # the supervisor owns the release (verified finding #3)


def test_unload_returns_409_when_supervisor_refuses(tmp_data_dir, client):
    """When the supervisor raises UnloadRefused, the route returns 409
    with the current state in the body."""
    from app.runtime.supervisor import ModelState, UnloadRefused

    client.get("/healthz")
    _seed_done_with_pulled_model(
        tmp_data_dir / "vllm-warden.db",
        allowed=[0, 1],
        gpus=[0],
        model_id="refused-model",
    )
    with sqlite3.connect(tmp_data_dir / "vllm-warden.db") as db:
        db.execute("UPDATE models SET status='loaded' WHERE id='refused-model'")
        db.commit()
    auth = _jwt_login(client)

    # #166 — the refusal is now surfaced synchronously via the fast
    # ``ensure_unloadable`` pre-flight check (the slow teardown moved to a
    # background task), so the 409 originates there rather than from ``unload``.
    sup_check = AsyncMock(side_effect=UnloadRefused("refused-model", ModelState.WARMING))
    with patch("app.runtime.lmw_supervisor.LmwSupervisor.ensure_unloadable", new=sup_check):
        r = client.post(
            "/api/models/refused-model/unload",
            headers={**auth, **csrf_header(client)},
        )
    assert r.status_code == 409
    assert "WARMING" in r.json()["detail"]


_GIB = 1024**3

# A config whose model-max (262144) blows the KV budget on a single A4000 —
# mirrors the tencent/Hy-MT2-1.8B footgun the preflight exists to catch.
_HUGE_CTX_CONFIG = {
    "hidden_size": 2048,
    "num_hidden_layers": 24,
    "num_attention_heads": 16,
    "num_key_value_heads": 16,
    "max_position_embeddings": 262144,
    "torch_dtype": "bfloat16",
}
# Inputs that make decide_preflight return cap/block for the huge-ctx config.
_A4000_VRAM = 16 * _GIB
_WEIGHTS_2B = 4 * _GIB


def _set_explicit_max_model_len(db_path, model_id, value):
    with sqlite3.connect(db_path) as db:
        db.execute("UPDATE models SET max_model_len = ? WHERE id = ?", (value, model_id))
        db.commit()


def test_load_blocks_explicit_max_model_len_that_wont_fit(tmp_data_dir, client):
    """FEATURE 1, Case B: an EXPLICIT max_model_len that won't fit must block
    with HTTP 422 ``wont_fit`` BEFORE any engine is spawned."""
    client.get("/healthz")
    db_path = tmp_data_dir / "vllm-warden.db"
    _seed_done_with_pulled_model(db_path, allowed=[0, 1, 2, 3], gpus=[0], model_id="toobig")
    # #175 physical-presence pre-flight fails closed on an empty probe; confirm
    # the seeded GPU is present so the flow reaches the KV-budget preflight.
    _stub_probe(client, [0])
    _set_explicit_max_model_len(db_path, "toobig", 262144)
    auth = _jwt_login(client)

    async def fake_inputs(settings, model, request):
        return _HUGE_CTX_CONFIG, _A4000_VRAM, _WEIGHTS_2B

    sup_load = AsyncMock()
    with (
        patch("app.models.routes_api._gather_preflight_inputs", new=fake_inputs),
        patch("app.runtime.lmw_supervisor.LmwSupervisor.load", new=sup_load),
    ):
        r = client.post("/api/models/toobig/load", headers={**auth, **csrf_header(client)})
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert detail["error_code"] == "wont_fit"
    assert "recommended_max_model_len" in detail
    assert detail["breakdown"]["total_vram"] == _A4000_VRAM
    # Engine must NOT have been spawned, and the row must be re-loadable.
    sup_load.assert_not_awaited()
    with sqlite3.connect(db_path) as db:
        status = db.execute("SELECT status FROM models WHERE id='toobig'").fetchone()[0]
    assert status == "pulled"


def test_load_auto_caps_null_max_model_len(tmp_data_dir, client):
    """FEATURE 1, Case A: a NULL max_model_len whose model-max won't fit is
    auto-capped — sup.load gets overrides={'max_model_len': <cap>} and the 202
    body carries ``context_capped``."""
    client.get("/healthz")
    db_path = tmp_data_dir / "vllm-warden.db"
    _seed_done_with_pulled_model(
        db_path, allowed=[0, 1, 2, 3], gpus=[0], model_id="capme"
    )  # max_model_len stays NULL from the seed
    # #175 physical-presence pre-flight fails closed on an empty probe; confirm
    # the seeded GPU is present so the flow reaches the KV-budget preflight.
    _stub_probe(client, [0])
    auth = _jwt_login(client)

    async def fake_inputs(settings, model, request):
        return _HUGE_CTX_CONFIG, _A4000_VRAM, _WEIGHTS_2B

    captured = {}

    async def fake_load(self, model, *, port, on_exit=None, overrides=None, runner=None):
        captured["overrides"] = overrides

    with (
        patch("app.models.routes_api._gather_preflight_inputs", new=fake_inputs),
        patch("app.runtime.lmw_supervisor.LmwSupervisor.load", new=fake_load),
    ):
        r = client.post("/api/models/capme/load", headers={**auth, **csrf_header(client)})
        # The runner reads the usual load times off the loop before the spawn:
        # wait for the spawn while the patch is still active.
        wait_until(lambda: "overrides" in captured, what="Supervisor.load to receive the overrides")
    assert r.status_code == 202
    cc = r.json()["context_capped"]
    assert cc["from"] == 262144
    assert cc["to"] < 262144
    assert cc["reason"] == "kv_cache_exceeds_vram"

    assert captured.get("overrides") == {"max_model_len": cc["to"]}


def test_load_crash_reports_diagnosed_last_error(tmp_data_dir, client):
    """FEATURE 2: when the engine crashes, the runner reads the engine-log tail
    and reports the parsed, actionable message as ``last_error`` (not the bare
    generic text)."""
    client.get("/healthz")
    db_path = tmp_data_dir / "vllm-warden.db"
    _seed_done_with_pulled_model(db_path, allowed=[0, 1, 2, 3], gpus=[0], model_id="crashy")
    # #175 physical-presence pre-flight fails closed on an empty probe; confirm
    # the seeded GPU is present so the flow reaches the engine-spawn/crash path.
    _stub_probe(client, [0])
    auth = _jwt_login(client)

    # Seed a fake engine log that the diagnostics parser will recognise as a
    # KV-cache overflow (real observed string, including vLLM's own fit estimate).
    logs_dir = tmp_data_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / "crashy.log").write_text(
        "ValueError: To serve at least one request with the models's max seq "
        "len (262144), (16.0 GiB KV cache is needed, which is larger than the "
        "available KV cache memory (9.6 GiB). Based on the available memory, "
        "the estimated maximum model length is 157216. Try increasing "
        "`gpu_memory_utilization` or decreasing `max_model_len`.\n"
    )

    async def fake_inputs(settings, model, request):
        # Fail open so the preflight does not pre-empt the crash path.
        return {}, 0, 0

    captured_on_exit = []

    async def fake_load(self, model, *, port, on_exit=None, overrides=None, runner=None):
        captured_on_exit.append(on_exit)
        # Flip to loaded as the real driver would, then fire on_exit(rc=1).
        with sqlite3.connect(db_path) as db:
            db.execute("UPDATE models SET status='loaded' WHERE id='crashy'")
            db.commit()
        if on_exit is not None:
            await on_exit(1)

    with (
        patch("app.models.routes_api._gather_preflight_inputs", new=fake_inputs),
        patch("app.runtime.lmw_supervisor.LmwSupervisor.load", new=fake_load),
    ):
        r = client.post("/api/models/crashy/load", headers={**auth, **csrf_header(client)})
        assert r.status_code == 202

        def _crash_row():
            with sqlite3.connect(db_path) as db:
                row = db.execute(
                    "SELECT status, last_error FROM models WHERE id='crashy'"
                ).fetchone()
            return row if row and row[0] == "failed" and row[1] else None

        # The spawn comes after the usual-times read: wait while the patch is active.
        row = wait_until(
            _crash_row, what="the crashy row to reach 'failed' with a diagnosed last_error"
        )
    assert row[0] == "failed"
    # The diagnosed message (with vLLM's estimate) replaced the generic text...
    assert "157216" in row[1]
    assert "max_model_len" in row[1]
    # ...and the rc is still appended for log correlation.
    assert "rc=1" in row[1]


def test_unload_force_query_param_bypasses_refusal(tmp_data_dir, client):
    """?force=true must call sup.unload with force=True and succeed even
    when the supervisor would otherwise refuse."""
    client.get("/healthz")
    _seed_done_with_pulled_model(
        tmp_data_dir / "vllm-warden.db",
        allowed=[0, 1],
        gpus=[0],
        model_id="force-model",
    )
    with sqlite3.connect(tmp_data_dir / "vllm-warden.db") as db:
        db.execute("UPDATE models SET status='loaded' WHERE id='force-model'")
        db.commit()
    auth = _jwt_login(client)

    captured = {}

    async def fake_unload(self, model_id, *, force=False):
        captured["force"] = force

    with patch("app.runtime.lmw_supervisor.LmwSupervisor.unload", new=fake_unload):
        r = client.post(
            "/api/models/force-model/unload?force=true",
            headers={**auth, **csrf_header(client)},
        )
    assert r.status_code == 202
    # #166 — teardown now runs in a background task, so the force flag is
    # observed asynchronously; wait for it rather than asserting inline.
    wait_until(
        lambda: "force" in captured,
        what="the background unload to run with the force flag",
    )
    assert captured["force"] is True


def test_unload_returns_202_immediately_even_when_teardown_is_slow(tmp_data_dir, client):
    """#166 regression — the unload route must NOT block the HTTP response on
    the (potentially many-second) engine teardown. A slow ``sup.unload`` used
    to keep the request open until the client/proxy disconnected, at which
    point the CSRF ``BaseHTTPMiddleware`` raised Starlette's
    ``RuntimeError("No response returned.")`` → HTTP 500, stranding the row in
    'unloading'. Teardown must run in a background task; the route returns 202
    promptly and the row reaches the terminal 'pulled' state asynchronously.
    """
    client.get("/healthz")
    _seed_done_with_pulled_model(
        tmp_data_dir / "vllm-warden.db",
        allowed=[0, 1],
        gpus=[0],
        model_id="slow-model",
    )
    with sqlite3.connect(tmp_data_dir / "vllm-warden.db") as db:
        db.execute("UPDATE models SET status='loaded' WHERE id='slow-model'")
        db.commit()
    auth = _jwt_login(client)

    async def slow_unload(self, model_id, *, force=False):
        await asyncio.sleep(1.0)  # simulate a large multi-GPU engine teardown

    with patch("app.runtime.lmw_supervisor.LmwSupervisor.unload", new=slow_unload):
        start = time.monotonic()
        r = client.post(
            "/api/models/slow-model/unload",
            headers={**auth, **csrf_header(client)},
        )
        elapsed = time.monotonic() - start
    assert r.status_code == 202
    # The response must come back well before the 1.0s teardown completes.
    assert elapsed < 0.5, f"unload blocked on teardown for {elapsed:.2f}s"

    # The background task must still drive the row to the terminal state.
    def _pulled_row():
        with sqlite3.connect(tmp_data_dir / "vllm-warden.db") as db:
            row = db.execute("SELECT status FROM models WHERE id='slow-model'").fetchone()
        return row if row and row[0] == "pulled" else None

    wait_until(
        _pulled_row,
        what="the row to reach terminal 'pulled' after the slow teardown",
    )


def test_load_422_when_configured_gpu_absent_from_probe(tmp_data_dir, client):
    """A model whose gpu_indices is allow-listed but physically absent must
    422 gpu_index_missing before the row flips to 'loading'."""
    client.get("/healthz")
    _seed_done_with_pulled_model(
        tmp_data_dir / "vllm-warden.db",
        allowed=[0, 1, 2, 3],
        gpus=[0, 2],
        model_id="ghost-gpu",
    )
    # Probe sees only GPU 0 — index 2 is gone (card pulled / re-indexed).
    client.app.state.gpu_probe_cache = _FakeProbeCache(_FakeSnap(gpus=[_FakeGpuLive(index=0)]))
    auth = _jwt_login(client)

    r = client.post("/api/models/ghost-gpu/load", headers={**auth, **csrf_header(client)})
    assert r.status_code == 422
    body = r.json()
    assert body["detail"]["error_code"] == "gpu_index_missing"
    assert body["detail"]["available"] == [0]
    assert "2" in body["detail"]["message"] or "[2]" in body["detail"]["message"]
    # Row must NOT have advanced to loading.
    with sqlite3.connect(tmp_data_dir / "vllm-warden.db") as db:
        status = db.execute("SELECT status FROM models WHERE id='ghost-gpu'").fetchone()[0]
    assert status == "pulled"


def test_load_passes_preflight_when_all_gpus_present(tmp_data_dir, client):
    """Allow-listed AND present gpu_indices passes the probe pre-flight (202)."""
    client.get("/healthz")
    _seed_done_with_pulled_model(
        tmp_data_dir / "vllm-warden.db",
        allowed=[0, 1, 2, 3],
        gpus=[0, 1],
        model_id="present-gpu",
    )
    client.app.state.gpu_probe_cache = _FakeProbeCache(
        _FakeSnap(gpus=[_FakeGpuLive(index=0), _FakeGpuLive(index=1)])
    )
    auth = _jwt_login(client)

    sup_load = AsyncMock()
    with patch("app.runtime.lmw_supervisor.LmwSupervisor.load", new=sup_load):
        r = client.post("/api/models/present-gpu/load", headers={**auth, **csrf_header(client)})
    assert r.status_code == 202


def test_load_422_when_probe_errored(tmp_data_dir, client):
    """When the probe itself errored there is no ground truth that any
    configured GPU is present, so the pre-flight must FAIL CLOSED (422
    gpu_index_missing) per spec — every configured index is unconfirmed."""
    client.get("/healthz")
    _seed_done_with_pulled_model(
        tmp_data_dir / "vllm-warden.db",
        allowed=[0, 1, 2, 3],
        gpus=[2],
        model_id="probe-err-gpu",
    )
    # GPU 2 is configured but the probe reports an error and zero GPUs;
    # with no ground truth the guard must 422 (fail closed).
    client.app.state.gpu_probe_cache = _FakeProbeCache(
        _FakeSnap(gpus=[], probe_error="nvidia-smi unavailable")
    )
    auth = _jwt_login(client)
    sup_load = AsyncMock()
    with patch("app.runtime.lmw_supervisor.LmwSupervisor.load", new=sup_load):
        r = client.post("/api/models/probe-err-gpu/load", headers={**auth, **csrf_header(client)})
    assert r.status_code == 422
    body = r.json()
    assert body["detail"]["error_code"] == "gpu_index_missing"
    assert body["detail"]["probe_error"] == "nvidia-smi unavailable"
    assert body["detail"]["available"] == []
    # Row must NOT have advanced to loading.
    with sqlite3.connect(tmp_data_dir / "vllm-warden.db") as db:
        status = db.execute("SELECT status FROM models WHERE id='probe-err-gpu'").fetchone()[0]
    assert status == "pulled"


def test_unload_teardown_error_still_lands_terminal(tmp_data_dir, client):
    """#166 — if the engine teardown raises an unexpected error, the row must
    NOT be left stranded in 'unloading'. The background task drives it to a
    terminal state (the engine is gone either way) so the operator never needs
    a control-plane restart to recover.
    """
    client.get("/healthz")
    _seed_done_with_pulled_model(
        tmp_data_dir / "vllm-warden.db",
        allowed=[0, 1],
        gpus=[0],
        model_id="boom-model",
    )
    with sqlite3.connect(tmp_data_dir / "vllm-warden.db") as db:
        db.execute("UPDATE models SET status='loaded' WHERE id='boom-model'")
        db.commit()
    auth = _jwt_login(client)

    async def boom_unload(self, model_id, *, force=False):
        raise RuntimeError("driver blew up mid-teardown")

    with patch("app.runtime.lmw_supervisor.LmwSupervisor.unload", new=boom_unload):
        r = client.post(
            "/api/models/boom-model/unload",
            headers={**auth, **csrf_header(client)},
        )
    assert r.status_code == 202

    def _terminal_row():
        with sqlite3.connect(tmp_data_dir / "vllm-warden.db") as db:
            row = db.execute("SELECT status FROM models WHERE id='boom-model'").fetchone()
        return row if row and row[0] in ("pulled", "failed") else None

    wait_until(
        _terminal_row,
        what="the row to reach a terminal status after the teardown error",
    )


# --- #236: force-unload must mean force -------------------------------------


def _seed_model_in_status(db_path, model_id, status):
    """Seed setup-done admin + one model parked in ``status``."""
    _seed_done_with_pulled_model(db_path, allowed=[0, 1], gpus=[0], model_id=model_id)
    with sqlite3.connect(db_path) as db:
        db.execute("UPDATE models SET status=? WHERE id=?", (status, model_id))
        db.commit()


def _wait_for_status(db_path, model_id, wanted):
    def _status():
        with sqlite3.connect(db_path) as db:
            row = db.execute("SELECT status FROM models WHERE id=?", (model_id,)).fetchone()
        return row[0] if row and row[0] in wanted else None

    return wait_until(_status, what=f"model '{model_id}' to reach one of {wanted}")


def test_force_unload_succeeds_from_loading(tmp_data_dir, client):
    """#236 — a warden that died mid-load leaves the row in 'loading' with no
    engine anywhere. Plain unload refuses (correctly); ``?force=true`` is the
    operator's escape hatch and used to refuse too, leaving hand-editing
    SQLite as the ONLY way out.

    The supervisor deliberately holds nothing here: that is exactly the state
    a restart leaves behind, and force must still drive the row terminal.
    """
    client.get("/healthz")
    db_path = tmp_data_dir / "vllm-warden.db"
    _seed_model_in_status(db_path, "stranded-model", "loading")
    auth = _jwt_login(client)

    r = client.post(
        "/api/models/stranded-model/unload?force=true",
        headers={**auth, **csrf_header(client)},
    )
    assert r.status_code == 202, r.text
    assert _wait_for_status(db_path, "stranded-model", ("pulled",)) == "pulled"


def test_force_unload_succeeds_from_unloading(tmp_data_dir, client):
    """The other transient status an interrupted teardown can strand."""
    client.get("/healthz")
    db_path = tmp_data_dir / "vllm-warden.db"
    _seed_model_in_status(db_path, "half-unloaded", "unloading")
    auth = _jwt_login(client)

    r = client.post(
        "/api/models/half-unloaded/unload?force=true",
        headers={**auth, **csrf_header(client)},
    )
    assert r.status_code == 202, r.text
    assert _wait_for_status(db_path, "half-unloaded", ("pulled",)) == "pulled"


def test_force_unload_kills_what_the_supervisor_still_holds(tmp_data_dir, client):
    """Force is not just a status rewrite: whatever the supervisor holds gets
    torn down, so a load that IS still running releases its GPUs."""
    client.get("/healthz")
    db_path = tmp_data_dir / "vllm-warden.db"
    _seed_model_in_status(db_path, "live-load", "loading")
    auth = _jwt_login(client)

    sup_unload = AsyncMock()
    with patch("app.runtime.lmw_supervisor.LmwSupervisor.unload", new=sup_unload):
        r = client.post(
            "/api/models/live-load/unload?force=true",
            headers={**auth, **csrf_header(client)},
        )
        assert r.status_code == 202, r.text
        assert _wait_for_status(db_path, "live-load", ("pulled",)) == "pulled"
    assert sup_unload.await_count == 1
    assert sup_unload.await_args.kwargs["force"] is True


def test_plain_unload_still_refuses_from_loading(tmp_data_dir, client):
    """The guard is unchanged without ``force``: unloading a load that is
    genuinely in flight is still a 409, not a silent kill."""
    client.get("/healthz")
    db_path = tmp_data_dir / "vllm-warden.db"
    _seed_model_in_status(db_path, "loading-model", "loading")
    auth = _jwt_login(client)

    r = client.post(
        "/api/models/loading-model/unload",
        headers={**auth, **csrf_header(client)},
    )
    assert r.status_code == 409
    assert "loading" in r.json()["detail"]


def test_force_unload_still_refuses_from_pulling(tmp_data_dir, client):
    """No engine is involved in a download, and this route's terminal status
    is 'pulled' — a lie for a half-finished pull. Boot reconciliation owns
    that case."""
    client.get("/healthz")
    db_path = tmp_data_dir / "vllm-warden.db"
    _seed_model_in_status(db_path, "pulling-model", "pulling")
    auth = _jwt_login(client)

    r = client.post(
        "/api/models/pulling-model/unload?force=true",
        headers={**auth, **csrf_header(client)},
    )
    assert r.status_code == 409


# --- #275 root cause: a superseded load must never clobber a newer one -----


def test_spawn_failure_does_not_clobber_a_newer_load_that_already_loaded(tmp_data_dir, client):
    """#278 slice 2, writer (2): when ``sup.load`` itself raises because another
    writer already owns the model ("model m already running"), the 'failed'
    write must not land on the row a NEWER load has since driven to 'loaded'.
    The guard is the generation this load captured before spawning: if it has
    moved, a newer load owns model_id and the terminal write is dropped.

    The stub runs on the app's event loop, so its own DB write goes through
    ``asyncio.to_thread``: a blocking ``sqlite3`` write there stalls the loop,
    and any lifespan writer (the stats sampler's execute-then-commit, the
    ledger, the audit log) holding the write lock across an ``await`` can then
    never reach its commit -- the stub sat in sqlite3's 5 s busy wait, raised
    "database is locked" before recording that it ran, and the test timed out
    under ``-n auto`` (gate-56). The sibling writer below holds that lock on
    purpose, so the interleaving is forced on every run instead of left to
    xdist scheduling."""
    client.get("/healthz")
    db_path = tmp_data_dir / "vllm-warden.db"
    _seed_done_with_pulled_model(db_path, allowed=[0, 1], gpus=[0], model_id="m")
    _stub_probe(client, [0])
    auth = _jwt_login(client)

    from app.db.database import open_db

    async def _sibling_writer_mid_transaction():
        """A lifespan-style writer that holds the write lock across an await:
        it commits on the loop's first free turn after the stub starts writing,
        and only this loop can run that commit."""
        began = asyncio.Event()
        stub_writing = asyncio.Event()

        async def hold():
            async with open_db(db_path) as db:
                await db.execute("BEGIN IMMEDIATE")
                began.set()
                await stub_writing.wait()
                await db.commit()

        task = asyncio.create_task(hold())
        await began.wait()
        return task, stub_writing

    async def _settle(task):
        done, _ = await asyncio.wait({task}, timeout=30)
        return task in done

    def _mark_loaded(model_id):
        with sqlite3.connect(db_path) as db:
            db.execute("UPDATE models SET status='loaded' WHERE id=?", (model_id,))
            db.commit()

    ran = []
    sibling: dict = {}

    async def fake_load(self, model, *, port, on_exit=None, overrides=None, runner=None):
        # A concurrent load already won: it owns the generation and drove the
        # row to 'loaded' before our spawn failed to start.
        self._generation[model.id] = self._generation.get(model.id, 0) + 1
        sibling["task"], stub_writing = await _sibling_writer_mid_transaction()
        stub_writing.set()
        await asyncio.to_thread(_mark_loaded, model.id)
        ran.append(1)
        raise RuntimeError("model m already running")

    with patch("app.runtime.lmw_supervisor.LmwSupervisor.load", new=fake_load):
        r = client.post("/api/models/m/load", headers={**auth, **csrf_header(client)})
        assert r.status_code == 202
        # The route registered its runner before answering; wait for it (and the
        # sibling writer) to finish instead of sleeping past the guarded except.
        runner = client.app.state.supervisor._load_runners["m"]
        assert client.portal.call(_settle, runner), "the load runner did not finish within 30 s"
        assert client.portal.call(
            _settle, sibling["task"]
        ), "the sibling writer did not commit within 30 s"
    assert ran == [1], "the failing spawn never got past its own DB write"

    with sqlite3.connect(db_path) as db:
        status, last_error = db.execute(
            "SELECT status, last_error FROM models WHERE id='m'"
        ).fetchone()
    assert status == "loaded", (
        f"a spawn that failed because a newer load already owns the model must not "
        f"write 'failed' over that load's row (status={status!r}, last_error={last_error!r})"
    )


# --- #278 slice 1: /load and the watchdog claim the model before touching it -


def _row_error(db_path, model_id):
    with sqlite3.connect(db_path) as db:
        return db.execute(
            "SELECT status, last_error FROM models WHERE id=?", (model_id,)
        ).fetchone()


def _row_state(db_path, model_id):
    with sqlite3.connect(db_path) as db:
        return db.execute(
            "SELECT status, prior_status FROM models WHERE id=?", (model_id,)
        ).fetchone()


def test_load_refuses_409_while_the_watchdog_holds_the_claim(tmp_data_dir, client):
    """#278 slice 1 — the watchdog is mid-restart and holds the claim. /load
    must refuse with 409 BEFORE writing anything: the row stays exactly as
    the restart left it, and no engine is spawned for the loser."""
    client.get("/healthz")
    db_path = tmp_data_dir / "vllm-warden.db"
    _seed_model_in_status(db_path, "clashed", "failed")
    _stub_probe(client, [0])
    auth = _jwt_login(client)

    sup = client.app.state.supervisor
    sup.claim("clashed", "watchdog")

    sup_load = AsyncMock()
    with patch("app.runtime.lmw_supervisor.LmwSupervisor.load", new=sup_load):
        r = client.post("/api/models/clashed/load", headers={**auth, **csrf_header(client)})

    assert r.status_code == 409
    assert "watchdog" in r.json()["detail"]
    assert _row_state(db_path, "clashed") == (
        "failed",
        None,
    ), "a refused /load must not touch the row the watchdog owns"
    sup_load.assert_not_awaited()


def test_load_admits_and_settles_the_claim_once_the_restart_releases(tmp_data_dir, client, lmw):
    """#278 slice 1 — refused while the watchdog holds the claim, admitted
    after it releases, and the claim is settled when the load runner
    completes (here the spawned load fails its warmup state check, but the
    settlement must not care WHY the runner ended)."""
    client.get("/healthz")
    db_path = tmp_data_dir / "vllm-warden.db"
    _seed_model_in_status(db_path, "clashed", "failed")
    _stub_probe(client, [0])
    auth = _jwt_login(client)

    sup = client.app.state.supervisor
    sup.claim("clashed", "watchdog")

    sup_load = AsyncMock()
    with patch("app.runtime.lmw_supervisor.LmwSupervisor.load", new=sup_load):
        r = client.post("/api/models/clashed/load", headers={**auth, **csrf_header(client)})
        assert r.status_code == 409, "still refused while the watchdog holds the claim"
        sup.release_claim("clashed", "watchdog")
        r = client.post("/api/models/clashed/load", headers={**auth, **csrf_header(client)})
        assert r.status_code == 202, r.text
        wait_until(
            lambda: sup_load.await_count >= 1, what="the admitted load to reach Supervisor.load"
        )
    wait_until(
        lambda: "clashed" not in lmw.claims,
        what="the claim to settle once the load runner completes",
    )


def test_load_settles_the_claim_when_the_health_check_times_out(tmp_data_dir, client, lmw):
    """#278 slice 1 — a load that fails its health check must still release
    the claim, so a stuck engine never wedges the model for the watchdog."""
    client.get("/healthz")
    db_path = tmp_data_dir / "vllm-warden.db"
    _seed_model_in_status(db_path, "clashed", "failed")
    _stub_probe(client, [0])
    auth = _jwt_login(client)

    sup_load = AsyncMock()
    lmw.runner.kind = "health_timeout"
    with (
        patch("app.runtime.lmw_supervisor.LmwSupervisor.load", new=sup_load),
        patch("app.runtime.lmw_supervisor.LmwSupervisor.is_running", return_value=True),
    ):
        r = client.post("/api/models/clashed/load", headers={**auth, **csrf_header(client)})
        assert r.status_code == 202, r.text
        wait_until(lambda: sup_load.await_count >= 1, what="the load to reach Supervisor.load")
        wait_until(
            lambda: "clashed" not in lmw.claims,
            what="the claim to settle once the health-timeout runner completes",
        )
    status, last_error = _row_error(db_path, "clashed")
    assert status == "failed"
    assert last_error is not None and "health timeout" in last_error


def test_load_releases_the_claim_when_preflight_rejects_the_model(tmp_data_dir, client, lmw):
    """#278 slice 1 — a synchronous 422 (wont_fit) between the claim and the
    spawn must release the claim, or the model would be wedged for the
    watchdog with nothing in flight."""
    client.get("/healthz")
    db_path = tmp_data_dir / "vllm-warden.db"
    _seed_done_with_pulled_model(db_path, allowed=[0, 1, 2, 3], gpus=[0], model_id="clashbig")
    _stub_probe(client, [0])
    _set_explicit_max_model_len(db_path, "clashbig", 262144)
    auth = _jwt_login(client)

    async def fake_inputs(settings, model, request):
        return _HUGE_CTX_CONFIG, _A4000_VRAM, _WEIGHTS_2B

    sup_load = AsyncMock()
    with (
        patch("app.models.routes_api._gather_preflight_inputs", new=fake_inputs),
        patch("app.runtime.lmw_supervisor.LmwSupervisor.load", new=sup_load),
    ):
        r = client.post("/api/models/clashbig/load", headers={**auth, **csrf_header(client)})
        assert r.status_code == 422
        assert r.json()["detail"]["error_code"] == "wont_fit"
    sup_load.assert_not_awaited()
    assert (
        "clashbig" not in lmw.claims
    ), "a wont_fit 422 must not leave the claim held for a load that never spawned"
