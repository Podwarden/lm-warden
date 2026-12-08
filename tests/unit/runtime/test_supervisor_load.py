import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.runtime.gpu_ownership import GpuConflict
from app.runtime.kv_store import REATTACH_WINDOW_S
from app.runtime.supervisor import EnginePinUnsupported, Supervisor
from tests.fakes.fake_engine import FakeDriver
from tests.unit.runtime.sup_kinds import KINDS, Harness


class _Settings:
    data_dir = "/data"
    hf_token_path = "/data/hf-token"
    hf_cache_dir = "/root/.cache/huggingface"
    load_max_s = 7200.0


class _M:
    id = "qwen"
    hf_repo = "Qwen/Qwen3.5-9B"
    hf_revision = "main"
    served_model_name = "qwen3.5-9b"
    gpu_indices = [1, 2]
    tensor_parallel_size = 2
    max_model_len = 8192
    dtype = "auto"
    gpu_memory_utilization = 0.90
    extra_env = {}


def _kind_settings(tmp_path):
    settings = _Settings()
    settings.data_dir = str(tmp_path)
    settings.hf_token_path = str(tmp_path / "hf-token")
    settings.hf_cache_dir = str(tmp_path / "hf")
    (tmp_path / "hf-token").write_text("hf_xxx")
    return settings


@pytest.fixture(params=KINDS)
async def h(request, tmp_path, monkeypatch):
    """Both supervisors; the Python one over ``FakeDriver``."""
    kw = {"driver": FakeDriver()} if request.param == "python" else {}
    harness = Harness(request.param, _kind_settings(tmp_path), monkeypatch, **kw)
    yield harness
    await harness.close()


@pytest.mark.asyncio
async def test_load_claims_gpus_and_spawns_subprocess(tmp_path):
    settings = _Settings()
    settings.data_dir = str(tmp_path)
    settings.hf_token_path = str(tmp_path / "hf-token")
    (tmp_path / "hf-token").write_text("hf_xxx")

    sup = Supervisor(settings)
    fake_proc = MagicMock()
    fake_proc.pid = 99999
    fake_proc.returncode = None

    with patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=fake_proc)) as spawn:
        await sup.load(_M(), port=10001)

    assert sup.gpus.owner_of(1) == "qwen"
    assert sup.gpus.owner_of(2) == "qwen"
    assert "qwen" in sup._handles
    kwargs = spawn.call_args.kwargs
    assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "1,2"
    assert "VW_ADMIN_PASSWORD" not in kwargs["env"]
    assert kwargs["start_new_session"] is True


@pytest.mark.asyncio
async def test_load_resolves_engine_image_from_model_channel(tmp_path):
    # A model carrying an engine axis (channel + vLLM version) gets its
    # image resolved and handed to the driver on spec.image (#161-min).
    settings = _Settings()
    settings.data_dir = str(tmp_path)
    settings.hf_token_path = str(tmp_path / "hf-token")
    (tmp_path / "hf-token").write_text("hf_xxx")
    driver = FakeDriver()
    sup = Supervisor(settings, driver=driver)
    m = _M()
    m.engine_channel = "cuda-stable"
    m.engine_vllm_version = "0.20.0"
    await sup.load(m, port=10001)
    assert driver.spawned[0].image == "vllm/vllm-openai:v0.20.0"


@pytest.mark.asyncio
async def test_load_without_engine_axis_leaves_image_none(tmp_path):
    # Legacy models (no engine axis) leave spec.image None so the driver
    # falls back to its default — the in-container path is unaffected.
    settings = _Settings()
    settings.data_dir = str(tmp_path)
    settings.hf_token_path = str(tmp_path / "hf-token")
    (tmp_path / "hf-token").write_text("hf_xxx")
    driver = FakeDriver()
    sup = Supervisor(settings, driver=driver)
    await sup.load(_M(), port=10001)
    assert driver.spawned[0].image is None


class _SubprocessStyleDriver(FakeDriver):
    """FakeDriver that, like the real in-container subprocess driver, cannot
    honor an engine-image pin."""

    supports_engine_image = False


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_load_refuses_pin_under_subprocess_driver(tmp_path, monkeypatch, kind):
    # A driver that cannot swap the engine image + a model carrying an engine
    # pin => load() raises EnginePinUnsupported BEFORE any GPU is claimed, so
    # the pin is never silently discarded (the #177 bug) and no GPU is held.
    # Behind lmw: LmwSubprocessDriver cannot either, and nothing reaches lmw.
    driver = _SubprocessStyleDriver()
    kw = {"driver": driver} if kind == "python" else {}
    h = Harness(kind, _kind_settings(tmp_path), monkeypatch, **kw)
    sup = h.sup
    m = _M()
    m.engine_channel = "cuda-stable"
    m.engine_vllm_version = "0.21.0"

    with pytest.raises(EnginePinUnsupported) as exc:
        await sup.load(m, port=10001)

    # The pinned image is named in the message so the operator can act.
    assert "0.21.0" in str(exc.value)
    # No GPU claimed, no driver spawn, no handle registered.
    assert sup.gpus.owner_of(1) is None
    assert sup.gpus.owner_of(2) is None
    assert driver.spawned == []
    assert h.fake is None or h.fake.requests == []
    assert "qwen" not in sup._handles


@pytest.mark.asyncio
async def test_load_legacy_model_ok_under_subprocess_driver(tmp_path):
    # A legacy model with no engine axis (image resolves to None) loads fine
    # under the subprocess driver — no regression for the default path.
    settings = _Settings()
    settings.data_dir = str(tmp_path)
    settings.hf_token_path = str(tmp_path / "hf-token")
    (tmp_path / "hf-token").write_text("hf_xxx")
    driver = _SubprocessStyleDriver()
    sup = Supervisor(settings, driver=driver)
    await sup.load(_M(), port=10001)
    assert driver.spawned[0].image is None
    assert sup.gpus.owner_of(1) == "qwen"


@pytest.mark.asyncio
async def test_load_pin_ok_under_docker_driver(tmp_path):
    # A driver that CAN swap the engine image honors the pin — load succeeds
    # and the resolved image reaches the driver on spec.image.
    settings = _Settings()
    settings.data_dir = str(tmp_path)
    settings.hf_token_path = str(tmp_path / "hf-token")
    (tmp_path / "hf-token").write_text("hf_xxx")
    driver = FakeDriver()
    driver.supports_engine_image = True
    sup = Supervisor(settings, driver=driver)
    m = _M()
    m.engine_channel = "cuda-stable"
    m.engine_vllm_version = "0.20.0"
    await sup.load(m, port=10001)
    assert driver.spawned[0].image == "vllm/vllm-openai:v0.20.0"
    assert sup.gpus.owner_of(1) == "qwen"


@pytest.mark.asyncio
async def test_load_conflict_releases_gpus(h):
    sup = h.sup

    m1 = _M()
    m1.id = "m1"
    m1.gpu_indices = [0, 1]
    m2 = _M()
    m2.id = "m2"
    m2.gpu_indices = [1, 2]

    await sup.load(m1, port=10001)
    with pytest.raises(GpuConflict):
        await sup.load(m2, port=10002)

    assert sup.gpus.owner_of(0) == "m1"
    assert sup.gpus.owner_of(1) == "m1"
    assert sup.gpus.owner_of(2) is None


@pytest.mark.asyncio
async def test_failed_load_releases_gpus(tmp_path):
    settings = _Settings()
    settings.data_dir = str(tmp_path)
    settings.hf_token_path = str(tmp_path / "hf-token")
    (tmp_path / "hf-token").write_text("hf_xxx")
    sup = Supervisor(settings)
    m = _M()

    with patch("asyncio.create_subprocess_exec", new=AsyncMock(side_effect=OSError("nope"))):
        with pytest.raises(OSError):
            await sup.load(m, port=10001)

    assert sup.gpus.owner_of(1) is None
    assert sup.gpus.owner_of(2) is None
    assert "qwen" not in sup._handles


@pytest.mark.asyncio
async def test_load_increments_get_generation_per_attempt(h):
    """#275 follow-up — a load runner (routes_api.start_engine) reads
    ``get_generation()`` right after ``load()`` returns, then compares it
    again before writing a terminal status, so a superseded attempt can tell
    it is no longer current. The counter must be monotonic per model_id,
    start above 0 (0 means "never loaded"), and survive an unload/reload
    cycle without resetting or repeating a value.
    """
    sup = h.sup
    m = _M()
    m.id = "gen-model"

    assert sup.get_generation(m.id) == 0

    await sup.load(m, port=10001)
    assert sup.get_generation(m.id) == 1

    await sup.unload(m.id, force=True)

    await sup.load(m, port=10002)
    assert sup.get_generation(m.id) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_load_reports_the_spawned_wrapper_pid_to_the_hook(tmp_path, monkeypatch, kind):
    """#278 slice 3 — the watchdog's session ledger must learn a wrapper pid at
    spawn time, not at the next tick: a wrapper that dies within one tick is
    never sampled by remember_wrapper_pids, and without the spawn-time record
    the orphans it fathered are unattributable. The supervisor reports through
    a hook so it never imports the watchdog."""
    seen: list[tuple[str, int]] = []

    def hook(model_id: str, pid: int) -> None:
        seen.append((model_id, pid))

    kw = {"driver": FakeDriver()} if kind == "python" else {}
    h = Harness(kind, _kind_settings(tmp_path), monkeypatch, on_wrapper_spawn=hook, **kw)
    m = _M()

    await h.sup.load(m, port=10001)

    assert seen == [("qwen", 4242)]
    await h.close()


# --- #278 slice 1: the per-model restart/load claim ---------------------------
#
# The watchdog's restart and an operator /load both claim the model before
# touching it; the loser backs off. The claim is synchronous, per-model, and
# released only by its holder.


async def test_claim_grants_to_first_holder_and_holds_for_others(h):
    sup = h.sup
    assert sup.claim("qwen", "watchdog") is None, "the first claimant wins"
    assert sup.claim("qwen", "load") == "watchdog", "a second holder hears who holds"
    assert sup.claim("other", "load") is None, "the claim is per-model"


async def test_claim_is_idempotent_for_the_same_holder(h):
    sup = h.sup
    assert sup.claim("qwen", "watchdog") is None
    assert sup.claim("qwen", "watchdog") is None, "re-claiming is how _restart re-enters"


async def test_release_claim_only_clears_for_the_holding_holder(h):
    sup = h.sup
    sup.claim("qwen", "watchdog")
    sup.release_claim("qwen", "load")
    assert sup.claim("qwen", "load") == "watchdog", "a non-holder must not free the claim"
    sup.release_claim("qwen", "watchdog")
    assert sup.claim("qwen", "load") is None, "the holder's release frees the model"


class _FakeKv:
    def __init__(self, ok=True):
        self.calls = 0
        self.ok = ok
        self.gen = 1
        self.up = ok
        self.listeners = []
        self.since = time.monotonic()  # when the current daemon turned healthy
        self.registered: set | None = None  # owners that registered with it, None: unknown
        self.pool: tuple | None = None  # (has a pool, why not)

    def healthy_since(self):
        return self.since

    def owners(self):
        return self.registered

    def daemon_pool(self):
        return self.pool

    async def ensure_running(self):
        self.calls += 1
        return self.ok

    def generation(self):
        return self.gen

    def healthy(self):
        return self.up

    def on_restart(self, cb):
        self.listeners.append(cb)


SHA = "c" * 40


async def _load_with_kv(tmp_path, kv_store_value, kv, *, cached=True, spawned=None):
    settings = _Settings()
    settings.data_dir = str(tmp_path)
    settings.hf_token_path = str(tmp_path / "hf-token")
    settings.db_path = tmp_path / "w.db"  # kv_launch_kwargs derives the key path from it
    settings.hf_cache_dir = str(tmp_path / "hf")
    if cached:  # the pulled model: refs/main names the commit the engine loads
        refs = tmp_path / "hf" / "models--Qwen--Qwen3.5-9B" / "refs"
        refs.mkdir(parents=True)
        (refs / "main").write_text(SHA)
    (tmp_path / "hf-token").write_text("hf_xxx")
    model = _M()
    model.kv_store = kv_store_value
    sup = Supervisor(settings, kv_store=kv)
    fake_proc = MagicMock()
    fake_proc.pid = 99999
    fake_proc.returncode = None
    spawn = AsyncMock(return_value=fake_proc)
    with patch("asyncio.create_subprocess_exec", new=spawn):
        await sup.load(model, port=10001)
    if spawned is not None:
        spawned.extend(str(a) for a in spawn.call_args.args)
    return sup


@pytest.mark.asyncio
async def test_load_waits_for_the_kv_daemon_when_kv_store_is_on(tmp_path, caplog):
    kv = _FakeKv(ok=False)
    sup = await _load_with_kv(tmp_path, "ram", kv)
    assert kv.calls == 1
    assert "qwen" in sup._handles  # unhealthy daemon: still loads
    assert "KV tier off until it is reloaded" in caplog.text


@pytest.mark.asyncio
async def test_load_does_not_wait_when_kv_store_is_off(tmp_path):
    kv = _FakeKv()
    await _load_with_kv(tmp_path, "off", kv)
    assert kv.calls == 0


@pytest.mark.asyncio
async def test_load_refuses_kv_store_under_the_docker_driver(tmp_path):
    """F1: a sibling engine container cannot reach the daemon; refuse before any GPU claim."""
    from app.runtime.kv_store import KvTierUnsupported

    settings = _Settings()
    settings.data_dir = str(tmp_path)
    settings.hf_token_path = str(tmp_path / "hf-token")
    settings.db_path = tmp_path / "w.db"
    settings.engine_driver = "docker"
    (tmp_path / "hf-token").write_text("hf_xxx")
    model = _M()
    model.kv_store = "ram"
    kv = _FakeKv()
    driver = FakeDriver()
    sup = Supervisor(settings, driver=driver, kv_store=kv)
    with pytest.raises(KvTierUnsupported, match="VW_ENGINE_DRIVER=docker"):
        await sup.load(model, port=10001)
    assert driver.spawned == []
    assert sup.gpus.owner_of(1) is None
    assert kv.calls == 0
    model.kv_store = "off"
    await sup.load(model, port=10001)
    assert len(driver.spawned) == 1


@pytest.mark.asyncio
async def test_kv_tier_is_reattaching_after_a_daemon_restart_then_on_again(tmp_path, caplog):
    """A restarted daemon: the engine reattaches by itself; the api says so, then "on"."""
    import logging

    kv = _FakeKv(ok=True)
    sup = await _load_with_kv(tmp_path, "ram", kv)
    assert sup.kv_tier("qwen") == {"state": "on", "reason": None, "generation": 1}
    kv.up = False
    assert sup.kv_tier("qwen")["state"] == "unavailable"
    kv.up, kv.gen, kv.since = True, 2, time.monotonic()
    caplog.set_level(logging.WARNING, logger="app.runtime.supervisor")
    for cb in kv.listeners:
        cb(2)
    tier = sup.kv_tier("qwen")
    assert tier["state"] == "reattaching" and tier["generation"] == 1
    assert "attaching" in tier["reason"]
    assert sup.kv_tiers() == {"qwen": tier}
    assert any(
        "qwen" in r.getMessage() and "until the engine reattaches" in r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING
    )
    kv.registered = {"someone-else"}  # the daemon knows other owners, not this one yet
    assert sup.kv_tier("qwen")["state"] == "reattaching"
    kv.registered = {"qwen"}  # the engine registered its namespaces with the new daemon
    assert sup.kv_tier("qwen") == {"state": "on", "reason": None, "generation": 2}
    assert sup._kv_loads["qwen"] == (2, None)  # remembered: no more asking
    await sup.unload("qwen", force=True)
    assert sup.kv_tier("qwen") is None


@pytest.mark.asyncio
async def test_reattaching_names_the_missing_pool_and_is_on_only_once_the_engine_is_back(tmp_path):
    kv = _FakeKv(ok=True)
    sup = await _load_with_kv(tmp_path, "ram", kv)
    kv.gen, kv.since = 2, time.monotonic()
    kv.pool = (False, "RAM pool 24 GiB does not fit /dev/shm 4 GiB")
    kv.registered = None  # the daemon withholds owners while it has no pool
    tier = sup.kv_tier("qwen")
    assert tier["state"] == "reattaching"
    assert "no RAM pool yet" in tier["reason"] and "24 GiB does not fit" in tier["reason"]
    kv.pool, kv.registered = (True, None), {"qwen"}
    assert sup.kv_tier("qwen")["state"] == "on"


@pytest.mark.asyncio
async def test_a_late_reattach_turns_off_until_reload_back_to_on(tmp_path):
    kv = _FakeKv(ok=True)
    sup = await _load_with_kv(tmp_path, "ram", kv)
    kv.gen, kv.since, kv.registered = 2, time.monotonic() - REATTACH_WINDOW_S - 1, set()
    assert sup.kv_tier("qwen")["state"] == "off_until_reload"
    kv.registered = {"qwen"}
    assert sup.kv_tier("qwen")["state"] == "on"


@pytest.mark.asyncio
async def test_an_engine_that_does_not_reattach_in_time_is_off_until_reload(tmp_path):
    kv = _FakeKv(ok=True)
    sup = await _load_with_kv(tmp_path, "ram", kv)
    kv.gen, kv.since = 2, time.monotonic() - REATTACH_WINDOW_S - 1
    kv.registered = set()
    tier = sup.kv_tier("qwen")
    assert tier["state"] == "off_until_reload"
    assert "did not reattach" in tier["reason"] and tier["generation"] == 1


@pytest.mark.asyncio
async def test_a_restarted_daemon_that_is_down_again_is_not_reattaching(tmp_path):
    kv = _FakeKv(ok=True)
    sup = await _load_with_kv(tmp_path, "ram", kv)
    kv.gen, kv.up, kv.since = 2, False, time.monotonic()
    assert sup.kv_tier("qwen")["state"] == "off_until_reload"


@pytest.mark.asyncio
async def test_a_daemon_that_cannot_say_who_registered_gets_the_whole_window(tmp_path):
    kv = _FakeKv(ok=True)
    sup = await _load_with_kv(tmp_path, "ram", kv)
    kv.gen, kv.since, kv.registered = 2, time.monotonic(), None
    assert sup.kv_tier("qwen")["state"] == "reattaching"


@pytest.mark.asyncio
async def test_kv_tier_is_off_until_reload_when_the_daemon_was_down_at_load(tmp_path):
    kv = _FakeKv(ok=False)
    sup = await _load_with_kv(tmp_path, "ram", kv)
    kv.up = True  # the daemon comes up later: this engine's connector is already off
    tier = sup.kv_tier("qwen")
    assert tier["state"] == "off_until_reload"
    assert "not healthy" in tier["reason"]


@pytest.mark.asyncio
async def test_kv_tier_is_none_for_a_model_without_the_tier(tmp_path):
    sup = await _load_with_kv(tmp_path, "off", _FakeKv())
    assert sup.kv_tier("qwen") is None
    assert sup.kv_tiers() == {}


def test_kv_store_admin_route_reports_daemon_and_tiers(client, tmp_data_dir):
    """F3: GET /api/system/kv-store shows the daemon generation and each engine's tier."""
    from tests.conftest import jwt_login, seed_admin_user

    client.get("/healthz")
    seed_admin_user(tmp_data_dir / "vllm-warden.db", allowed_gpu_indices=[0])
    r = client.get("/api/system/kv-store", headers=jwt_login(client))
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body["daemon"]) == {
        "healthy",
        "generation",
        "ram_requested_bytes",
        "ram_granted_bytes",
        "staging",
        "pool_error",
        "nvme_error",
        "nvme_cap_effective_bytes",
        "nvme_cap_note",
    }
    assert body["daemon"]["staging"] is None  # no daemon answers
    assert body["daemon"]["pool_error"] is None and body["daemon"]["nvme_error"] is None
    assert body["models"] == {}


def test_kv_store_admin_route_reports_requested_and_granted_ram(client, tmp_data_dir):
    """The daemon may shrink the pool to fit free memory: the route shows both sizes."""
    from types import SimpleNamespace

    from tests.conftest import jwt_login, seed_admin_user

    client.get("/healthz")
    seed_admin_user(tmp_data_dir / "vllm-warden.db", allowed_gpu_indices=[0])
    client.app.state.kv_store = SimpleNamespace(
        healthy=lambda: True,
        generation=lambda: 2,
        ram=lambda: {"requested_bytes": 16 << 30, "granted_bytes": 6 << 30},
        stats_client=lambda: SimpleNamespace(stats=lambda: {"staging": {"in_flight": 3}}),
    )
    r = client.get("/api/system/kv-store", headers=jwt_login(client))
    assert r.status_code == 200, r.text
    d = r.json()["daemon"]
    assert d == {
        "healthy": True,
        "generation": 2,
        "ram_requested_bytes": 16 << 30,
        "ram_granted_bytes": 6 << 30,
        "staging": {"in_flight": 3},
        "pool_error": None,
        "nvme_error": None,
        "nvme_cap_effective_bytes": None,
        "nvme_cap_note": None,
    }


def test_kv_store_admin_route_shows_the_pool_and_disk_guards(client, tmp_data_dir):
    """R16, R17: the daemon's pool error, disk error and effective cap reach the route."""
    from types import SimpleNamespace

    from tests.conftest import jwt_login, seed_admin_user

    client.get("/healthz")
    seed_admin_user(tmp_data_dir / "vllm-warden.db", allowed_gpu_indices=[0])
    stats = {
        "pool_error": "RAM pool 8 GiB does not fit /dev/shm 2 GiB",
        "nvme_error": None,
        "nvme_cap_effective_bytes": 34_500_000_000,
        "nvme_cap_note": "cap 250 GB clamped to 34.5 GB: the filesystem has 49.5 GB free "
        "and 15% is kept free",
    }
    client.app.state.kv_store = SimpleNamespace(
        healthy=lambda: True,
        generation=lambda: 1,
        ram=lambda: {"requested_bytes": 8 << 30, "granted_bytes": 0},
        pool_error=lambda: "RAM pool 8 GiB does not fit /dev/shm 2 GiB",
        stats_client=lambda: SimpleNamespace(stats=lambda: stats),
    )
    d = client.get("/api/system/kv-store", headers=jwt_login(client)).json()["daemon"]
    assert d["pool_error"] == "RAM pool 8 GiB does not fit /dev/shm 2 GiB"
    assert d["nvme_error"] is None
    assert d["nvme_cap_effective_bytes"] == 34_500_000_000
    assert d["nvme_cap_note"].startswith("cap 250 GB clamped to 34.5 GB")


def test_kv_store_admin_route_shows_a_refused_start(client, tmp_data_dir):
    """No daemon was started (the pool did not fit, no disk folder): the api's own reason."""
    from types import SimpleNamespace

    from tests.conftest import jwt_login, seed_admin_user

    client.get("/healthz")
    seed_admin_user(tmp_data_dir / "vllm-warden.db", allowed_gpu_indices=[0])
    client.app.state.kv_store = SimpleNamespace(
        healthy=lambda: False,
        generation=lambda: 0,
        ram=lambda: {"requested_bytes": None, "granted_bytes": None},
        pool_error=lambda: "RAM pool 8 GiB does not fit /dev/shm 2 GiB",
        stats_client=lambda: None,
    )
    d = client.get("/api/system/kv-store", headers=jwt_login(client)).json()["daemon"]
    assert d["pool_error"] == "RAM pool 8 GiB does not fit /dev/shm 2 GiB"
    assert d["nvme_error"] is None and d["nvme_cap_note"] is None


@pytest.mark.asyncio
async def test_load_keys_the_tier_by_the_resolved_commit(tmp_path):
    """F6: hf_revision 'main' becomes the commit in the cache, never the branch name."""
    import json

    argv: list[str] = []
    sup = await _load_with_kv(tmp_path, "ram", _FakeKv(), spawned=argv)
    extra = json.loads(argv[argv.index("--kv-transfer-config") + 1])["kv_connector_extra_config"]
    assert extra["revision"] == SHA and extra["tokenizer_revision"] == SHA
    assert sup.kv_tier("qwen")["state"] == "on"


@pytest.mark.asyncio
async def test_load_with_an_unresolvable_revision_runs_with_the_tier_off(tmp_path, caplog):
    """F6: no commit for 'main' in the cache: the engine loads without the connector."""
    import logging

    caplog.set_level(logging.WARNING, logger="app.runtime.supervisor")
    argv: list[str] = []
    sup = await _load_with_kv(tmp_path, "ram", _FakeKv(), cached=False, spawned=argv)
    assert "--kv-transfer-config" not in argv
    assert "qwen" in sup._handles
    tier = sup.kv_tier("qwen")
    assert tier["state"] == "off_until_reload" and "not in the model cache" in tier["reason"]
    assert any("KV tier off" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_running_kv_workers_are_the_gpus_of_engines_that_use_the_store(tmp_path):
    kv = _FakeKv(ok=True)
    sup = await _load_with_kv(tmp_path, "ram", kv)
    assert sup._kv_running_workers() == len(sup.gpus.all_claims()) >= 1
    sup.gpus._owner[7] = "someone-without-the-tier"  # a GPU held by an engine with no tier
    assert sup._kv_running_workers() == len(sup.gpus.all_claims()) - 1
    await sup.unload("qwen", force=True)
    assert sup._kv_running_workers() == 0
