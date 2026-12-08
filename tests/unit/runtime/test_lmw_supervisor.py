"""``LmwSupervisor``: the supervisor's state in ``lmw`` (app/runtime/lmw_supervisor.py).

A stand-in for lmw's model table routes (tests/unit/runtime/fake_lmw.py) is
served through ``lmw_internal._transport``; the supervisor builds the real
launch plan and sends it with the claim in ``POST models/<id>/load``.
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from app.runtime import lmw_supervisor
from app.runtime.engine.lmw_driver import LmwDockerDriver, LmwHandle, LmwSubprocessDriver
from app.runtime.gpu_ownership import GpuConflict
from app.runtime.lmw_supervisor import (
    LmwPortAllocator,
    LmwSupervisor,
    configure_admission,
)
from app.runtime.port_alloc import PortExhausted
from app.runtime.supervisor import ModelState, UnloadRefused
from app.runtime.unified_admission import KvReserve
from app.system import lmw_internal
from tests.unit.runtime.fake_lmw import FakeLmw

SECRET = "ab" * 32
URL = "http://127.0.0.1:9"


class _Settings:
    load_max_s = 7200.0
    engine_driver = "local"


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
    extra_env: dict = {}


def _model(model_id: str = "qwen", gpus: list[int] | None = None, name: str | None = None) -> _M:
    m = _M()
    m.id = model_id
    m.gpu_indices = [1, 2] if gpus is None else gpus
    m.tensor_parallel_size = len(m.gpu_indices)
    m.served_model_name = name or f"{model_id}-served"
    return m


_made: list[LmwSupervisor] = []


@pytest.fixture(autouse=True)
async def _stop_watchers() -> Any:
    """Cancel the exit watchers a test left polling (models it did not unload)."""
    yield
    tasks = [t for sup in _made for t in sup._watchers.values() if not t.done()]
    _made.clear()
    for t in tasks:
        t.cancel()
    if tasks:
        await asyncio.wait(tasks)


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeLmw:
    monkeypatch.setenv(lmw_internal.ENV_BEHIND, "1")
    monkeypatch.setenv(lmw_internal.ENV_URL, URL)
    monkeypatch.setenv(lmw_internal.ENV_SECRET, SECRET)
    lmw_internal.take_env()
    f = FakeLmw(secret=SECRET)
    monkeypatch.setattr(lmw_internal, "_transport", f.transport())
    monkeypatch.setattr(lmw_supervisor, "RETRY_S", 0.0)
    return f


def _settings(tmp_path) -> _Settings:
    s = _Settings()
    s.data_dir = str(tmp_path)
    s.hf_token_path = str(tmp_path / "hf-token")
    s.hf_cache_dir = str(tmp_path / "hf")
    (tmp_path / "hf-token").write_text("hf_xxx")
    return s


def _sup(tmp_path, **kw: Any) -> LmwSupervisor:
    kw.setdefault("driver", LmwSubprocessDriver(log_dir=str(tmp_path / "logs")))
    sup = LmwSupervisor(_settings(tmp_path), **kw)
    _made.append(sup)
    return sup


async def _bounded(aw: Any) -> Any:
    return await asyncio.wait_for(aw, timeout=5)


async def _settled() -> None:
    for _ in range(20):
        await asyncio.sleep(0)


# ---- load --------------------------------------------------------------------


async def test_load_sends_claim_spawn_and_meta_and_fills_the_mirror(fake, tmp_path):
    spawned: list[tuple[str, int]] = []
    sup = _sup(tmp_path, on_wrapper_spawn=lambda mid, pid: spawned.append((mid, pid)))
    await sup.load(_model(), port=10007, overrides={"max_model_len": 4096})

    [body] = fake.bodies("models/qwen/load")
    assert body["port"] == 10007
    assert body["claim"] == {
        "gpu_indices": [1, 2],
        "label": "qwen-served",
        "weights_bytes": None,
        "kv": None,
    }
    spawn = body["spawn"]
    assert set(spawn) == {"model_id", "argv", "env", "log_dir", "log_max_bytes"}
    assert spawn["model_id"] == "qwen"
    assert "--port" in spawn["argv"] and "10007" in spawn["argv"]
    assert spawn["env"]["CUDA_VISIBLE_DEVICES"] == "1,2"
    meta = body["meta"]
    assert meta["overrides"] == {"max_model_len": 4096}
    assert meta["engine_model_id"] == sup.get_engine_model_id("qwen")
    assert meta["label"] == "qwen-served"
    assert meta["variant"]["model_id"] == "qwen"

    assert sup.get_port("qwen") == 10007
    assert sup.get_host("qwen") == "127.0.0.1"
    assert sup.get_state("qwen") is ModelState.LOADING
    assert sup.get_generation("qwen") == 1
    assert sup.get_pid("qwen") == 4242
    assert sup.is_running("qwen")
    assert sup.get_overrides("qwen") == {"max_model_len": 4096}
    assert sup.get_variant("qwen") is not None
    handle = sup.get_handle("qwen")
    assert isinstance(handle, LmwHandle) and handle.run_id == fake.entries["qwen"].run_id
    assert sup._handles["qwen"] is handle
    assert sup.gpus.owner_of(1) == "qwen" and sup.gpus.all_claims() == {1: "qwen", 2: "qwen"}
    assert sup.parent_pid_to_model() == {4242: "qwen"}
    assert sup.live_engine_ids() == {"qwen"}
    assert spawned == [("qwen", 4242)]


async def test_spawn_body_is_the_drivers_own(fake, tmp_path):
    drv = LmwDockerDriver(image="vllm/vllm-openai:v1", log_dir=str(tmp_path / "logs"))
    sup = _sup(tmp_path, driver=drv)
    fake.docker = True
    await sup.load(_model(gpus=[0]), port=10001)
    [body] = fake.bodies("models/qwen/load")
    assert body["spawn"]["driver"] == "docker"
    assert body["spawn"]["image"] == "vllm/vllm-openai:v1"
    assert body["spawn"]["port"] == 10001
    assert body["spawn"]["gpu_indices"] == [0]
    assert sup.get_host("qwen") == "vllm-warden-engine-qwen"


@pytest.mark.parametrize("docker", [False, True], ids=["local", "docker"])
async def test_load_timeout_is_none_only_for_docker(fake, tmp_path, docker):
    seen: list[httpx.Request] = []
    inner = fake.handle

    def spy(req: httpx.Request) -> Any:
        seen.append(req)
        return inner(req)

    kw: dict[str, Any] = {}
    if docker:
        fake.docker = True
        kw["driver"] = LmwDockerDriver(image="vllm/vllm-openai:v1", log_dir=str(tmp_path))
    with patch.object(lmw_internal, "_transport", httpx.MockTransport(spy)):
        await _sup(tmp_path, **kw).load(_model(), port=10001)
    [load] = [r for r in seen if r.url.path.endswith("/load")]
    # A docker load may pull its image: no read timeout. A local one is a fork.
    want = None if docker else lmw_supervisor.LOCAL_LOAD_TIMEOUT_S
    assert load.extensions["timeout"]["read"] == want
    assert load.extensions["timeout"]["connect"] == (
        lmw_internal.CONNECT_TIMEOUT_S if docker else lmw_supervisor.LOCAL_LOAD_TIMEOUT_S
    )
    assert lmw_supervisor.LOCAL_LOAD_TIMEOUT_S == 90.0


async def test_already_running_is_refused_from_the_mirror(fake, tmp_path):
    sup = _sup(tmp_path)
    await sup.load(_model(), port=10001)
    n = len(fake.requests)
    with pytest.raises(RuntimeError) as exc:
        await sup.load(_model(), port=10002)
    assert str(exc.value) == "model qwen already running"
    assert [p for _, p, _ in fake.requests[n:] if p.endswith("/load")] == []


async def test_already_running_from_lmw_is_the_same_error(fake, tmp_path):
    fake.register("qwen", port=10003, gpu_indices=[])
    sup = _sup(tmp_path)
    with pytest.raises(RuntimeError) as exc:
        await sup.load(_model(gpus=[5]), port=10001)
    assert type(exc.value) is RuntimeError
    assert str(exc.value) == "model qwen already running"
    assert sup.get_port("qwen") is None


async def test_gpu_conflict_is_checked_before_the_plan_with_todays_text(fake, tmp_path):
    fake.register("other", port=10003, gpu_indices=[1], meta={"label": "llama-70b"})
    sup = _sup(tmp_path)
    with patch("app.runtime.backends.vllm.VllmBackend.plan", side_effect=AssertionError("planned")):
        with pytest.raises(GpuConflict) as exc:
            await sup.load(_model(), port=10001)
    assert str(exc.value) == (
        "GPU 1 is already serving 'llama-70b' — unload it first, or load this "
        "model on a free GPU. LM Warden runs one loaded model per GPU."
    )
    assert fake.bodies("models/qwen/load") == []


async def test_gpu_conflict_plural_text_names_the_id_without_a_label(fake, tmp_path):
    fake.register("other", port=10003, gpu_indices=[1, 2])
    with pytest.raises(GpuConflict) as exc:
        await _sup(tmp_path).load(_model(), port=10001)
    assert str(exc.value) == (
        "GPUs 1 ('other'), 2 ('other') are already serving other models — unload it "
        "first, or load this model on a free GPU. LM Warden runs one loaded model per GPU."
    )


async def test_gpu_conflict_answered_by_lmw_maps_to_gpu_conflict(fake, tmp_path):
    text = "GPU 2 is already serving 'x' — unload it first."
    fake.load_answer = httpx.Response(409, json={"detail": text, "kind": "gpu_conflict"})
    sup = _sup(tmp_path)
    with pytest.raises(GpuConflict) as exc:
        await sup.load(_model(), port=10001)
    assert str(exc.value) == text
    assert sup.get_port("qwen") is None and sup.gpus.all_claims() == {}


async def test_unified_admission_skips_the_gpu_precheck(fake, tmp_path):
    fake.admission = {"kind": "unified", "budget_bytes": 10**12}
    fake.register("other", port=10003, gpu_indices=[1])
    sup = _sup(tmp_path, admission_kind="unified", estimate=lambda m: 5, kv_estimate=None)
    await sup.load(_model(gpus=[1]), port=10001)
    assert "models" not in fake.paths("GET")
    assert sup.gpus.all_claims() == {}


async def test_unified_claim_carries_the_sizes(fake, tmp_path):
    seen: list[Any] = []

    def kv(model: Any, overrides: Any) -> KvReserve:
        seen.append(overrides)
        return KvReserve(nbytes=123, context=8192, firm=True)

    sup = _sup(tmp_path, admission_kind="unified", estimate=lambda m: 5000, kv_estimate=kv)
    await sup.load(_model(gpus=[0]), port=10001, overrides={"max_model_len": 8192})
    [body] = fake.bodies("models/qwen/load")
    assert body["claim"] == {
        "gpu_indices": [0],
        "label": "qwen-served",
        "weights_bytes": 5000,
        "kv": {"nbytes": 123, "context": 8192, "firm": True},
    }
    assert seen == [{"max_model_len": 8192}]


@pytest.mark.parametrize("outcome", ["none", "raises"])
async def test_unknown_kv_shape_is_sent_as_null(fake, tmp_path, outcome):
    def kv(model: Any, overrides: Any) -> KvReserve | None:
        if outcome == "raises":
            raise ValueError("bad config.json")
        return None

    sup = _sup(tmp_path, admission_kind="unified", estimate=lambda m: 4096, kv_estimate=kv)
    await sup.load(_model(gpus=[0]), port=10001)
    [body] = fake.bodies("models/qwen/load")
    assert body["claim"]["kv"] is None
    assert body["claim"]["weights_bytes"] == 4096


async def test_no_kv_estimator_is_sent_as_zero_kv(fake, tmp_path):
    sup = _sup(tmp_path, admission_kind="unified", estimate=lambda m: 4096, kv_estimate=None)
    await sup.load(_model(gpus=[0]), port=10001)
    [body] = fake.bodies("models/qwen/load")
    assert body["claim"]["kv"] == {"nbytes": 0, "context": 0, "firm": False}


@pytest.mark.parametrize(("estimate", "sent"), [(lambda m: -1, -1), (lambda m: 1 / 0, 0)])
async def test_unknown_weights_are_sent_for_lmw_to_refuse(fake, tmp_path, estimate, sent):
    sup = _sup(tmp_path, admission_kind="unified", estimate=estimate, kv_estimate=None)
    await sup.load(_model(gpus=[0]), port=10001)
    [body] = fake.bodies("models/qwen/load")
    assert body["claim"]["weights_bytes"] == sent


async def test_unified_defaults_to_todays_estimators(fake, tmp_path):
    sup = _sup(tmp_path, admission_kind="unified")
    assert sup._estimate is not None and sup._kv_estimate is not None


_GIB = 1024**3


def _unified_sup(tmp_path, *, budget: int, weights: int, **kw: Any) -> LmwSupervisor:
    return _sup(
        tmp_path,
        admission_kind="unified",
        budget_bytes=budget,
        estimate=lambda m: weights,
        kv_estimate=None,
        **kw,
    )


_BUILD_FAILS = "llama.cpp needs a resolved model_path"


async def test_unified_size_unknown_is_refused_before_the_build(fake, tmp_path):
    sup = _unified_sup(tmp_path, budget=10 * _GIB, weights=0)
    with patch("app.runtime.backends.vllm.VllmBackend.plan", side_effect=ValueError(_BUILD_FAILS)):
        with pytest.raises(GpuConflict) as exc:
            await sup.load(_model(gpus=[0]), port=10001)
    assert str(exc.value) == (
        "Cannot load 'qwen-served': its size could not be measured (are the model "
        "files downloaded?). Refusing rather than admit it at zero cost."
    )
    assert fake.bodies("models/qwen/load") == []


async def test_unified_budget_unknown_is_refused_before_the_build(fake, tmp_path):
    sup = _unified_sup(tmp_path, budget=0, weights=5)
    with patch("app.runtime.backends.vllm.VllmBackend.plan", side_effect=ValueError(_BUILD_FAILS)):
        with pytest.raises(GpuConflict) as exc:
            await sup.load(_model(gpus=[0]), port=10001)
    assert str(exc.value).startswith(
        "Cannot load 'qwen-served': the unified-memory budget could not be determined"
    )


async def test_unified_over_budget_is_refused_before_the_build(fake, tmp_path):
    from app.runtime.unified_admission import UnifiedMemoryAdmission

    sup = _unified_sup(tmp_path, budget=10 * _GIB, weights=6 * _GIB)
    await sup.load(_model("big", gpus=[0]), port=10001)
    sup._estimate = lambda m: 5 * _GIB
    with patch("app.runtime.backends.vllm.VllmBackend.plan", side_effect=ValueError(_BUILD_FAILS)):
        with pytest.raises(GpuConflict) as exc:
            await sup.load(_model(gpus=[0]), port=10002)
    want = (
        "Not enough unified memory to load 'qwen-served': it needs about 5.0 GiB of a "
        "10.0 GiB model budget; 6.0 GiB is already used by 'big-served' (6.0 GiB) — "
        "unload a model first, or load a smaller one."
    )
    assert str(exc.value) == want
    # Byte for byte what the Python admission said for the same two loads.
    py = UnifiedMemoryAdmission(budget_bytes=10 * _GIB, estimate=lambda m: m.size, kv_estimate=None)
    big, small = _model("big"), _model()
    big.size, small.size = 6 * _GIB, 5 * _GIB
    py.claim("big", [0], label="big-served", model=big)
    with pytest.raises(GpuConflict) as py_exc:
        py.claim("qwen", [0], label="qwen-served", model=small)
    assert str(py_exc.value) == want
    assert fake.bodies("models/qwen/load") == []
    # Once the big model exits, the same load fits.
    fake.exit_engine("big", 0)
    await _bounded(sup._watchers["big"])
    await sup.load(_model(gpus=[0]), port=10002)
    assert sup._unified == {"qwen": ("qwen-served", 5 * _GIB)}


async def test_spawn_failure_maps_as_the_driver_does(fake, tmp_path):
    fake.load_answer = httpx.Response(
        409,
        json={
            "detail": "spawn failed",
            "errno": 2,
            "strerror": "No such file or directory",
            "filename": "vllm",
        },
    )
    ports = LmwPortAllocator()
    sup = _sup(tmp_path, ports=ports)
    port = ports.allocate()
    with pytest.raises(FileNotFoundError) as exc:
        await sup.load(_model(), port=port)
    assert str(exc.value) == "[Errno 2] No such file or directory: 'vllm'"
    # The port stays with the caller, as Supervisor.load leaves it.
    assert fake.bodies("ports/release") == []
    assert port in fake.used
    assert sup.get_port("qwen") is None and sup.gpus.all_claims() == {}


async def test_lost_answer_after_register_force_unloads_and_lmw_frees_the_port(fake, tmp_path):
    ports = LmwPortAllocator()
    sup = _sup(tmp_path, ports=ports)
    port = ports.allocate()
    fake.drop_after_register = True
    with pytest.raises(lmw_internal.Unavailable):
        await sup.load(_model(), port=port)
    assert fake.bodies("models/qwen/unload") == [{"force": True}]
    assert "qwen" not in fake.entries
    assert port not in fake.used and fake.gpus == {}
    assert sup.get_port("qwen") is None and not sup.is_running("qwen")
    # The generation is the last load's that Python saw (none): a runner that
    # compares it does not take this failure for a newer load.
    assert sup.get_generation("qwen") == 0
    # The caller's release (start_engine on a failed load) is now a no-op.
    ports.release(port)
    assert fake.bodies("ports/release") == []
    # The next load gets lmw's next generation.
    fake.drop_after_register = False
    await sup.load(_model(), port=ports.allocate())
    assert sup.get_generation("qwen") == 2


async def test_lost_answer_without_register_releases_the_port_once(fake, tmp_path):
    ports = LmwPortAllocator()
    sup = _sup(tmp_path, ports=ports)
    port = ports.allocate()
    fake.load_answer = httpx.ReadError("connection reset")
    with pytest.raises(lmw_internal.Unavailable) as exc:
        await sup.load(_model(), port=port)
    assert exc.value.reason == "lmw could not load the model: connection reset"
    assert fake.bodies("ports/release") == [{"port": port}]
    assert port not in fake.used
    ports.release(port)  # the caller's own release
    assert fake.bodies("ports/release") == [{"port": port}]


_UNLOAD_FAILS = {
    "unload-500": {"unload_answer": httpx.Response(500, json={"detail": "boom"})},
    "unload-transport": {"unload_answer": httpx.ReadTimeout("timed out")},
    "snapshot-fails": {"snapshot_answer": httpx.ConnectError("refused")},
}


@pytest.mark.parametrize("registered", [False, True], ids=["unregistered", "registered"])
@pytest.mark.parametrize("failure", list(_UNLOAD_FAILS))
async def test_a_failed_reconcile_never_frees_the_port(fake, tmp_path, failure, registered):
    """Ruling 5: when the settling of a lost load fails, nobody knows who holds the
    port (lmw may still register on it, or already gave it to another load), so
    neither the supervisor nor the caller's own release may free it."""
    ports = LmwPortAllocator()
    sup = _sup(tmp_path, ports=ports)
    port = ports.allocate()
    if registered:
        fake.drop_after_register = True
    else:
        fake.load_answer = httpx.ReadError("connection reset")
    for name, value in _UNLOAD_FAILS[failure].items():
        setattr(fake, name, value)
    with pytest.raises(lmw_internal.Unavailable):
        await sup.load(_model(), port=port)
    ports.release(port)  # start_engine's release after the failed load
    assert fake.bodies("ports/release") == []
    if failure != "snapshot-fails":
        assert port in fake.used  # leaked in lmw: the safe failure


async def test_unload_failure_is_worded_once(fake, tmp_path):
    sup = _sup(tmp_path)
    await sup.load(_model(), port=10001)
    fake.unload_answer = httpx.Response(500, json={"detail": "boom"})
    with pytest.raises(lmw_internal.Unavailable) as exc:
        await sup.unload("qwen", force=True)
    assert exc.value.reason == "lmw could not unload the model: HTTP 500: boom"
    fake.unload_answer = None
    await sup.load(_model("other", gpus=[3]), port=10002)
    fake.unload_answer = httpx.ConnectError("refused")
    with pytest.raises(lmw_internal.Unavailable) as exc:
        await sup.unload("other", force=True)
    assert exc.value.reason == "lmw could not unload the model: connection refused"


async def test_a_load_lmw_did_not_take_is_not_a_spawn_failure(fake, tmp_path):
    fake.load_answer = httpx.Response(422, json={"detail": "bad body"})
    with pytest.raises(lmw_internal.Unavailable) as exc:
        await _sup(tmp_path).load(_model(), port=10001)
    assert exc.value.reason == "lmw refused the load: HTTP 422: bad body"


async def test_cancelled_load_settles_what_lmw_registered(fake, tmp_path):
    ports = LmwPortAllocator()
    sup = _sup(tmp_path, ports=ports)
    port = ports.allocate()
    fake.load_delay = 0.2
    task = asyncio.create_task(sup.load(_model(), port=port))
    for _ in range(100):
        if fake.bodies("models/qwen/load"):
            break
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await _bounded(task)
    # lmw registered the model after the caller left; the load forced it out.
    assert fake.bodies("models/qwen/unload") == [{"force": True}]
    assert fake.entries == {} and port not in fake.used and fake.gpus == {}
    assert fake.generations["qwen"] == 1
    assert sup.get_port("qwen") is None


# ---- marks -------------------------------------------------------------------


async def test_marks_move_the_state_in_lmw_and_the_mirror(fake, tmp_path):
    sup = _sup(tmp_path)
    await sup.load(_model(), port=10001)
    await sup.mark_warming("qwen")
    assert sup.get_state("qwen") is ModelState.WARMING
    assert fake.entries["qwen"].state == "warming"
    await sup.mark_ready("qwen")
    assert sup.get_state("qwen") is ModelState.READY
    assert fake.bodies("models/qwen/state") == [{"to": "warming"}, {"to": "ready"}]


async def test_bad_mark_is_todays_runtime_error(fake, tmp_path):
    sup = _sup(tmp_path)
    await sup.load(_model(), port=10001)
    with pytest.raises(RuntimeError) as exc:
        await sup.mark_ready("qwen")
    assert str(exc.value) == "cannot mark ready from state ModelState.LOADING: expected WARMING"
    assert sup.get_state("qwen") is ModelState.LOADING
    with pytest.raises(RuntimeError) as exc:
        await sup.mark_warming("nope")
    assert str(exc.value) == "cannot mark warming from state None: expected LOADING"


# ---- unload ------------------------------------------------------------------


async def test_unload_ready_model(fake, tmp_path):
    ports = LmwPortAllocator()
    sup = _sup(tmp_path, ports=ports)
    port = ports.allocate()
    await sup.load(_model(), port=port)
    handle = sup.get_handle("qwen")
    await sup.mark_warming("qwen")
    await sup.mark_ready("qwen")
    await sup.unload("qwen")
    assert fake.bodies("models/qwen/unload") == [{"force": False}]
    assert sup.get_port("qwen") is None and sup.get_state("qwen") is None
    assert sup.gpus.all_claims() == {} and "qwen" not in sup._handles
    assert isinstance(handle, LmwHandle) and handle.returncode == -15
    assert sup.get_generation("qwen") == 1  # never reset
    assert port not in fake.used
    ports.release(port)  # lmw returned it with the model: a no-op here
    assert fake.bodies("ports/release") == []


async def test_unload_refused_locally_with_todays_text(fake, tmp_path):
    sup = _sup(tmp_path)
    await sup.load(_model(), port=10001)
    with pytest.raises(UnloadRefused) as exc:
        await sup.unload("qwen")
    assert str(exc.value) == (
        "refusing to unload model 'qwen': state is LOADING, not READY "
        "(pass force=True to override)"
    )
    assert fake.bodies("models/qwen/unload") == []
    assert sup.is_running("qwen")
    assert not sup._watchers["qwen"].done()
    await sup.ensure_unloadable("qwen", force=True)
    with pytest.raises(UnloadRefused):
        await sup.ensure_unloadable("qwen")


async def test_unload_refused_by_lmw_keeps_the_mirror_and_the_watcher(fake, tmp_path):
    exits: list[int] = []

    async def on_exit(rc: int) -> None:
        exits.append(rc)

    sup = _sup(tmp_path)
    await sup.load(_model(), port=10001, on_exit=on_exit)
    sup._state["qwen"] = ModelState.READY  # the mirror says READY, lmw says loading
    with pytest.raises(UnloadRefused) as exc:
        await sup.unload("qwen")
    assert exc.value.state is ModelState.LOADING
    assert str(exc.value) == fake._do_unload("qwen", False).json()["detail"]
    assert sup.get_state("qwen") is ModelState.READY and sup.is_running("qwen")
    fake.exit_engine("qwen", 3)
    await _bounded(sup._watchers["qwen"])
    assert exits == [3]


async def test_unload_of_an_unknown_model_succeeds(fake, tmp_path):
    sup = _sup(tmp_path)
    await sup.unload("ghost")
    assert fake.bodies("models/ghost/unload") == [{"force": True}]


async def test_unload_cancels_runner_before_calling_lmw(fake, tmp_path):
    sup = _sup(tmp_path)
    await sup.load(_model(), port=10001)
    watcher = sup._watchers["qwen"]
    runner = asyncio.create_task(asyncio.sleep(60))
    sup.register_load_runner("qwen", runner)
    await asyncio.sleep(0)
    at_unload: list[tuple[bool, bool]] = []

    def watch(method: str, path: str, body: Any) -> None:
        if path == "models/qwen/unload":
            at_unload.append((watcher.done(), runner.cancelling() > 0 or runner.done()))

    fake.on_request = watch
    await sup.unload("qwen", force=True)
    assert at_unload == [(True, True)]
    done, _ = await asyncio.wait({runner}, timeout=1.0)
    assert runner in done and runner.cancelled()


async def test_unload_releases_the_mirror_when_lmw_is_unreachable(fake, tmp_path, monkeypatch):
    sup = _sup(tmp_path)
    await sup.load(_model(), port=10001)

    def down(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(lmw_internal, "_transport", httpx.MockTransport(down))
    with pytest.raises(lmw_internal.Unavailable):
        await sup.unload("qwen", force=True)
    assert sup.get_port("qwen") is None and sup.gpus.all_claims() == {}


# ---- exit --------------------------------------------------------------------


async def test_exit_watcher_calls_on_exit_once(fake, tmp_path):
    exits: list[int] = []

    async def on_exit(rc: int) -> None:
        exits.append(rc)

    ports = LmwPortAllocator()
    sup = _sup(tmp_path, ports=ports)
    port = ports.allocate()
    await sup.load(_model(), port=port, on_exit=on_exit)
    watcher = sup._watchers["qwen"]
    fake.exit_engine("qwen", -9)
    await _bounded(watcher)
    await _settled()
    assert exits == [-9]
    assert sup.get_port("qwen") is None and not sup.is_running("qwen")
    assert sup.gpus.all_claims() == {} and "qwen" not in sup._watchers
    assert sup.get_generation("qwen") == 1
    assert port not in fake.used
    ports.release(port)
    assert fake.bodies("ports/release") == []
    # A reload is a new generation with its own watcher.
    await sup.load(_model(), port=ports.allocate(), on_exit=on_exit)
    assert sup.get_generation("qwen") == 2
    await sup.unload("qwen", force=True)
    await _settled()
    assert exits == [-9]


async def test_exit_poll_names_the_generation(fake, tmp_path):
    seen: list[httpx.Request] = []
    inner = fake.handle

    def spy(req: httpx.Request) -> Any:
        seen.append(req)
        return inner(req)

    with patch.object(lmw_internal, "_transport", httpx.MockTransport(spy)):
        sup = _sup(tmp_path)
        await sup.load(_model(), port=10001)
        for _ in range(50):
            if any(r.url.path.endswith("/exit") for r in seen):
                break
            await asyncio.sleep(0.01)
        [poll] = [r for r in seen if r.url.path.endswith("/exit")]
        assert poll.url.path == "/internal/v1/models/qwen/exit"
        assert dict(poll.url.params) == {"generation": "1", "timeout_s": "30"}
        await sup.unload("qwen", force=True)


async def test_unload_never_runs_on_exit(fake, tmp_path):
    exits: list[int] = []

    async def on_exit(rc: int) -> None:
        exits.append(rc)

    sup = _sup(tmp_path)
    await sup.load(_model(), port=10001, on_exit=on_exit)
    await asyncio.sleep(0.05)  # the watcher is in its long poll
    await sup.unload("qwen", force=True)
    await asyncio.sleep(0.05)
    assert exits == []


async def test_a_stale_watcher_does_not_touch_a_newer_load(fake, tmp_path):
    exits: list[int] = []

    async def on_exit(rc: int) -> None:
        exits.append(rc)

    sup = _sup(tmp_path)
    await sup.load(_model(), port=10001, on_exit=on_exit)
    handle = sup.get_handle("qwen")
    assert isinstance(handle, LmwHandle)
    # A watcher of generation 1 that learns of its exit only now, after
    # generation 2 registered: the mirror's generation decides.
    sup._entry_gen["qwen"] = 2
    fake.exit_engine("qwen", 1)
    await _bounded(sup._watchers["qwen"])
    assert exits == [] and sup.get_port("qwen") == 10001


# ---- the hot path --------------------------------------------------------------


async def test_hot_getters_make_no_http_call(fake, tmp_path):
    sup = _sup(tmp_path)
    await sup.load(_model(), port=10001)
    await asyncio.sleep(0.05)  # the watcher's first long poll is out
    n = len(fake.requests)

    def fail(method: str, path: str, body: Any) -> None:
        raise AssertionError(f"hot path called lmw: {method} {path}")

    fake.on_request = fail
    for mid in ("qwen", "absent"):
        sup.get_port(mid)
        sup.get_host(mid)
        sup.get_variant(mid)
        sup.get_overrides(mid)
        sup.get_engine_model_id(mid)
        sup.get_generation(mid)
        sup.is_running(mid)
        sup.get_state(mid)
        sup.get_pid(mid)
        sup.get_handle(mid)
    sup.gpus.owner_of(1)
    sup.gpus.all_claims()
    sup.parent_pid_to_model()
    sup.live_engine_ids()
    assert len(fake.requests) == n
    fake.on_request = None
    await sup.unload("qwen", force=True)


# ---- claims, gpus ----------------------------------------------------------------


async def test_claims_live_in_lmw(fake, tmp_path):
    sup = _sup(tmp_path)
    assert sup.claim("qwen", "watchdog") is None
    assert sup.claim("qwen", "load") == "watchdog"
    assert sup.claim("qwen", "watchdog") is None
    sup.release_claim("qwen", "load")
    assert fake.claims == {"qwen": "watchdog"}
    sup.release_claim("qwen", "watchdog")
    assert fake.claims == {}
    assert fake.bodies("models/qwen/claim")[0] == {"holder": "watchdog"}


async def test_release_claim_never_raises(fake, tmp_path, monkeypatch):
    sup = _sup(tmp_path)

    def down(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(lmw_internal, "_transport", httpx.MockTransport(down))
    sup.release_claim("qwen", "load")
    with pytest.raises(lmw_internal.Unavailable):
        sup.claim("qwen", "load")


async def test_gpus_claim_and_release_are_not_for_callers(fake, tmp_path):
    sup = _sup(tmp_path)
    with pytest.raises(RuntimeError):
        sup.gpus.claim("qwen", [0])
    with pytest.raises(RuntimeError):
        sup.gpus.release("qwen")
    assert sup.gpus.owner_of(0) is None


async def test_kv_running_workers_reads_the_gpu_mirror(fake, tmp_path):
    sup = _sup(tmp_path)
    await sup.load(_model(), port=10001)
    sup._kv_loads["qwen"] = (1, None)
    assert sup._kv_running_workers() == 2
    await sup.unload("qwen", force=True)


# ---- ports ---------------------------------------------------------------------


def test_port_allocator_allocates_lowest_first_and_reuses_released(fake):
    ports = LmwPortAllocator()
    assert ports.allocate() == 10000
    assert ports.allocate() == 10001
    ports.release(10000)
    ports.release(10000)  # not out any more: no call
    assert fake.bodies("ports/release") == [{"port": 10000}]
    assert ports.allocate() == 10000


def test_port_holders_are_counted(fake):
    ports = LmwPortAllocator()
    p = ports.allocate()
    ports.forget(p)  # lmw freed it with its model
    ports.forget(p)  # never below zero
    ports.release(p)
    assert fake.bodies("ports/release") == []
    fake.free.insert(0, p)
    fake.used.discard(p)
    assert ports.allocate() == p
    ports.release(p)
    assert fake.bodies("ports/release") == [{"port": p}]


async def test_a_late_exit_cannot_take_the_port_from_the_next_load(fake, tmp_path):
    """lmw frees P when A exits; a new load is handed P before A's watcher runs
    its forget. That forget must not take P from the new load: when the new load
    fails, its release still returns P to lmw."""
    ports = LmwPortAllocator()
    sup = _sup(tmp_path, ports=ports)
    p = ports.allocate()
    await sup.load(_model("a", gpus=[0]), port=p)
    watcher = sup._watchers["a"]
    fake.exit_engine("a", 1)  # lmw: entry gone, P back at the front
    assert ports.allocate() == p  # the next load gets P before the watcher ran
    await _bounded(watcher)
    ports.release(p)  # that load failed
    assert fake.bodies("ports/release") == [{"port": p}]
    assert p not in fake.used


async def test_a_self_exit_stops_routing_before_the_lock(fake, tmp_path):
    exits: list[int] = []

    async def on_exit(rc: int) -> None:
        exits.append(rc)

    sup = _sup(tmp_path)
    await sup.load(_model(), port=10001, on_exit=on_exit)
    watcher = sup._watchers["qwen"]
    async with sup._lock:  # a long load of another model holds it
        fake.exit_engine("qwen", 7)
        for _ in range(100):
            if sup.get_port("qwen") is None:
                break
            await asyncio.sleep(0.01)
        assert sup.get_port("qwen") is None and sup.get_host("qwen") is None
        assert exits == []
    await _bounded(watcher)
    await _settled()
    assert exits == [7]
    assert sup.get_state("qwen") is None


def test_port_exhausted_is_todays_error(fake):
    fake.free.clear()
    with pytest.raises(PortExhausted) as exc:
        LmwPortAllocator().allocate()
    assert str(exc.value) == "no free ports in subprocess range"


# ---- admission -------------------------------------------------------------------


async def test_configure_admission_gpus(fake):
    got = await configure_admission("linux")
    assert (got.kind, got.configured) == ("gpus", True)
    assert fake.bodies("admission") == [{"kind": "gpus"}]


async def test_configure_admission_unified_sends_todays_budget(fake, monkeypatch):
    async def budget() -> int:
        return 48 * 1024**3

    monkeypatch.setattr("app.runtime.unified_admission.unified_budget", budget)
    got = await configure_admission("apple")
    assert (got.kind, got.configured) == ("unified", True)
    assert fake.bodies("admission") == [{"kind": "unified", "budget_bytes": 48 * 1024**3}]


async def test_configure_admission_refused_does_not_fail_startup(fake):
    fake.gpus[0] = "busy"
    got = await configure_admission("linux")
    assert (got.kind, got.configured, got.body) == ("gpus", False, {"kind": "gpus"})


async def test_pending_admission_is_sent_before_the_next_load(fake, tmp_path):
    body = {"kind": "unified", "budget_bytes": 10**12}
    sup = _sup(
        tmp_path,
        admission_kind="unified",
        admission_pending=body,
        estimate=lambda m: 5,
        kv_estimate=None,
    )
    fake.gpus[9] = "busy"  # lmw still refuses: the load fails with why
    with pytest.raises(lmw_internal.Unavailable) as exc:
        await sup.load(_model(gpus=[0]), port=10001)
    assert exc.value.reason == (
        "lmw could not set the load admission: HTTP 409: admission already has claims"
    )
    assert fake.bodies("models/qwen/load") == []
    fake.gpus.clear()
    await sup.load(_model(gpus=[0]), port=10001)
    assert fake.admission == body
    await sup.unload("qwen", force=True)
    await sup.load(_model(gpus=[0]), port=10002)
    assert fake.bodies("admission") == [body, body]  # once taken, not sent again


def test_supervisor_needs_an_lmw_driver(tmp_path):
    with pytest.raises(TypeError):
        LmwSupervisor(_settings(tmp_path), driver=object())


# ---- wiring (app.main._build_supervisor) -----------------------------------------


class _AppSettings:
    load_max_s = 7200.0

    def __init__(self, tmp_path, *, engine_spawn: str = "") -> None:
        self.engine_driver = "local"
        self.engine_spawn = engine_spawn
        self.hf_cache_dir = str(tmp_path / "hf")
        self.data_dir = str(tmp_path)
        self.hf_token_path = str(tmp_path / "hf-token")
        self.engine_log_max_bytes = 777


async def test_behind_lmw_the_state_lives_in_lmw(fake, tmp_path):
    from app.main import _build_supervisor

    ports, sup = await _build_supervisor(
        _AppSettings(tmp_path), profile="linux", kv_store=None, on_wrapper_spawn=None
    )
    assert type(ports) is LmwPortAllocator
    assert type(sup) is LmwSupervisor
    assert sup._port_pool is ports
    assert isinstance(sup.driver, LmwSubprocessDriver)
    assert sup._admission_kind == "gpus" and sup._admission_pending is None
    assert fake.bodies("admission") == [{"kind": "gpus"}]


async def test_behind_lmw_the_app_starts_with_the_internal_api_down(fake, tmp_path, monkeypatch):
    from app.main import _build_supervisor

    def down(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(lmw_internal, "_transport", httpx.MockTransport(down))
    _, sup = await _build_supervisor(
        _AppSettings(tmp_path), profile="linux", kv_store=None, on_wrapper_spawn=None
    )
    assert type(sup) is LmwSupervisor
    assert sup._admission_pending == {"kind": "gpus"}


async def test_behind_lmw_on_apple_lmw_admits_by_unified_memory(fake, tmp_path, monkeypatch):
    from app.main import _build_supervisor

    async def budget() -> int:
        return 7 * 1024**3

    monkeypatch.setattr("app.runtime.unified_admission.unified_budget", budget)
    _, sup = await _build_supervisor(
        _AppSettings(tmp_path), profile="apple", kv_store=None, on_wrapper_spawn=None
    )
    assert type(sup) is LmwSupervisor and sup._admission_kind == "unified"
    assert fake.bodies("admission") == [{"kind": "unified", "budget_bytes": 7 * 1024**3}]


@pytest.mark.parametrize("behind", [True, False])
async def test_rollback_keeps_todays_python_objects(fake, tmp_path, monkeypatch, behind):
    from app.main import _build_supervisor
    from app.runtime.gpu_ownership import GpuOwnership
    from app.runtime.port_alloc import PortAllocator
    from app.runtime.supervisor import Supervisor

    if not behind:
        monkeypatch.delenv(lmw_internal.ENV_BEHIND)
    settings = _AppSettings(tmp_path, engine_spawn="python" if behind else "")
    ports, sup = await _build_supervisor(
        settings, profile="linux", kv_store=None, on_wrapper_spawn=None
    )
    assert type(ports) is PortAllocator
    assert type(sup) is Supervisor
    assert type(sup.gpus) is GpuOwnership
    assert fake.requests == []


async def test_behind_lmw_the_wrapper_ledger_is_not_wired(fake, tmp_path):
    """MR5a: lmw keeps the ledger (its engine table), so the spawn-time hook that feeds
    the Python one is not wired behind lmw."""
    from app.main import _build_supervisor

    def hook(model_id: str, pid: int) -> None:
        raise AssertionError("not behind lmw")

    _, sup = await _build_supervisor(
        _AppSettings(tmp_path), profile="linux", kv_store=None, on_wrapper_spawn=hook
    )
    assert type(sup) is LmwSupervisor
    assert sup._on_wrapper_spawn is None


@pytest.mark.parametrize("behind", [True, False])
async def test_rollback_keeps_the_wrapper_ledger_wired(fake, tmp_path, monkeypatch, behind):
    from app.main import _build_supervisor

    def hook(model_id: str, pid: int) -> None:
        pass

    if not behind:
        monkeypatch.delenv(lmw_internal.ENV_BEHIND)
    settings = _AppSettings(tmp_path, engine_spawn="python" if behind else "")
    _, sup = await _build_supervisor(
        settings, profile="linux", kv_store=None, on_wrapper_spawn=hook
    )
    assert sup._on_wrapper_spawn is hook
