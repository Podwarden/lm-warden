"""``LmwSupervisor.unload``: what the Python side still does on an unload (cancel
the load runner, drop the mirror) with the engine table in the stand-in
``FakeLmw``. The terminate escalation and the GPU release are lmw's
(lmw/tests/supervisor_models.rs)."""

import asyncio

import pytest

from app.runtime.supervisor import ModelState, UnloadRefused
from tests.unit.runtime.lmw_sup import make_supervisor, register, stop_watchers, unloads


class _Settings:
    load_max_s = 7200.0


def _settings(tmp_path):
    s = _Settings()
    s.data_dir = str(tmp_path)
    s.hf_token_path = str(tmp_path / "tok")
    s.hf_cache_dir = str(tmp_path / "hf-cache")
    (tmp_path / "tok").write_text("hf_x")
    return s


@pytest.fixture
def sup_fake(tmp_path, monkeypatch):
    return make_supervisor(_settings(tmp_path), monkeypatch)


@pytest.fixture(autouse=True)
async def _stop_watchers():
    yield
    await stop_watchers()


@pytest.mark.asyncio
async def test_unload_sigterms_then_releases_gpus(sup_fake):
    sup, fake = sup_fake
    await register(sup, state=ModelState.READY, gpus=(0, 1))

    with unloads(fake) as sent:
        await sup.unload("m1")
    assert sent[-1] == ("m1", False)
    assert "m1" not in sup._handles
    assert sup.gpus.owner_of(0) is None


@pytest.mark.asyncio
async def test_unload_cancels_the_registered_load_runner_task(sup_fake):
    """#275 root cause — a force-unload of a model stuck in LOADING must
    cancel the load runner (routes_api.start_engine's wait_for_health +
    warmup task) directly, not just the engine process. Left running, that
    task keeps awaiting health on an engine this unload just killed and
    eventually times out on its OWN schedule, writing a terminal status onto
    whatever row now owns model_id -- possibly a newer load that has since
    superseded this one, while its replacement engine keeps running
    unaffected (podwarden/apps/lm-warden#275).

    ``Task.cancel()`` only REQUESTS cancellation; it lands at the runner's
    next await, so this waits for the cancellation to land (bounded) instead
    of relying on an incidental loop yield inside ``unload()`` — on Python
    3.12+ ``asyncio.wait_for`` awaits the coroutine inline, so a
    non-suspending mock terminate yields nothing and the immediate
    ``cancelled()`` assertion raced (planner iter 40).
    """
    sup, fake = sup_fake
    await register(sup, state=ModelState.LOADING, gpus=(0, 1))

    runner_started = asyncio.Event()

    async def fake_runner():
        runner_started.set()
        await asyncio.sleep(60)

    runner_task = asyncio.create_task(fake_runner())
    sup.register_load_runner("m1", runner_task)
    await runner_started.wait()

    with unloads(fake):
        await sup.unload("m1", force=True)

    done, _ = await asyncio.wait({runner_task}, timeout=1.0)
    assert (
        runner_task in done and runner_task.cancelled()
    ), "force-unload must cancel the in-flight load runner"


@pytest.mark.asyncio
async def test_unload_does_not_touch_a_finished_load_runner(sup_fake):
    """A load runner that already completed (its task is done) must not be
    touched -- only a still-running runner needs cancelling."""
    sup, fake = sup_fake
    await register(sup, state=ModelState.LOADING, gpus=(0,))

    async def finished_runner():
        return None

    runner_task = asyncio.create_task(finished_runner())
    sup.register_load_runner("m1", runner_task)
    await runner_task  # let it actually finish before unload runs

    with unloads(fake):
        await sup.unload("m1", force=True)

    assert runner_task.cancelled() is False
    assert runner_task.exception() is None


@pytest.mark.asyncio
async def test_ensure_unloadable_raises_for_transient_state(sup_fake):
    """#166 — the fast pre-flight check refuses a model in a transient state
    (no force) so the route can return 409 synchronously, without touching the
    engine."""
    sup, fake = sup_fake
    await register(sup, state=ModelState.WARMING)

    with unloads(fake) as sent:
        with pytest.raises(UnloadRefused):
            await sup.ensure_unloadable("m1", force=False)
        # force overrides the refusal
        await sup.ensure_unloadable("m1", force=True)
        # READY state is always unloadable
        await sup.mark_ready("m1")
        await sup.ensure_unloadable("m1", force=False)
    assert sent == []  # a pre-flight only: nothing is unloaded
