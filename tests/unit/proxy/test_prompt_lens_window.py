"""The memory window: under memory-only, Prompt Lens forgets events a window after they happen.

``PromptLensHub(max_age_s=...)`` and ``PromptLensMediaStore(max_age_s=...)`` drop what was
published more than ``max_age_s`` ago, from the shared ring, every key window and every read.
A live request's start (and its kvsig) stays while the request runs, and ages from its
``request_end``. The section store's TTL becomes the window. ``max_age_s=None`` is today's
behaviour. Time is an injected clock (``t = [0.0]``), never a sleep.
"""

from __future__ import annotations

import asyncio
import shutil
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

from app.lens.text_policy import ENV
from app.proxy import prompt_lens
from app.proxy.prompt_lens import (
    PromptLensHub,
    PromptLensMediaStore,
    run_sweeper,
    sweep_interval_s,
)
from app.proxy.prompt_lens_sections import PromptLensSections

WINDOW = 900.0
RID = "r1"


def _hub(t: list[float], max_age_s: float | None = WINDOW) -> PromptLensHub:
    return PromptLensHub(max_age_s=max_age_s, clock=lambda: t[0])


def _start(req: str = "g1", rid: str = RID, tid: str = "k") -> dict[str, Any]:
    return {
        "type": "request_start",
        "req_id": req,
        "token_id": tid,
        "request_id": rid,
        "prompt": "hello",
        "ts": 1.0,
    }


def _delta(req: str = "g1", tid: str = "k", text: str = "tok") -> dict[str, Any]:
    return {"type": "delta", "req_id": req, "token_id": tid, "text": text}


def _end(req: str = "g1", tid: str = "k") -> dict[str, Any]:
    return {"type": "request_end", "req_id": req, "token_id": tid}


def _full_request(hub: PromptLensHub) -> None:
    hub.publish(_start())
    hub.publish(_delta())
    hub.publish(_end())


def test_events_older_than_the_window_are_gone() -> None:
    t = [0.0]
    hub = _hub(t)
    _full_request(hub)

    t[0] = 899.0
    assert len(hub.events()) == 3
    assert len(hub.key_events("k")) == 3
    assert len(hub.subscribe_key("k")[1]) == 3
    assert hub.key_start_of("k", RID) is not None

    t[0] = 901.0
    assert hub.events() == []
    assert hub.key_events("k") == []
    assert hub.subscribe_key("k")[1] == []
    assert hub.key_start_of("k", RID) is None
    assert hub.subscribe()[1] == []


def test_publish_evicts_the_old_end_of_the_ring() -> None:
    t = [0.0]
    hub = _hub(t)
    _full_request(hub)
    t[0] = 901.0
    hub.publish(_start(req="g2", rid="r2"))
    assert [e["req_id"] for e in hub.events()] == ["g2"]
    assert [e["req_id"] for e in hub.key_events("k")] == ["g2"]


def test_live_start_outlives_the_window() -> None:
    t = [0.0]
    hub = _hub(t)
    hub.publish(_start())
    kvsig = {"type": "kvsig", "req_id": "g1", "token_id": "k", "parts": []}
    hub.publish(kvsig)
    # A long request streams now and then (its own key window stays active); each
    # delta ages out a window after it was published.
    for at in (1500.0, 3000.0, 4500.0):
        t[0] = at
        hub.publish(_delta(text=f"d{int(at)}"))

    t[0] = 5000.0
    restored = hub.key_restore("k", [])
    assert [e["type"] for e in restored] == ["request_start", "kvsig"]
    assert restored[0]["request_id"] == RID and restored[0]["restored"] is True
    assert [e["type"] for e in hub.restore([])] == ["request_start", "kvsig"]
    # Out of the event windows already: only the live set holds them.
    assert [e.get("text") for e in hub.key_events("k")] == ["d4500"]
    assert [e.get("text") for e in hub.events()] == ["d4500"]
    assert hub.key_start_of("k", RID) is not None

    hub.publish(_end())
    assert hub.restore([]) == [] and hub.key_restore("k", []) == []

    # From the end on, the start ages from the end's time.
    t[0] = 5900.0
    assert hub.key_start_of("k", RID) is not None
    t[0] = 5901.0
    assert hub.key_start_of("k", RID) is None
    assert hub.key_events("k") == [] and hub.events() == []
    assert hub.key_chars("k") == 0


def test_ring_chars_drop_with_eviction() -> None:
    t = [0.0]
    hub = _hub(t)
    _full_request(hub)
    assert hub.ring_span()["events"] == 3 and hub.ring_span()["chars"] > 0
    assert hub.key_chars("k") > 0

    t[0] = 901.0
    span = hub.ring_span()
    assert span["events"] == 0 and span["chars"] == 0 and span["oldest_ts"] is None
    assert hub.key_chars("k") == 0


def test_no_window_keeps_everything() -> None:
    t = [0.0]
    hub = _hub(t, max_age_s=None)
    assert hub.window_s is None
    _full_request(hub)
    t[0] = 10.0**9
    assert len(hub.events()) == 3
    assert len(hub.key_events("k")) == 3
    assert len(hub.subscribe_key("k")[1]) == 3
    assert hub.key_start_of("k", RID) is not None
    assert hub.ring_span()["events"] == 3


def test_media_expires() -> None:
    t = [0.0]
    store = PromptLensMediaStore(max_age_s=WINDOW, clock=lambda: t[0])
    assert store.window_s == WINDOW
    assert store.put("m", "image/png", "QUJD") is True
    t[0] = 899.0
    assert store.get("m") == ("image/png", "QUJD")
    t[0] = 901.0
    assert store.get("m") is None
    assert store.size_chars() == 0


def test_media_put_drops_expired_items_first() -> None:
    t = [0.0]
    store = PromptLensMediaStore(max_age_s=WINDOW, clock=lambda: t[0])
    store.put("old", "image/png", "AAAA")
    t[0] = 901.0
    store.put("new", "image/png", "BBBBBB")
    assert store.size_chars() == 6
    assert store.get("new") == ("image/png", "BBBBBB")


def test_media_without_a_window_keeps_everything() -> None:
    t = [0.0]
    store = PromptLensMediaStore(clock=lambda: t[0])
    assert store.window_s is None
    store.put("m", "image/png", "QUJD")
    t[0] = 10.0**9
    assert store.get("m") == ("image/png", "QUJD")


@asynccontextmanager
async def _app(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, template: Path, policy: str
) -> AsyncIterator[Any]:
    """The real app over ``data_dir``, its lifespan running, under ``policy`` (as in
    test_prompt_lens_memory_policy.py)."""
    from app.main import build_app

    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("VW_DATA_DIR", str(data_dir))
    monkeypatch.setenv(ENV, policy)
    shutil.copyfile(template, data_dir / "vllm-warden.db")
    app = build_app()
    async with app.router.lifespan_context(app):
        yield app


async def test_main_wires_the_window(
    monkeypatch: pytest.MonkeyPatch, tmp_data_dir: Path, migrated_db_template: Path
) -> None:
    before = asyncio.all_tasks()
    async with _app(monkeypatch, tmp_data_dir, migrated_db_template, "holder-memory:120") as app:
        assert app.state.prompt_lens_sections.ttl_s == 120.0
        assert app.state.prompt_lens_hub.window_s == 120.0
        assert app.state.prompt_lens_media.window_s == 120.0
        task = app.state.prompt_lens_sweep_task
        assert isinstance(task, asyncio.Task) and not task.done()
        assert task.get_name() == prompt_lens.SWEEP_TASK_NAME
    # Cancelled and awaited at shutdown: nothing of it is left running.
    assert task.cancelled()
    left = {t.get_name() for t in asyncio.all_tasks() - before if not t.done()}
    assert prompt_lens.SWEEP_TASK_NAME not in left


async def test_stored_keeps_todays_stores(
    monkeypatch: pytest.MonkeyPatch, tmp_data_dir: Path, migrated_db_template: Path
) -> None:
    async with _app(monkeypatch, tmp_data_dir, migrated_db_template, "stored") as app:
        settings = app.state.settings
        assert app.state.prompt_lens_sections.ttl_s == settings.prompt_lens_section_ttl_s
        assert app.state.prompt_lens_hub.window_s is None
        assert app.state.prompt_lens_media.window_s is None
        assert app.state.prompt_lens_sweep_task is None
        names = {t.get_name() for t in asyncio.all_tasks()}
        assert prompt_lens.SWEEP_TASK_NAME not in names


# -- the sweep: forgetting on an idle box (no publish, no read) --


def test_hub_sweep_forgets_without_a_publish_or_read() -> None:
    t = [0.0]
    hub = _hub(t)
    _full_request(hub)  # key k, ended at 0
    hub.publish(_start(req="g2", rid="r2"))  # key k, live from 0
    t[0] = 600.0
    hub.publish(_delta(req="g3", tid="other"))  # key "other", young
    t[0] = 901.0
    hub.sweep()
    # Read the internals: the public reads would expire on their own.
    assert [e["req_id"] for e, _c in hub._ring] == ["g3"]
    assert hub._ring_chars_total == sum(c for _e, c in hub._ring)
    w = hub._keys["k"]
    assert list(w.events) == [] and w.chars == 0
    # The ended request's start is gone; the live one's is held until its end.
    assert list(w.starts) == ["r2"] and w.orphan == w.starts["r2"][1]
    assert [e["req_id"] for e, _c in hub._keys["other"].events] == ["g3"]
    hub.publish(_end(req="g2"))
    t[0] = 1802.0
    hub.sweep()
    assert list(w.starts) == [] and w.orphan == 0
    assert list(hub._ring) == []


def test_hub_sweep_does_nothing_without_a_window() -> None:
    t = [0.0]
    hub = _hub(t, max_age_s=None)
    _full_request(hub)
    t[0] = 10.0**9
    hub.sweep()
    assert len(hub._ring) == 3 and len(hub._keys["k"].events) == 3


def test_media_sweep_forgets_without_a_get() -> None:
    t = [0.0]
    store = PromptLensMediaStore(max_age_s=WINDOW, clock=lambda: t[0])
    store.put("old", "image/png", "AAAA")
    t[0] = 500.0
    store.put("young", "image/png", "BB")
    t[0] = 901.0
    store.sweep()
    assert list(store._items) == ["young"] and store.size_chars() == 2


def _sections(t: list[float]) -> PromptLensSections:
    return PromptLensSections(ttl_s=WINDOW, clock=lambda: t[0])


def test_sections_sweep_forgets_an_ended_request_and_keeps_a_live_one() -> None:
    t = [0.0]
    sec = _sections(t)
    for i, ev in enumerate(
        [
            _start(req="done", rid="r1"),
            _delta(req="done"),
            _end(req="done"),
            _start(req="live", rid="r2"),
            _delta(req="live"),
        ],
        start=1,
    ):
        sec.feed({**ev, "seq": i})
    t[0] = 901.0
    sec.sweep()
    assert set(sec._reqs) == {"live"}
    sec.feed({**_end(req="live"), "seq": 9})
    t[0] = 1802.0
    sec.sweep()
    assert sec._reqs == {}


def test_subscriber_queue_forgets_expired_events() -> None:
    t = [0.0]
    hub = _hub(t)
    q, _snap = hub.subscribe_key("k")
    hub.publish(_start())
    t[0] = 500.0
    hub.publish(_delta(text="young"))
    t[0] = 901.0
    hub.sweep()
    # The stalled subscriber's old event is gone, marked as a gap; the young one stays.
    assert q.qsize() == 1 and q.get_nowait()["text"] == "young"
    assert PromptLensHub.take_lagged(q) is True


def test_subscriber_queue_keeps_the_stop_mark() -> None:
    t = [0.0]
    hub = _hub(t)
    q, _snap = hub.subscribe()
    hub.publish(_start())
    hub.drop_all()
    t[0] = 10.0**6
    hub.sweep()
    assert q.get_nowait() is prompt_lens.STOP


def test_subscriber_queue_untouched_without_a_window() -> None:
    t = [0.0]
    hub = _hub(t, max_age_s=None)
    q, _snap = hub.subscribe()
    hub.publish(_start())
    t[0] = 10.0**9
    hub.sweep()
    assert q.qsize() == 1


@pytest.mark.parametrize(
    ("window_s", "interval"), [(900.0, 60.0), (120.0, 12.0), (600.0, 60.0), (1.0, 0.1)]
)
def test_sweep_interval(window_s: float, interval: float) -> None:
    assert sweep_interval_s(window_s) == pytest.approx(interval)


class _Store:
    def __init__(self, fail: bool = False) -> None:
        self.calls = 0
        self.fail = fail

    def sweep(self) -> None:
        self.calls += 1
        if self.fail:
            raise RuntimeError("boom")


async def test_run_sweeper_survives_a_failing_sweep(caplog: pytest.LogCaptureFixture) -> None:
    waits: list[float] = []

    async def sleep(s: float) -> None:
        waits.append(s)
        if len(waits) > 3:
            raise asyncio.CancelledError

    bad, good = _Store(fail=True), _Store()
    with pytest.raises(asyncio.CancelledError):
        await run_sweeper([bad, good], 12.0, sleep=sleep)
    assert waits == [12.0] * 4
    assert bad.calls == good.calls == 3
    assert sum("sweep failed" in r.getMessage() for r in caplog.records) == 3


# -- branches of the key window's aging --


def test_another_keys_publish_sweeps_an_idle_keys_window() -> None:
    t = [0.0]
    hub = _hub(t)
    _full_request(hub)
    t[0] = 901.0
    hub.publish(_delta(req="gb", tid="b"))
    w = hub._keys["k"]
    assert list(w.events) == [] and list(w.starts) == [] and w.chars == 0


def test_a_start_ages_from_live_set_overflow() -> None:
    t = [0.0]
    hub = _hub(t)
    hub.publish(_start(req="g0", rid="r0"))
    t[0] = 100.0
    for i in range(1, prompt_lens.KEY_LIVE_MAX + 1):
        hub.publish(_start(req=f"g{i}", rid=f"r{i}"))
    # r0 left the live set at t=100: it ages from then, not from its publish.
    t[0] = 1000.0
    assert hub.key_start_of("k", "r0") is not None
    t[0] = 1001.0
    assert hub.key_start_of("k", "r0") is None
    assert hub.key_start_of("k", "r1") is not None  # still live


def test_a_republished_request_id_keeps_its_new_start() -> None:
    t = [0.0]
    hub = _hub(t)
    _full_request(hub)  # r1 ends at 0: an aging entry at 0
    t[0] = 500.0
    hub.publish(_start(req="g9", rid=RID))  # the same request id, live again
    t[0] = 901.0
    start = hub.key_start_of("k", RID)
    assert start is not None and start["req_id"] == "g9"


def test_aging_is_compacted() -> None:
    t = [0.0]
    hub = _hub(t)
    n = 3 * prompt_lens.KEY_STARTS_MAX
    for i in range(n):
        hub.publish(_start(req=f"g{i}", rid=f"r{i}"))
        hub.publish(_end(req=f"g{i}"))
    w = hub._keys["k"]
    hub.key_events("k")
    # Without compaction it would hold one entry per ended request (n).
    assert len(w.aging) <= 2 * prompt_lens.KEY_STARTS_MAX < n
    assert len(w.starts) == prompt_lens.KEY_STARTS_MAX
    # Every kept start still has its own current entry.
    assert {r for b, r in w.aging if w.aging_from.get(r) == b} == set(w.starts)
