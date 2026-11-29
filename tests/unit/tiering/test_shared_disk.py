"""One disk, one cap, one floor: session states under the KV disk folder (step 3)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from app.runtime.backends.llamacpp import slot_dir
from app.tiering import ledger as lg
from app.tiering.ledger import DiskLedger, SharedDisk
from app.tiering.manager import CacheManager, block_bytes_on_disk


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    slot_dir.set_disk_root(None)
    slot_dir._loaded.clear()
    monkeypatch.setattr(lg, "disk_usage", lambda p: (10**13, 10**13))
    yield
    slot_dir.set_disk_root(None)
    slot_dir._loaded.clear()


def _model(**kw):
    d = dict(id="m", backend="llamacpp", cache_tier="auto", extra_args=[])
    d.update(kw)
    return SimpleNamespace(**d)


def test_states_go_under_the_kv_disk_folder_when_one_is_set(tmp_path):
    slot_dir.set_disk_root(tmp_path, 250 * 10**9)
    assert slot_dir.default_slot_dir("my model") == tmp_path / "slot-states" / "my_model"
    assert slot_dir.slot_state_dir(_model(id="my model")) == tmp_path / "slot-states" / "my_model"


def test_without_a_disk_folder_the_hf_cache_is_the_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("VW_HF_CACHE_DIR", str(tmp_path))
    assert slot_dir.default_slot_dir("m") == tmp_path / "lmw-slot-states" / "m"


def test_usable_root_needs_the_folder_and_the_marker_when_required(tmp_path):
    assert slot_dir.usable_disk_root("", False) is None
    assert slot_dir.usable_disk_root(str(tmp_path / "nope"), False) is None
    assert slot_dir.usable_disk_root(str(tmp_path), False) == tmp_path
    assert slot_dir.usable_disk_root(str(tmp_path), True) is None
    (tmp_path / ".lmw-kv-disk").write_text("")
    assert slot_dir.usable_disk_root(str(tmp_path), True) == tmp_path


def test_the_folder_the_engine_started_with_is_the_truth_for_the_proxy(tmp_path):
    slot_dir.set_disk_root(tmp_path, 10**12)
    started = tmp_path / "slot-states" / "m"
    started.mkdir(parents=True)
    slot_dir.note_loaded("m", started)
    slot_dir.set_disk_root(None)  # the setting changed after the load
    assert slot_dir.slot_state_dir(_model(), must_exist=True) == started


def test_an_engine_started_without_the_flag_is_never_pinned(tmp_path, monkeypatch):
    monkeypatch.setenv("VW_HF_CACHE_DIR", str(tmp_path))
    default = slot_dir.default_slot_dir("m")
    default.mkdir(parents=True)  # a folder from an earlier load exists
    slot_dir.note_loaded("m", None)
    assert slot_dir.slot_state_dir(_model(), must_exist=True) is None


def test_the_one_cap_is_what_is_left_after_the_blocks():
    shared = SharedDisk(cap_bytes=250, other_bytes=lambda: 233)
    led = DiskLedger(directory=None, max_bytes=60, shared=shared)
    assert led.limit() == 17
    shared2 = SharedDisk(cap_bytes=250, other_bytes=lambda: 400)
    assert DiskLedger(directory=None, max_bytes=60, shared=shared2).limit() == 0
    assert DiskLedger(directory=None, max_bytes=60).limit() == 60  # not shared: its own cap


def test_the_floor_on_a_shared_disk_keeps_the_daemons_margin():
    led = DiskLedger(directory=None, shared=SharedDisk(1, lambda: 0))
    assert led.floor(10**12) == int(10**12 * 0.15)
    assert DiskLedger(directory=None).floor(10**12) == int(10**12 * 0.10)


def test_states_evict_to_fit_the_shared_cap(tmp_path):
    other = {"n": 0}
    led = DiskLedger(
        directory=tmp_path,
        max_bytes=10**12,
        shared=SharedDisk(cap_bytes=1000, other_bytes=lambda: other["n"]),
    )
    for i, name in enumerate("abc"):
        led.record(name, f"{name}.bin", 10, 300, float(i))
    other["n"] = 400  # the blocks grew: 3 x 300 + 400 > 1000
    led.evict_to_fit(keep="c")
    assert set(led.sessions) == {"b", "c"} and led.total_bytes() == 600


def test_block_bytes_are_read_from_the_disk(tmp_path):
    ns = tmp_path / ("ab" * 32)
    ns.mkdir()
    (ns / "000001.seg").write_bytes(b"x" * 100)
    (ns / "000002.seg").write_bytes(b"x" * 50)
    (tmp_path / "slot-states").mkdir()
    (tmp_path / "slot-states" / "x.bin").write_bytes(b"x" * 999)  # states are not blocks
    assert block_bytes_on_disk(tmp_path) == 150
    assert block_bytes_on_disk(tmp_path / "missing") == 0


def test_argv_points_the_engine_at_the_kv_disk_and_records_it(tmp_path):
    from app.runtime.backends.llamacpp.args import build_llamacpp_args
    from app.runtime.backends.paths import ResolvedModelPaths
    from tests.unit.runtime.backends.test_llamacpp_plan import StubModel

    slot_dir.set_disk_root(tmp_path, 250 * 10**9)
    m = StubModel(id="qwen")
    m.backend = "llamacpp"  # type: ignore[attr-defined]
    m.cache_tier = "auto"  # type: ignore[attr-defined]
    argv = build_llamacpp_args(
        m,
        port=1,
        bind_host="127.0.0.1",
        resolved=ResolvedModelPaths(model_path="/c/m.gguf", snapshot_dir="/c"),
    )
    want = tmp_path / "slot-states" / "qwen"
    assert argv[argv.index("--slot-save-path") + 1] == str(want)
    assert not want.exists()  # building argv (also the preview) never touches the disk
    slot_dir.prepare_launch(m, argv)
    assert argv[argv.index("--slot-save-path") + 1] == str(want)
    assert want.is_dir()
    assert slot_dir.slot_state_dir(m, must_exist=True) == want


async def test_manager_shares_only_for_a_folder_on_the_kv_disk(tmp_path):
    seen: list[Path] = []

    def usage(root: Path) -> int:
        seen.append(root)
        return 233

    mgr = CacheManager(block_usage=usage)
    slot_dir.set_disk_root(tmp_path, 250)
    inside = tmp_path / "slot-states" / "m"
    s = await mgr._shared_disk(inside)
    assert s is not None and s.cap_bytes == 250 and s.other_bytes() == 233
    assert seen == [tmp_path]
    await mgr._shared_disk(inside)
    assert len(seen) == 1  # the figure is reused inside its TTL
    assert await mgr._shared_disk(Path("/elsewhere/hf/lmw-slot-states/m")) is None
    slot_dir.set_disk_root(None)
    assert await mgr._shared_disk(inside) is None
