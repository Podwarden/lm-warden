"""Unified-memory admission sizes (Metal design s10).

Every Mac model row carries ``gpu_indices == [0]``; on unified memory there is
nothing to own, the question is bytes. ``lmw`` admits the loads against the
budget (lmw/tests/supervisor_admission.rs); Python measures what it is told:
the budget (``unified_budget``, sent once by ``configure_admission``) and each
load's weights (``_loaded_files_estimate``, sent in the load's claim; the KV half
is tests/unit/runtime/test_unified_admission_kv.py).
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from app.models.capacity import unified_weights_budget
from app.runtime.unified_admission import _loaded_files_estimate, unified_budget

GIB = 1024**3


def _memsize_only(mib: int):
    """A capacity reading with only hw.memsize (no ceiling, no sysctls): the
    pre-P6 stand-in, so the budgets below are unchanged by the real probe."""
    from app.models.capacity import UnifiedCapacity

    return UnifiedCapacity(memsize=mib * 2**20)


# --- the budget ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_apple_profile_budget_is_unified_weights_budget_of_memsize():
    with patch(
        "app.system.gpu._apple_capacity", new=AsyncMock(return_value=_memsize_only(16 * 1024))
    ):
        budget = await unified_budget()
    assert budget == unified_weights_budget(16 * GIB, 0, 16 * GIB, 0, 0)


@pytest.mark.asyncio
async def test_apple_profile_budget_uses_device_ceiling_and_usable():
    """P6: the real ceiling (recommendedMaxWorkingSetSize) and
    hw.memsize_usable replace the hw.memsize stand-in in the admission budget."""
    from app.models.capacity import UnifiedCapacity

    cap = UnifiedCapacity(
        memsize=16 * GIB,
        memsize_usable=16554000384,
        wired_limit_mb=0,
        device_ceiling=12713115648,
    )
    with patch("app.system.gpu._apple_capacity", new=AsyncMock(return_value=cap)):
        budget = await unified_budget()
    # The Metal ceiling already leaves the OS its share: no OS reserve on top.
    assert budget == 12713115648
    assert budget < unified_weights_budget(16 * GIB, 0, 16 * GIB, 0, 0)


@pytest.mark.asyncio
async def test_apple_profile_unreadable_memsize_fails_closed():
    """No hw.memsize: budget 0, which lmw refuses every load against
    (``unreadable_or_negative_budget_fails_closed``)."""
    with patch("app.system.gpu._apple_capacity", new=AsyncMock(return_value=_memsize_only(0))):
        budget = await unified_budget()
    assert budget == 0


# --- the weights estimate --------------------------------------------------------


def _tree(tmp_path, files, snapshot="s1", slug="models--org--tiny"):
    """Blobs + a single snapshot of symlinks over them.

    ``files`` maps a snapshot filename to a blob size in bytes; each name
    gets its own blob and the snapshot links every one in. Returns (blobs,
    snapshot) so tests can add their own links.
    """
    blobs = tmp_path / slug / "blobs"
    snap = tmp_path / slug / "snapshots" / snapshot
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)
    for name, size in files.items():
        b = blobs / name
        b.write_bytes(b"\0" * size)
        (snap / name).symlink_to(b)
    return blobs, snap


def test_apple_profile_estimate_sizes_only_the_pinned_quant(tmp_path):
    """The estimate sizes the files the row actually loads, not every blob."""
    _tree(
        tmp_path,
        {"Q4.gguf": 1000, "Q8.gguf": 5000, "config.json": 24},
    )
    estimate = _loaded_files_estimate(tmp_path)
    model = SimpleNamespace(
        id="t", served_model_name="tiny", hf_repo="org/tiny", filename="Q4.gguf"
    )
    assert estimate(model) == 1024


def test_estimate_whole_snapshot_when_no_filename(tmp_path):
    """A row with no pinned filename loads the whole repo: every file counts."""
    _tree(tmp_path, {"Q4.gguf": 1000, "Q8.gguf": 5000, "config.json": 24})
    estimate = _loaded_files_estimate(tmp_path)
    model = SimpleNamespace(id="t", served_model_name="tiny", hf_repo="org/tiny", filename=None)
    assert estimate(model) == 6024


def test_estimate_counts_gguf_shard_siblings(tmp_path):
    """A sharded GGUF pull counts the shard glob's siblings, not other quants."""
    _tree(
        tmp_path,
        {
            "m-00001-of-00002.gguf": 100,
            "m-00002-of-00002.gguf": 200,
            "other.gguf": 999,
        },
    )
    estimate = _loaded_files_estimate(tmp_path)
    model = SimpleNamespace(
        id="t",
        served_model_name="tiny",
        hf_repo="org/tiny",
        filename="m-00001-of-00002.gguf",
    )
    assert estimate(model) == 300


def test_estimate_counts_gguf_shards_in_a_subdirectory(tmp_path):
    """Many GGUF repos keep each quant's shard set in its own folder
    (``Q4_K_M/m-00001-of-00002.gguf``): the walk must descend into it, or the
    estimate is the config alone -- an UNDER-estimate that admits the load."""
    blobs, snap = _tree(tmp_path, {"config.json": 24})
    for rel, size in (
        ("Q4_K_M/m-00001-of-00002.gguf", 100),
        ("Q4_K_M/m-00002-of-00002.gguf", 200),
        ("Q8_0/m-00001-of-00002.gguf", 999),
    ):
        blob = blobs / rel.replace("/", "__")
        blob.write_bytes(b"\0" * size)
        (snap / rel).parent.mkdir(parents=True, exist_ok=True)
        (snap / rel).symlink_to(blob)
    estimate = _loaded_files_estimate(tmp_path)
    model = SimpleNamespace(
        id="t",
        served_model_name="tiny",
        hf_repo="org/tiny",
        filename="Q4_K_M/m-00001-of-00002.gguf",
    )
    assert estimate(model) == 324


def test_estimate_counts_mmproj(tmp_path):
    """The multimodal projector counts too; the non-selected quant does not."""
    _tree(tmp_path, {"Q4.gguf": 1000, "mmproj.gguf": 50, "Q8.gguf": 5000})
    estimate = _loaded_files_estimate(tmp_path)
    model = SimpleNamespace(
        id="t",
        served_model_name="tiny",
        hf_repo="org/tiny",
        filename="Q4.gguf",
        mmproj_filename="mmproj.gguf",
    )
    assert estimate(model) == 1050


def test_estimate_uses_newest_snapshot(tmp_path):
    """Two snapshots exist: the newest one (sorted reverse) is sized."""
    blobs, snap_a = _tree(tmp_path, {"a.gguf": 10}, snapshot="aaa")
    snap_b = tmp_path / "models--org--tiny" / "snapshots" / "bbb"
    snap_b.mkdir(parents=True)
    b = blobs / "b.gguf"
    b.write_bytes(b"\0" * 20)
    (snap_b / "b.gguf").symlink_to(b)
    estimate = _loaded_files_estimate(tmp_path)
    model = SimpleNamespace(id="t", served_model_name="tiny", hf_repo="org/tiny", filename=None)
    assert estimate(model) == 20


def test_estimate_root_beats_hub(tmp_path):
    """A repo present under both <root> and <root>/hub: the root wins."""
    _tree(tmp_path, {"x.gguf": 100}, slug="models--org--tiny")
    hub = tmp_path / "hub" / "models--org--tiny"
    hub_blob = hub / "blobs" / "x.gguf"
    hub_snap = hub / "snapshots" / "s1"
    hub_blob.parent.mkdir(parents=True)
    hub_snap.mkdir(parents=True)
    hub_blob.write_bytes(b"\0" * 4096)
    (hub_snap / "x.gguf").symlink_to(hub_blob)
    estimate = _loaded_files_estimate(tmp_path)
    model = SimpleNamespace(id="t", served_model_name="tiny", hf_repo="org/tiny", filename=None)
    assert estimate(model) == 100


def test_estimate_missing_pinned_file_is_zero(tmp_path):
    """Fail closed: a pinned weights file that is absent is refused, not
    admitted at the size of its tokenizer."""
    _tree(tmp_path, {"config.json": 24})  # Q4.gguf is NOT in the snapshot
    estimate = _loaded_files_estimate(tmp_path)
    model = SimpleNamespace(
        id="t", served_model_name="tiny", hf_repo="org/tiny", filename="Q4.gguf"
    )
    assert estimate(model) == 0


def test_estimate_no_snapshot_is_zero(tmp_path):
    """Blobs on disk but no snapshot directory: nothing to size, refuse."""
    blobs = tmp_path / "models--org--tiny" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "x").write_bytes(b"\0" * 1000)
    estimate = _loaded_files_estimate(tmp_path)
    model = SimpleNamespace(
        id="t", served_model_name="tiny", hf_repo="org/tiny", filename="Q4.gguf"
    )
    assert estimate(model) == 0


# --- the lifespan tells lmw the profile's admission ---------------------------


@pytest.mark.parametrize(("profile", "expected"), [("linux", "gpus"), ("apple", "unified")])
def test_lifespan_injects_the_profiles_admission(
    profile, expected, tmp_data_dir, migrated_db_template, monkeypatch
):
    import shutil

    from fastapi.testclient import TestClient

    from app import platform_profile
    from app.main import build_app

    monkeypatch.setattr(platform_profile, "PROFILE", profile)
    shutil.copyfile(migrated_db_template, tmp_data_dir / "vllm-warden.db")
    app = build_app()
    with (
        patch(
            "app.system.gpu._apple_capacity", new=AsyncMock(return_value=_memsize_only(16 * 1024))
        ),
        # The lifespan's stats sampler would spawn real nvidia-smi / ioreg
        # probes; cancelled mid-spawn at shutdown, their subprocess transports
        # outlive the TestClient loop and print "Event loop is closed" at GC.
        patch("app.runtime.stats_sampler.query_gpus", new=AsyncMock(return_value=[])),
        TestClient(app),
    ):
        assert app.state.supervisor._admission_kind == expected
