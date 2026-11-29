"""llama.cpp argv for the experimental slot disk tier."""

from __future__ import annotations

import pytest

from app.models.schemas import ModelCreate
from app.runtime.backends.llamacpp.args import build_llamacpp_args
from app.runtime.backends.llamacpp.slot_dir import slot_state_dir
from app.runtime.backends.paths import ResolvedModelPaths
from tests.unit.runtime.backends.test_llamacpp_plan import StubModel


@pytest.fixture(autouse=True)
def _fresh_slot_dir_state():
    from app.runtime.backends.llamacpp import slot_dir

    slot_dir.set_disk_root(None)
    slot_dir._loaded.clear()
    yield
    slot_dir.set_disk_root(None)
    slot_dir._loaded.clear()


def _model(tmp_path, *, cache_tier="on", **kw):
    m = StubModel(id="my model/1", **kw)
    m.backend = "llamacpp"  # type: ignore[attr-defined]
    m.cache_tier = cache_tier  # type: ignore[attr-defined]
    return m


def _argv(m):
    return build_llamacpp_args(
        m,
        port=10001,
        bind_host="127.0.0.1",
        resolved=ResolvedModelPaths(model_path="/cache/m.gguf", snapshot_dir="/cache"),
    )


def _launch(m):
    """The real start path: build the plan, then the backend's launch hook (what the supervisor
    runs just before it spawns the engine). Returns the argv the engine would get."""
    from app.runtime.backends import LaunchPlan
    from app.runtime.backends.llamacpp import LlamaCppBackend

    plan = LaunchPlan(argv=["llama-server", *_argv(m)], env={}, image=None, port=10001)
    LlamaCppBackend().prepare_launch(m, plan)
    return plan.argv


def test_tier_adds_slot_save_path_under_the_cache_and_creates_it_at_launch(tmp_path, monkeypatch):
    monkeypatch.setenv("VW_HF_CACHE_DIR", str(tmp_path))
    d = tmp_path / "lmw-slot-states" / "my_model_1"
    argv = _argv(_model(tmp_path))
    assert argv[argv.index("--slot-save-path") + 1] == str(d)
    assert not d.exists()  # building argv (a preview) touches nothing
    argv = _launch(_model(tmp_path))
    assert argv[argv.index("--slot-save-path") + 1] == str(d)
    assert d.is_dir()


def test_building_argv_deletes_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("VW_HF_CACHE_DIR", str(tmp_path))
    d = tmp_path / "lmw-slot-states" / "my_model_1"
    d.mkdir(parents=True)
    (d / "old.bin").write_bytes(b"x")
    _argv(_model(tmp_path))
    assert (d / "old.bin").exists()


def test_load_empties_the_default_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("VW_HF_CACHE_DIR", str(tmp_path))
    d = tmp_path / "lmw-slot-states" / "my_model_1"
    d.mkdir(parents=True)
    (d / "old.bin").write_bytes(b"x")
    _launch(_model(tmp_path))
    assert list(d.iterdir()) == []


def test_off_adds_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("VW_HF_CACHE_DIR", str(tmp_path))
    argv = _argv(_model(tmp_path, cache_tier="off"))
    assert "--slot-save-path" not in argv
    assert not (tmp_path / "lmw-slot-states").exists()


def test_operators_own_flag_is_not_doubled_and_is_the_directory_used(tmp_path):
    d = tmp_path / "mine"
    argv = _launch(_model(tmp_path, extra_args=["--slot-save-path", str(d)]))
    assert argv.count("--slot-save-path") == 1
    assert slot_state_dir(_model(tmp_path, extra_args=[f"--slot-save-path={d}"])) == d


def test_the_flag_exists_in_the_pinned_help():
    from pathlib import Path

    help_txt = (
        Path(__file__).resolve().parents[4] / "tests/fixtures/llamacpp/help.txt"
    ).read_text()
    assert "--slot-save-path" in help_txt


def test_default_row_is_on_for_llamacpp(tmp_path, monkeypatch):
    """A row that never mentioned the setting (the column default is 'on') gets the flag."""
    monkeypatch.setenv("VW_HF_CACHE_DIR", str(tmp_path))
    argv = _argv(_model(tmp_path))
    assert "--slot-save-path" in argv


def test_unwritable_directory_starts_the_engine_without_the_flag(tmp_path, monkeypatch, caplog):
    blocker = tmp_path / "blocker"
    blocker.write_text("a file, so nothing can be created below it")
    monkeypatch.setenv("VW_HF_CACHE_DIR", str(blocker / "hf"))
    with caplog.at_level("WARNING"):
        argv = _launch(_model(tmp_path))  # must not raise
    assert "--slot-save-path" not in argv
    assert "without --slot-save-path" in caplog.text
    # and the proxy leaves the model alone: no directory, no tier
    assert slot_state_dir(_model(tmp_path), must_exist=True) is None


def test_read_only_directory_is_a_fallback_too(tmp_path, monkeypatch):
    import os

    root = tmp_path / "ro"
    d = root / "lmw-slot-states" / "my_model_1"
    d.mkdir(parents=True)
    d.chmod(0o500)
    monkeypatch.setenv("VW_HF_CACHE_DIR", str(root))
    try:
        if os.access(d, os.W_OK):
            pytest.skip("running as a user that ignores directory modes")
        assert "--slot-save-path" not in _launch(_model(tmp_path))
    finally:
        d.chmod(0o700)


def test_only_the_wardens_own_files_are_deleted_from_an_operators_folder(tmp_path):
    d = tmp_path / "mine"
    d.mkdir()
    ours = d / f"lmw-{'a' * 32}-3.bin"
    older = d / f"{'b' * 32}-7.bin"  # an earlier build of the ledger named files this way
    ours.write_bytes(b"x")
    older.write_bytes(b"x")
    (d / "operator-model.bin").write_bytes(b"keep")
    (d / "x.bin").write_bytes(b"keep")
    (d / "notes.txt").write_text("keep")
    _launch(_model(tmp_path, extra_args=["--slot-save-path", str(d)]))
    assert not ours.exists() and not older.exists()
    assert sorted(p.name for p in d.iterdir()) == ["notes.txt", "operator-model.bin", "x.bin"]


def test_relative_operator_path_is_not_managed(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "rel").mkdir()
    (tmp_path / "rel" / f"lmw-{'a' * 32}-1.bin").write_bytes(b"x")
    m = _model(tmp_path, extra_args=["--slot-save-path", "rel"])
    assert slot_state_dir(m) is None  # no tier for it
    with caplog.at_level("WARNING"):
        argv = _launch(m)
    assert argv.count("--slot-save-path") == 1  # the operator's flag is passed through
    assert "relative" in caplog.text
    assert (tmp_path / "rel" / f"lmw-{'a' * 32}-1.bin").exists()  # nothing deleted


def test_failed_probe_keeps_the_operators_own_flag(tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("a file")
    d = blocker / "mine"
    argv = _launch(_model(tmp_path, extra_args=["--slot-save-path", str(d)]))
    assert argv.count("--slot-save-path") == 1


def test_unload_clears_the_default_directory(tmp_path, monkeypatch):
    from app.runtime.backends.llamacpp.slot_dir import clear_default_slot_dir

    monkeypatch.setenv("VW_HF_CACHE_DIR", str(tmp_path))
    d = tmp_path / "lmw-slot-states" / "my_model_1"
    d.mkdir(parents=True)
    (d / "a.bin").write_bytes(b"x")
    clear_default_slot_dir("my model/1")
    assert list(d.iterdir()) == []
    clear_default_slot_dir("never-loaded")  # no directory: no error


def test_other_backends_are_unaffected_and_accept_the_setting(tmp_path, monkeypatch):
    monkeypatch.setenv("VW_HF_CACHE_DIR", str(tmp_path))
    m = _model(tmp_path)
    m.backend = "vllm"  # type: ignore[attr-defined]
    assert slot_state_dir(m) is None
    base = {"id": "m", "served_model_name": "m", "hf_repo": "org/repo", "gpu_indices": [0]}
    ok = ModelCreate(**base, backend="vllm", cache_tier="on")  # not rejected
    assert (ok.cache_tier, ok.cache_min_tokens, ok.cache_max_gb) == ("on", 32768, 60)
    assert ModelCreate(**base).cache_tier == "auto"  # the default
    assert ModelCreate(**base, cache_tier="off").cache_tier == "off"
