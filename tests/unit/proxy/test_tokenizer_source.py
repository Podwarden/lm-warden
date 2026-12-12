from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.proxy.tokenizer_source import (
    TokenizerNotLocal,
    TokenizerSource,
    load_local,
    resolve_source,
)
from tests.fakes.tiny_tokenizer import write_tiny_tokenizer

SHA = "a" * 40
SHA2 = "b" * 40


def row(**kw: Any) -> SimpleNamespace:
    base: dict[str, Any] = {
        "hf_repo": "org/m",
        "tokenizer_repo": None,
        "extra_args": [],
        "hf_revision": None,
        "backend": "vllm",
    }
    base.update(kw)
    return SimpleNamespace(**base)


def test_tokenizer_repo_is_the_source() -> None:
    src = resolve_source(row(tokenizer_repo="org/tok"), None)
    assert src == TokenizerSource("repo", "org/tok", "main", "tokenizer_repo")
    assert src.key == "repo:org/tok@main"


def test_extra_args_tokenizer_path_with_revision() -> None:
    p = "/c/models--o--m/snapshots/abc/tokenizer-compat"
    extra = ["--tokenizer", p, "--tokenizer-revision", "abc", "--tokenizer-mode", "hf"]
    assert resolve_source(row(extra_args=extra), None) == TokenizerSource(
        "path", p, "abc", "extra_args"
    )


def test_extra_args_wins_over_tokenizer_repo() -> None:
    src = resolve_source(row(tokenizer_repo="org/tok", extra_args=["--tokenizer", "/x/tok"]), None)
    assert (src.kind, src.ref, src.origin) == ("path", "/x/tok", "extra_args")


def test_last_tokenizer_flag_wins_and_equals_form() -> None:
    extra = [
        "--tokenizer",
        "/a",
        "--tokenizer=/b",
        "--tokenizer_revision=r1",
        "--tokenizer-r",
        "r2",
    ]
    src = resolve_source(row(extra_args=extra), None)
    assert (src.ref, src.revision) == ("/b", "r2")
    src = resolve_source(row(extra_args=["--tokenizer=/a", "--tokenizer", "/c"]), None)
    assert src.ref == "/c"


def test_tokenizer_mode_is_not_the_tokenizer() -> None:
    src = resolve_source(row(extra_args=["--tokenizer-mode", "hf"]), None)
    assert (src.ref, src.origin) == ("org/m", "hf_repo")


def test_llamacpp_ignores_extra_args_tokenizer() -> None:
    src = resolve_source(row(backend="llamacpp", extra_args=["--tokenizer", "/x"]), None)
    assert (src.ref, src.origin) == ("org/m", "hf_repo")


def test_backend_defaults_to_vllm() -> None:
    src = resolve_source(row(backend=None, extra_args=["--tokenizer", "/x"]), None)
    assert src.ref == "/x"


def test_hf_repo_at_pinned_commit() -> None:
    desc = {"hf_commit": SHA, "hf_revision": "dev", "extra_args": [], "backend": "vllm"}
    assert resolve_source(row(), desc) == TokenizerSource("repo", "org/m", SHA, "hf_repo")
    assert resolve_source(row(hf_revision="dev"), None).revision == "dev"


def test_other_repo_takes_branch_not_model_commit() -> None:
    desc = {"tokenizer_repo": "org/tok", "hf_revision": "dev", "hf_commit": SHA}
    assert resolve_source(row(), desc).revision == "dev"
    desc = {"tokenizer_repo": "org/tok", "hf_revision": SHA2, "hf_commit": SHA}
    assert resolve_source(row(), desc).revision == "main"


def _snapshot(base: Path, repo_slug: str, sha: str, words: list[str]) -> Path:
    root = base / f"models--{repo_slug}"
    snap = root / "snapshots" / sha
    write_tiny_tokenizer(snap, words)
    (snap / "config.json").write_text("{}")  # transformers loads the config first
    (root / "refs").mkdir(parents=True, exist_ok=True)
    (root / "refs" / "main").write_text(sha)
    return snap


@pytest.fixture(autouse=True)
def _elsewhere(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path / "elsewhere"))


def test_loads_from_vw_cache_root_when_hf_home_differs(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    _snapshot(cache, "org--m", SHA, ["a", "b", "c"])
    tok = load_local(TokenizerSource("repo", "org/m", "main", "hf_repo"), cache)
    assert len(tok.encode("a b c")) == 3


def test_loads_from_legacy_hub_layout(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    _snapshot(cache / "hub", "org--m", SHA, ["a", "b", "c"])
    tok = load_local(TokenizerSource("repo", "org/m", "main", "hf_repo"), cache)
    assert len(tok.encode("a b c")) == 3


def test_loads_tokenizer_compat_dir_by_path(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    snap = _snapshot(cache, "Qwen--Qwen4", SHA, [])
    (snap / "tokenizer.json").unlink()
    (snap / "tokenizer_config.json").unlink()
    (snap / "config.json").write_text("{}")
    write_tiny_tokenizer(snap / "tokenizer-compat", ["a", "b", "c"])
    src = TokenizerSource("path", str(snap / "tokenizer-compat"), SHA, "extra_args")
    assert len(load_local(src, cache).encode("a b c")) == 3


def test_missing_is_TokenizerNotLocal_and_never_networks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def boom(*a: Any, **k: Any) -> Any:
        calls.append("get_session")
        raise AssertionError("network used")

    monkeypatch.setattr("huggingface_hub.utils._http.get_session", boom)
    with pytest.raises(TokenizerNotLocal):
        load_local(TokenizerSource("repo", "org/absent", "main", "hf_repo"), tmp_path / "c")
    with pytest.raises(TokenizerNotLocal):
        load_local(TokenizerSource("path", str(tmp_path / "nope"), None, "extra_args"), tmp_path)
    assert calls == []


# ---- confinement to VW_HF_CACHE_DIR (final review I1) -------------------------------


def _refused(src: TokenizerSource, cache: Path, why: str) -> None:
    with pytest.raises(TokenizerNotLocal) as exc:
        load_local(src, cache)
    assert why in str(exc.value)


def test_absolute_path_outside_the_cache_is_refused(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    write_tiny_tokenizer(tmp_path / "outside", ["a", "b"])
    src = TokenizerSource("path", str(tmp_path / "outside"), None, "extra_args")
    _refused(src, cache, "is outside the model cache")


def test_dotdot_path_out_of_the_cache_is_refused(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    write_tiny_tokenizer(tmp_path / "outside", ["a", "b"])
    src = TokenizerSource("path", str(cache / ".." / "outside"), None, "extra_args")
    _refused(src, cache, "is outside the model cache")


def test_symlink_out_of_the_cache_is_refused(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    write_tiny_tokenizer(tmp_path / "outside", ["a", "b"])
    (cache / "link").symlink_to(tmp_path / "outside", target_is_directory=True)
    src = TokenizerSource("path", str(cache / "link"), None, "extra_args")
    _refused(src, cache, "is outside the model cache")


@pytest.mark.parametrize("ref", ["outside", "./outside", "../outside", "./x/../outside", "~/x"])
def test_relative_tokenizer_is_never_loaded_from_the_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ref: str
) -> None:
    work = tmp_path / "work"
    write_tiny_tokenizer(work / "outside", ["a", "b"])
    write_tiny_tokenizer(tmp_path / "outside", ["a", "b"])
    monkeypatch.chdir(work)
    src = resolve_source(row(extra_args=["--tokenizer", ref]), None)
    _refused(src, tmp_path / "cache", "nor an owner/name repo id")


def test_repo_id_naming_a_cwd_directory_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    write_tiny_tokenizer(work / "org" / "m", ["a", "b"])
    monkeypatch.chdir(work)
    src = resolve_source(row(extra_args=["--tokenizer", "org/m"]), None)
    _refused(src, tmp_path / "cache", "relative to the working directory")


@pytest.mark.parametrize("rev", ["../../../secret.txt", "/etc/passwd", "main/../../x"])
def test_path_like_revision_is_refused(tmp_path: Path, rev: str) -> None:
    cache = tmp_path / "cache"
    _snapshot(cache, "org--m", SHA, ["a", "b", "c"])
    (tmp_path / "secret.txt").write_text(SHA)
    extra = ["--tokenizer", "org/m", "--tokenizer-revision", rev]
    src = resolve_source(row(extra_args=extra), None)
    assert src.revision == rev
    _refused(src, cache, "revision is not a branch, tag or commit")
    # A path source's revision follows the same rule.
    snap = cache / "models--org--m" / "snapshots" / SHA
    _refused(TokenizerSource("path", str(snap), rev, "extra_args"), cache, "revision")


def test_vm109_tokenizer_compat_inside_the_cache_still_loads(tmp_path: Path) -> None:
    """VM 109's shape: ``--tokenizer <cache>/models--…/snapshots/<sha>/tokenizer-compat``,
    with the cache reached through a symlink (both sides are compared as real paths)."""
    real = tmp_path / "real-cache"
    snap = _snapshot(real, "Qwen--Qwen4-35B-A3B-FP8", SHA, [])
    write_tiny_tokenizer(snap / "tokenizer-compat", ["a", "b", "c"])
    cache = tmp_path / "cache"
    cache.symlink_to(real, target_is_directory=True)
    compat = cache / "models--Qwen--Qwen4-35B-A3B-FP8" / "snapshots" / SHA / "tokenizer-compat"
    src = resolve_source(row(extra_args=["--tokenizer", str(compat)]), None)
    assert src.kind == "path"
    assert len(load_local(src, cache).encode("a b c")) == 3
