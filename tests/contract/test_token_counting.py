"""Token counting through the real front door (LMW_CONTRACT_TARGET=lmw; skips on python).

``POST /v1/messages/count_tokens`` goes through ``lmw`` and its Python child to a fake
engine (tests/contract/fake_engine_shim.py). What is pinned (#369): the counting
tokenizer is the one the engine itself is launched with (``--tokenizer`` in the row's
``extra_args``, found in the server's ``VW_HF_CACHE_DIR`` snapshot); with no tokenizer
that loads, the engine's own ``/tokenize`` counts; when the engine cannot, the char
estimate does. The reported ``token_counting`` mode follows. The last test measures
(and asserts nothing about) what the engine count costs before the first byte.
"""

from __future__ import annotations

import json
import statistics
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.contract.conftest import EngineServer, needs_lmw
from tests.contract.test_engine_spawn import TIMEOUT_S, Engines, FakeModel, _fake_snapshot
from tests.fakes.tiny_tokenizer import write_tiny_tokenizer

pytestmark = needs_lmw

WORDS = ["alpha", "beta", "gamma", "delta", "epsilon"]
TEXT = "alpha beta gamma delta epsilon"
#: The tokenizer is reachable only as the engine's ``--tokenizer`` directory; a
#: ``--tokenizer-revision`` is carried along as vLLM launches get it (a path ignores it).
TOKENIZER_REV = "0123456789abcdef0123456789abcdef01234567"


def _tokenizer_files(tmp_path: Path) -> dict[str, bytes]:
    """The engine's ``--tokenizer`` directory as VM 109 has it: tokenizer.json,
    tokenizer_config.json, vocab.json and merges.txt, and no config.json inside.

    The tokenizer is a WordLevel one (one token per word); vocab.json and merges.txt
    are stubs, which the loader ignores because tokenizer.json (a fast tokenizer) wins.
    """
    src = tmp_path / "tok-src"
    write_tiny_tokenizer(src, WORDS)
    (src / "vocab.json").write_text("{}")
    (src / "merges.txt").write_text("#version: 0.2\n")
    assert not (src / "config.json").exists()
    return {f"tokenizer-compat/{p.name}": p.read_bytes() for p in src.iterdir()}


def _char_tokenizer_files(tmp_path: Path) -> dict[str, bytes]:
    """A different tokenizer for ``tokenizer_repo``: one token per character."""
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers

    src = tmp_path / "tok-repo"
    src.mkdir()
    vocab = {c: i for i, c in enumerate(["[UNK]", *sorted(set(TEXT))])}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Split(Regex("."), "isolated")
    tk.save(str(src / "tokenizer.json"))
    (src / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "[UNK]"})
    )
    return {p.name: p.read_bytes() for p in src.iterdir()}


def _key(engines: Engines) -> dict[str, str]:
    r = engines._req("POST", "/api/tokens", json={"name": f"tok-{uuid.uuid4().hex[:8]}"})
    assert r.status_code == 201, (r.status_code, r.text)
    return {"Authorization": f"Bearer {r.json()['plaintext']}"}


def _count(engines: Engines, key: dict[str, str], m: FakeModel, text: str) -> int:
    r = httpx.post(
        f"{engines.base}/v1/messages/count_tokens",
        headers=key,
        timeout=TIMEOUT_S,
        json={"model": m.name, "messages": [{"role": "user", "content": text}]},
    )
    assert r.status_code == 200, (r.status_code, r.text)
    n: int = r.json()["input_tokens"]
    return n


def _counting(engines: Engines, m: FakeModel) -> dict[str, Any]:
    tc = engines.row(m)["token_counting"]
    assert tc is not None, "no token_counting after a count"
    out: dict[str, Any] = tc
    return out


@pytest.fixture
def engines(engine_server: EngineServer) -> Iterator[Engines]:
    e = Engines(engine_server)
    try:
        yield e
    finally:
        e.cleanup()


@pytest.fixture
def key(engines: Engines) -> dict[str, str]:
    return _key(engines)


def test_tokenizer_reachable_only_through_extra_args_tokenizer(
    engines: Engines,
    key: dict[str, str],
    tmp_path: Path,
) -> None:
    # The row's tokenizer_repo is a loadable snapshot too, with a tokenizer that counts
    # differently. The engine is launched with the extra_args --tokenizer (it comes last
    # in argv), so that one must count; tokenizer_repo must not.
    from tokenizers import Tokenizer

    repo = f"contract/tokrepo-{uuid.uuid4().hex[:10]}"
    repo_files = _char_tokenizer_files(tmp_path)
    snap = _fake_snapshot(engines.es.hf_cache, repo, repo_files)
    # Precondition: the repo's tokenizer loads and counts one token per character.
    repo_count = len(Tokenizer.from_file(str(snap / "tokenizer.json")).encode(TEXT).ids)
    assert repo_count == len(TEXT)
    estimate = max(1, len(TEXT) // 4)
    assert len({len(WORDS), repo_count, estimate}) == 3, "the three counts must differ"
    m = engines.model(
        tokenize=False,
        snapshot_files=_tokenizer_files(tmp_path),
        row={
            "tokenizer_repo": repo,
            "extra_args": [
                "--tokenizer",
                "{snapshot}/tokenizer-compat",
                "--tokenizer-revision",
                TOKENIZER_REV,
                "--tokenizer-mode",
                "hf",
            ],
        },
    )
    try:
        engines.load(m)
        n = _count(engines, key, m, TEXT)
        assert n == len(WORDS), (n, "repo would say", repo_count, "estimate", estimate)
        tc = _counting(engines, m)
        assert tc["mode"] == "tokenizer", tc
        assert tc["source"].startswith("path:"), tc
        assert "/tokenizer-compat" in tc["source"], tc
        assert repo not in tc["source"], tc
    finally:
        engines.cleanup()


def test_engine_answers_when_no_local_tokenizer(
    engines: Engines,
    key: dict[str, str],
) -> None:
    m = engines.model(tokenize=True)
    try:
        engines.load(m)
        # The fake engine counts words; the char estimate (len//4) would say 7.
        assert _count(engines, key, m, TEXT) == len(WORDS)
        tc = _counting(engines, m)
        assert tc["mode"] == "engine", tc
        assert tc["source"].startswith("engine:"), tc
    finally:
        engines.cleanup()


def test_estimate_only_when_engine_cannot(
    engines: Engines,
    key: dict[str, str],
) -> None:
    m = engines.model(tokenize=False)
    try:
        engines.load(m)
        text = "one two three four five six seven eight nine ten eleven twelve"
        assert _count(engines, key, m, text) == max(1, len(text) // 4)
        tc = _counting(engines, m)
        assert tc["mode"] == "estimate", tc
    finally:
        engines.cleanup()


# --- measurement ---------------------------------------------------------------------------


def _prompt(n_bytes: int) -> str:
    unit = " ".join(WORDS) + " "
    return (unit * (n_bytes // len(unit) + 1))[:n_bytes]


def _ttfb_s(engines: Engines, key: dict[str, str], m: FakeModel, text: str) -> float:
    """Seconds from sending a streamed chat request to its first response byte."""
    t0 = time.perf_counter()
    with httpx.stream(
        "POST",
        f"{engines.base}/v1/chat/completions",
        headers=key,
        timeout=TIMEOUT_S,
        json={
            "model": m.name,
            "stream": True,
            "max_tokens": 4,
            "messages": [{"role": "user", "content": text}],
        },
    ) as resp:
        assert resp.status_code == 200, resp.read()
        chunks = resp.iter_raw()
        next(chunks)
        dt = time.perf_counter() - t0
        for _ in chunks:
            pass
    return dt


def test_measure_ttfb_engine_vs_tokenizer(
    engines: Engines,
    key: dict[str, str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A measurement, never a bound: prints TTFB per mode and prompt size (run with -s)."""
    rows: list[str] = []
    # One loaded model per GPU: the two modes are measured one after the other.
    for mode in ("engine", "tokenizer"):
        if mode == "engine":
            m = engines.model(tokenize=True)
        else:
            m = engines.model(
                tokenize=False,
                snapshot_files=_tokenizer_files(tmp_path),
                row={"extra_args": ["--tokenizer", "{snapshot}/tokenizer-compat"]},
            )
        try:
            engines.load(m)
            for size in (1_000, 300_000):
                text = _prompt(size)
                _ttfb_s(engines, key, m, text)  # warm-up: loads the tokenizer, opens the pool
                runs = [_ttfb_s(engines, key, m, text) for _ in range(7)]
                rows.append(
                    f"TTFB mode={mode} prompt={size}B "
                    f"median={statistics.median(runs) * 1000:.1f}ms "
                    f"min={min(runs) * 1000:.1f}ms max={max(runs) * 1000:.1f}ms"
                )
            # The measurement is of the mode it names.
            _count(engines, key, m, TEXT)
            assert _counting(engines, m)["mode"] == mode
            engines.unload(m)
            engines.wait_status(m, "pulled")
        finally:
            engines.cleanup()
    with capsys.disabled():
        print("\n" + "\n".join(rows))
