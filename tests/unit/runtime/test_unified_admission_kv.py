"""The KV cache in the unified-memory admission estimate (BACKLOG-macos P6).

Weights alone under-count a Mac load: the KV cache for the context the engine
will hold lives in the same unified memory. The rules under test:

* An EXPLICIT context (the live override -- e.g. the load preflight's cap --
  else the row's ``max_model_len``) is FIRM: weights + KV must fit or the load
  is refused, because the engine is told that context.
* No explicit context: the model's own ``max_position_embeddings`` is charged
  SOFTLY -- reserved in lmw's ledger up to the remaining headroom, never the
  reason for a refusal (llama.cpp's ``--fit`` shrinks an unflagged context to
  what is free; mlx_lm grows its cache lazily).
* Unreadable KV shape: a soft fallback of a quarter of the weights -- never 0,
  never a refusal the weights-only rule would not have made.

Only the sizing lives in Python (``kv_cache_reserve``, sent in each load's claim);
lmw's ledger applies these rules (lmw/tests/supervisor_admission.rs).
"""

import json
from fractions import Fraction
from types import SimpleNamespace

import pytest

from app.runtime.unified_admission import KvReserve, kv_cache_reserve

GIB = 1024**3


# Llama-3-8B shape: 32 layers x 8 KV heads x 128 head_dim, bf16 ->
# 2 * 8 * 128 * 2 bytes * 32 layers = 128 KiB per token; 8192 tokens = 1 GiB.
LLAMA8B = {
    "hidden_size": 4096,
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "max_position_embeddings": 131072,
    "torch_dtype": "bfloat16",
}
PER_TOKEN = 128 * 1024


def _row(**kw):
    base = {
        "id": "m",
        "served_model_name": "m",
        "max_model_len": None,
        "max_batch_size": 1,
        "extra_args": [],
    }
    base.update(kw)
    return SimpleNamespace(**base)


# --- the pure sizing ---------------------------------------------------------


def test_explicit_row_context_is_firm():
    r = kv_cache_reserve(LLAMA8B, _row(max_model_len=8192), None)
    assert r == KvReserve(nbytes=GIB, context=8192, firm=True)


def test_override_beats_the_row():
    """The load preflight's cap and reload-with-config arrive as overrides:
    that is the context the engine is actually launched with."""
    r = kv_cache_reserve(LLAMA8B, _row(max_model_len=32768), {"max_model_len": 8192})
    assert r.nbytes == GIB and r.context == 8192 and r.firm


def test_override_none_drops_to_the_model_max_softly():
    r = kv_cache_reserve(LLAMA8B, _row(max_model_len=8192), {"max_model_len": None})
    assert r.context == 131072 and not r.firm


def test_null_context_charges_the_model_max_softly():
    r = kv_cache_reserve(LLAMA8B, _row(), None)
    assert r == KvReserve(nbytes=PER_TOKEN * 131072, context=131072, firm=False)


def test_max_batch_size_multiplies_like_the_preflight():
    r = kv_cache_reserve(LLAMA8B, _row(max_model_len=8192, max_batch_size=2), None)
    assert r.nbytes == 2 * GIB


def test_declared_head_dim_and_sliding_layers_are_honoured():
    cfg = dict(
        LLAMA8B,
        head_dim=256,
        layer_types=["sliding_attention", "full_attention"] * 16,
        sliding_window=1024,
    )
    r = kv_cache_reserve(cfg, _row(max_model_len=8192), None)
    per_layer_token = 2 * 8 * 256 * 2
    assert r.nbytes == per_layer_token * (16 * 8192 + 16 * 1024)


def test_text_config_of_a_multimodal_model_is_read():
    cfg = {"text_config": LLAMA8B, "torch_dtype": "bfloat16"}
    assert kv_cache_reserve(cfg, _row(max_model_len=8192), None).nbytes == GIB


@pytest.mark.parametrize(
    ("args", "k", "v"),
    [
        (["-ctk", "q8_0", "-ctv", "q4_0"], Fraction(34, 32), Fraction(18, 32)),
        (["--cache-type-k=q4_0", "--cache-type-v", "f16"], Fraction(18, 32), 2),
        (["--cache-type-k", "f32"], 4, 2),
        # An unknown type is charged the widest ggml width, never under-counted.
        (["-ctk", "weird", "-ctv", "weird"], 4, 4),
    ],
)
def test_llamacpp_kv_cache_types_set_the_element_width(args, k, v):
    r = kv_cache_reserve(LLAMA8B, _row(max_model_len=8192, extra_args=args), None)
    elements_per_side = 8 * 128 * 32 * 8192
    assert r.nbytes == int(elements_per_side * (Fraction(k) + Fraction(v)))


@pytest.mark.parametrize(
    ("args", "context"), [(["-c", "4096"], 4096), (["--ctx-size=16384"], 16384)]
)
def test_llamacpp_ctx_size_in_extra_args_is_a_firm_context(args, context):
    """extra_args are appended last, so llama.cpp's -c/--ctx-size wins over the row."""
    r = kv_cache_reserve(LLAMA8B, _row(max_model_len=8192, extra_args=args), None)
    assert r == KvReserve(nbytes=PER_TOKEN * context, context=context, firm=True)


def test_ctx_size_zero_in_extra_args_means_the_model_max():
    r = kv_cache_reserve(LLAMA8B, _row(extra_args=["-c", "0"]), None)
    assert r.context == 131072 and not r.firm


def test_ctx_size_zero_beats_the_row_and_the_override():
    """-c 0 is llama.cpp's "model max": it overrides the row, so the row's
    8192 must not be charged as a firm context."""
    r = kv_cache_reserve(
        LLAMA8B, _row(max_model_len=8192, extra_args=["-c", "0"]), {"max_model_len": 4096}
    )
    assert r.context == 131072 and not r.firm


def test_the_last_ctx_size_flag_wins():
    r = kv_cache_reserve(
        LLAMA8B, _row(max_model_len=8192, extra_args=["-c", "1024", "--ctx-size", "4096"]), None
    )
    assert r.context == 4096 and r.firm


@pytest.mark.parametrize("value", ["abc", "", "-1", "4k", "1e4", "\u00b2", "\u0663\u0660\u0660"])
def test_garbage_ctx_size_is_soft_never_an_exception(value):
    """llama.cpp would refuse such a value at start; the sizing must not raise."""
    r = kv_cache_reserve(LLAMA8B, _row(max_model_len=8192, extra_args=["-c", value]), None)
    assert r.context == 131072 and not r.firm


@pytest.mark.parametrize(
    "cfg",
    [
        None,
        {},
        {"hidden_size": 4096, "num_attention_heads": 32},  # no layer count
        dict(LLAMA8B, max_position_embeddings=None),  # NULL ctx and no model max
    ],
)
def test_unknown_shape_or_context_is_none(cfg):
    assert kv_cache_reserve(cfg, _row(), None) is None


# --- wiring: on unified memory the supervisor's default estimators read the snapshot ---


def _snapshot(tmp_path, files, slug="models--org--tiny"):
    snap = tmp_path / slug / "snapshots" / "s1"
    snap.mkdir(parents=True)
    for name, content in files.items():
        (snap / name).write_bytes(content)
    return snap


def _unified_supervisor(tmp_path, monkeypatch):
    from tests.unit.runtime.lmw_sup import make_supervisor

    settings = SimpleNamespace(
        load_max_s=7200.0,
        data_dir=str(tmp_path / "data"),
        hf_token_path=str(tmp_path / "tok"),
        hf_cache_dir=str(tmp_path),
    )
    sup, _fake = make_supervisor(settings, monkeypatch, admission_kind="unified")
    return sup


def test_apple_profile_charges_kv_from_the_snapshot_config(tmp_path, monkeypatch):
    """The sizes a unified load's claim carries: the loaded files (the weights and
    config.json) and the KV cache of the explicit context, from the snapshot's
    config.json."""
    _snapshot(tmp_path, {"w.gguf": b"\0" * 1000, "config.json": json.dumps(LLAMA8B).encode()})
    sup = _unified_supervisor(tmp_path, monkeypatch)
    cfg_size = len(json.dumps(LLAMA8B))
    model = _row(id="t", hf_repo="org/tiny", filename="w.gguf", max_model_len=8192)
    assert sup._estimate(model) == 1000 + cfg_size
    assert sup._kv_estimate(model, None) == KvReserve(GIB, 8192, True)


def test_apple_profile_reads_config_from_hf_config_repo(tmp_path, monkeypatch):
    """#106: the config may live in another repo than the weights; the live
    override is the context."""
    _snapshot(tmp_path, {"w.gguf": b"\0" * 1000})
    _snapshot(tmp_path, {"config.json": json.dumps(LLAMA8B).encode()}, slug="models--org--base")
    sup = _unified_supervisor(tmp_path, monkeypatch)
    model = _row(
        id="t",
        hf_repo="org/tiny",
        hf_config_repo="org/base",
        filename="w.gguf",
        max_model_len=8192,
    )
    assert sup._estimate(model) == 1000
    assert sup._kv_estimate(model, {"max_model_len": 16384}) == KvReserve(2 * GIB, 16384, True)
