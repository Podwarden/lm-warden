"""The load steps' labels and per-backend order are pinned.

The line parsers moved to lmw (``lmw/src/engine/load/parse.rs``); their
behaviour is pinned by ``lmw/tests/load_progress_golden.rs`` over the fixed
``tests/fixtures/load_progress/expected/parse/`` vectors.
"""

from __future__ import annotations

from app.runtime.load_progress.parse import LLAMACPP_STEPS, STEP_LABELS, VLLM_STEPS, Step


def test_step_labels_pinned():
    assert STEP_LABELS == {
        Step.START: "Start engine",
        Step.WEIGHTS: "Load weights",
        Step.COMPILE: "Compile kernels",
        Step.KV: "Size KV cache",
        Step.TUNE: "Tune kernels",
        Step.GRAPHS: "Capture CUDA graphs",
        Step.WARMUP: "Warm-up request",
    }


def test_step_tuples():
    assert VLLM_STEPS == (
        Step.START,
        Step.WEIGHTS,
        Step.COMPILE,
        Step.KV,
        Step.TUNE,
        Step.GRAPHS,
        Step.WARMUP,
    )
    assert LLAMACPP_STEPS == (Step.START, Step.WEIGHTS, Step.WARMUP)
