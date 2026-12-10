"""The named phases of a model load, shared across engine backends.

``Step`` is the key ``app/db/repos/load_history.py`` stores per-step load times
under, and the step checklist's label map. The log parser, tracker and stall
policy that used these live in lmw (``lmw/src/engine/load/``) since the Python
load runner was deleted (slice 1).
"""

from __future__ import annotations

from enum import Enum

__all__ = [
    "Step",
    "STEP_LABELS",
    "VLLM_STEPS",
    "LLAMACPP_STEPS",
]


class Step(str, Enum):
    """A named phase of model load, shared across engine backends.

    The string value is the key used in the step checklist / UI label map.
    """

    START = "START"
    WEIGHTS = "WEIGHTS"
    COMPILE = "COMPILE"
    KV = "KV"
    TUNE = "TUNE"
    GRAPHS = "GRAPHS"
    WARMUP = "WARMUP"


STEP_LABELS: dict[Step, str] = {
    Step.START: "Start engine",
    Step.WEIGHTS: "Load weights",
    Step.COMPILE: "Compile kernels",
    Step.KV: "Size KV cache",
    Step.TUNE: "Tune kernels",
    Step.GRAPHS: "Capture CUDA graphs",
    Step.WARMUP: "Warm-up request",
}

VLLM_STEPS: tuple[Step, ...] = (
    Step.START,
    Step.WEIGHTS,
    Step.COMPILE,
    Step.KV,
    Step.TUNE,
    Step.GRAPHS,
    Step.WARMUP,
)

LLAMACPP_STEPS: tuple[Step, ...] = (
    Step.START,
    Step.WEIGHTS,
    Step.WARMUP,
)
