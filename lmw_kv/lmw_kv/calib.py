"""Load-or-recompute cost model (protocol minor 6).

Loading a stored prefix from RAM or NVMe is not always faster than computing it again on
the GPU: on d5 (Inkling-2-Mini, TP4, 4x A4000) a 2,240-token prompt loaded from NVMe took
1.73 s against about 0.3 s to recompute, and a 70k-token one 28.6 s against 20.5 s. This
module learns, from real traffic, what each path costs:

- ``ram`` and ``nvme``: seconds to load ``tokens`` of a prefix from that tier, ``a + b*tokens``
  (every finished load reports its tier split and wall time: ``Store.record_hits``);
- ``compute``: seconds to prefill ``tokens`` on the GPU, ``c + d*tokens`` (LM Warden reports
  the TTFT of every request that prefilled alone and loaded nothing).

Each line is a robust (Theil-Sen) fit over a sliding window of the latest samples, so one
slow request (queueing, a cold cache) does not move it. Until a line has ``MIN_SAMPLES``
samples it is the default below, which are the prod numbers above (the RAM line is a guess:
RAM loads were never measured; the first real samples replace it). The window is persisted
to a small JSON file so a daemon restart keeps what it learned.

The daemon owns the model; the connector reads it from every ``lookup_many`` reply and
decides in ``connector_logic.decide_load``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import threading
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger("lmw_kv.calib")

KINDS = ("ram", "nvme", "compute")
#: Latest samples kept per line.
WINDOW = 96
#: Samples a line needs before its fit replaces the default.
MIN_SAMPLES = 8
#: Samples below this many tokens are noise (fixed overhead dominates), not a data point.
MIN_SAMPLE_TOKENS = 256
#: The widest token range the samples must span for a slope AND intercept fit; narrower
#: windows fit the slope only, around the default intercept.
MIN_SPREAD = 1.5
#: Most seconds one sample may claim (a stuck request is not a measurement).
MAX_SAMPLE_S = 600.0
#: Bounds on a fitted line.
MAX_INTERCEPT_S = 10.0
MIN_SLOPE = 1e-7
#: Seconds between writes of the calibration file.
SAVE_EVERY_S = 30.0
FILE_VERSION = 1

#: (a, b): seconds = a + b * tokens. ``nvme`` and ``compute`` are the d5 measurements on the
#: daemon with the latency work (dev-41e95203): three 44,544-token NVMe loads took 3.2 to 6.5 s,
#: recomputing the same prompt 12.5 to 12.9 s (about 3.5k tok/s). The first numbers (1.73 s at
#: 2,240 tokens, 28.6 s at 70k) came from the old daemon and its save/load timeouts and are
#: obsolete. ``ram`` is a guess. The defaults are deliberately load-favouring: until a line has
#: ``MIN_SAMPLES`` real samples the scheduler skips a load only when it is tiny
#: (``connector_logic.UNFITTED_MIN_LOAD_TOKENS``).
DEFAULTS: dict[str, tuple[float, float]] = {
    "ram": (0.05, 5e-5),
    "nvme": (0.6, 1.0e-4),
    "compute": (0.3, 2.8e-4),
}
#: The most recent decisions kept for the stats reply.
RECENT_DECISIONS = 50


@dataclass(frozen=True)
class Line:
    a: float
    b: float
    n: int  # samples in the window (the fit is used only from MIN_SAMPLES)
    fitted: bool

    def cost(self, tokens: float) -> float:
        return self.a + self.b * max(tokens, 0.0)


def _median(v: list[float]) -> float:
    v = sorted(v)
    m = len(v) // 2
    return v[m] if len(v) % 2 else (v[m - 1] + v[m]) / 2


def fit_line(samples: list[tuple[int, float]], default: tuple[float, float]) -> Line:
    """Theil-Sen over ``samples`` (tokens, seconds); the default until enough samples."""
    n = len(samples)
    a0, b0 = default
    if n < MIN_SAMPLES:
        return Line(a0, b0, n, False)
    toks = [t for t, _ in samples]
    if max(toks) < MIN_SPREAD * max(min(toks), 1):
        # one size only: keep the default intercept, learn the slope around it, but the
        # line stays "unfitted" (the scheduler is load-favouring on it)
        b = _median([(s - a0) / t for t, s in samples if t > 0])
        return Line(a0, max(b, MIN_SLOPE), n, False)  # not trusted to skip a load
    slopes = [
        (s2 - s1) / (t2 - t1)
        for i, (t1, s1) in enumerate(samples)
        for t2, s2 in samples[i + 1 :]
        if t2 != t1
    ]
    b = max(_median(slopes), MIN_SLOPE)
    a = min(max(_median([s - b * t for t, s in samples]), 0.0), MAX_INTERCEPT_S)
    return Line(a, b, n, True)


def break_even(load: Line, compute: Line) -> int | None:
    """Fewest tokens above which loading beats recomputing, or None (never)."""
    if compute.b <= load.b:
        return None if load.a > 0 else 0
    return max(0, round(load.a / (compute.b - load.b)))


class CostModel:
    """Thread-safe; the daemon's one instance."""

    def __init__(self, path: Path | None = None, clock: Any = time.time) -> None:
        self._lock = threading.Lock()
        self._path = path
        self._clock = clock
        self._win: dict[str, deque[tuple[int, float]]] = {k: deque(maxlen=WINDOW) for k in KINDS}
        self._total = dict.fromkeys(KINDS, 0)
        self._lines: dict[str, Line | None] = dict.fromkeys(KINDS)
        self._last_save = 0.0
        self._dirty = False
        self.skipped: dict[str, dict[str, int]] = {
            t: {"decisions": 0, "tokens": 0} for t in ("ram", "nvme")
        }
        self.loaded = {"decisions": 0, "ram_tokens": 0, "nvme_tokens": 0}
        self.recent: deque[dict[str, Any]] = deque(maxlen=RECENT_DECISIONS)
        if path is not None:
            self._load()

    # ---- samples ---------------------------------------------------------------------

    def record(self, kind: str, tokens: int, seconds: float) -> bool:
        """Add one sample; False when it was refused (unknown kind, too small, absurd)."""
        if (
            kind not in self._win
            or isinstance(tokens, bool)
            or not isinstance(tokens, int)
            or isinstance(seconds, bool)
            or not isinstance(seconds, int | float)
            or tokens < MIN_SAMPLE_TOKENS
            or not 0 < seconds <= MAX_SAMPLE_S
        ):
            return False
        with self._lock:
            self._win[kind].append((tokens, float(seconds)))
            self._total[kind] += 1
            self._lines[kind] = None
            self._dirty = True
        self.maybe_save()
        return True

    def record_load(self, ram_tokens: int, nvme_tokens: int, seconds: float) -> None:
        """A finished load: ``seconds`` for the whole load. A single-tier load is a sample of
        that tier; a mixed one gives the NVMe tier what the RAM line does not explain."""
        if ram_tokens > 0 and nvme_tokens <= 0:
            self.record("ram", ram_tokens, seconds)
        elif nvme_tokens > 0 and ram_tokens <= 0:
            self.record("nvme", nvme_tokens, seconds)
        elif ram_tokens > 0 and nvme_tokens > 0:
            rest = seconds - self.line("ram").cost(ram_tokens)
            if rest > 0:
                self.record("nvme", nvme_tokens, rest)

    def record_decision(
        self,
        *,
        loaded_ram: int,
        loaded_nvme: int,
        skipped_ram: int,
        skipped_nvme: int,
        why: str = "",
    ) -> None:
        with self._lock:
            self.loaded["decisions"] += 1
            self.loaded["ram_tokens"] += max(loaded_ram, 0)
            self.loaded["nvme_tokens"] += max(loaded_nvme, 0)
            for tier, n in (("ram", skipped_ram), ("nvme", skipped_nvme)):
                if n > 0:
                    self.skipped[tier]["decisions"] += 1
                    self.skipped[tier]["tokens"] += n
            self.recent.append(
                {
                    "t": round(self._clock(), 1),
                    "loaded_ram": loaded_ram,
                    "loaded_nvme": loaded_nvme,
                    "skipped_ram": skipped_ram,
                    "skipped_nvme": skipped_nvme,
                    "why": str(why)[:200],
                }
            )

    # ---- the model -------------------------------------------------------------------

    def line(self, kind: str) -> Line:
        with self._lock:
            ln = self._lines[kind]
            if ln is None:
                ln = self._lines[kind] = fit_line(list(self._win[kind]), DEFAULTS[kind])
            return ln

    def params(self) -> dict[str, list[float]]:
        """The compact model that rides on every ``lookup_many`` reply: kind -> [a, b, fitted]."""
        out: dict[str, list[float]] = {}
        for k in KINDS:
            ln = self.line(k)
            out[k] = [round(ln.a, 5), float(f"{ln.b:.4g}"), int(ln.fitted)]
        return out

    def snapshot(self) -> dict[str, Any]:
        """Everything the stats reply and the page show."""
        lines = {k: self.line(k) for k in KINDS}
        out: dict[str, Any] = {
            "minor": 6,
            "tiers": {},
            "skipped": {t: dict(v) for t, v in self.skipped.items()},
            "loaded": dict(self.loaded),
            "recent": list(self.recent),
            "persisted": self._path is not None,
        }
        comp = lines["compute"]
        for k in KINDS:
            ln = lines[k]
            row: dict[str, Any] = {
                "a": round(ln.a, 5),
                "b": float(f"{ln.b:.4g}"),
                "samples": ln.n,
                "samples_total": self._total[k],
                "fitted": ln.fitted,
            }
            if k != "compute":
                row["break_even_tokens"] = break_even(ln, comp)
            out["tiers"][k] = row
        return out

    # ---- persistence -----------------------------------------------------------------

    def _load(self) -> None:
        assert self._path is not None
        try:
            raw = json.loads(self._path.read_text())
            if raw.get("version") != FILE_VERSION:
                return
            for k in KINDS:
                for t, s in raw.get("samples", {}).get(k, [])[-WINDOW:]:
                    if (
                        isinstance(t, int)
                        and isinstance(s, int | float)
                        and t >= MIN_SAMPLE_TOKENS
                        and 0 < s <= MAX_SAMPLE_S
                    ):
                        self._win[k].append((t, float(s)))
                tot = raw.get("totals", {}).get(k)
                self._total[k] = tot if isinstance(tot, int) and tot >= 0 else len(self._win[k])
            for t in ("ram", "nvme"):
                got = raw.get("skipped", {}).get(t, {})
                for f in ("decisions", "tokens"):
                    v = got.get(f)
                    if isinstance(v, int) and v >= 0:
                        self.skipped[t][f] = v
        except FileNotFoundError:
            pass
        except (OSError, ValueError, AttributeError, TypeError) as exc:
            log.warning(
                "KV calibration file %s unreadable, starting from defaults: %s", self._path, exc
            )
            for k in KINDS:
                self._win[k].clear()

    def maybe_save(self, force: bool = False) -> None:
        if self._path is None:
            return
        now = time.monotonic()
        with self._lock:
            if not force and (not self._dirty or now - self._last_save < SAVE_EVERY_S):
                return
            self._last_save, self._dirty = now, False
            doc = {
                "version": FILE_VERSION,
                "samples": {k: [list(s) for s in self._win[k]] for k in KINDS},
                "totals": dict(self._total),
                "skipped": {t: dict(v) for t, v in self.skipped.items()},
            }
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self._path.parent, prefix=".calib-")
            with os.fdopen(fd, "w") as f:
                json.dump(doc, f)
            os.replace(tmp, self._path)
        except OSError as exc:  # an optimisation: never fails a request
            log.warning("KV calibration not saved to %s: %s", self._path, exc)


#: Most per-model cost models one daemon keeps; past it a new model's samples go to the
#: shared one (a model is a served model: there are a handful).
MAX_MODELS = 64


def _owner_file(path: Path, owner: str) -> Path:
    """``calib.json`` -> ``calib-<owner>.json`` next to it (owner: the model id, made safe)."""
    safe = "".join(c if c.isascii() and (c.isalnum() or c in "-_") else "_" for c in owner)[:64]
    if safe != owner:  # changed: two odd names must not share a file
        safe += "-" + hashlib.sha256(owner.encode("utf-8")).hexdigest()[:8]
    return path.with_name(f"{path.stem}-{safe}{path.suffix}")


class CostModels:
    """One ``CostModel`` per model (the namespaces' ``owner``: LM Warden's model id).

    Loading and computing cost differ between models, so one shared model let a model that
    was benchmarked steer another one's decisions (seen on VM 109: Qwen4 ran on Inkling's
    NVMe line, which said "never load"). The ``""`` model is the shared one of minor 6 and
    keeps ``calib.json``; each owner gets ``calib-<owner>.json``. A sample or question that
    names no owner (an older client) uses the shared model, unless the store resolves it to
    the one model it serves.
    """

    def __init__(self, path: Path | None = None, clock: Any = time.time) -> None:
        self._path = path
        self._clock = clock
        self._lock = threading.Lock()
        self._models: dict[str, CostModel] = {"": CostModel(path, clock)}

    def get(self, owner: str = "") -> CostModel:
        with self._lock:
            m = self._models.get(owner)
            if m is not None:
                return m
            if len(self._models) >= MAX_MODELS:
                return self._models[""]
            path = None if self._path is None else _owner_file(self._path, owner)
            m = self._models[owner] = CostModel(path, self._clock)
            return m

    def owners(self) -> list[str]:
        with self._lock:
            return [o for o in self._models if o]

    def record(self, kind: str, tokens: int, seconds: float, owner: str = "") -> bool:
        return self.get(owner).record(kind, tokens, seconds)

    def record_load(
        self, ram_tokens: int, nvme_tokens: int, seconds: float, owner: str = ""
    ) -> None:
        self.get(owner).record_load(ram_tokens, nvme_tokens, seconds)

    def record_decision(self, *, owner: str = "", **kw: Any) -> None:
        self.get(owner).record_decision(**kw)

    def line(self, kind: str, owner: str = "") -> Line:
        return self.get(owner).line(kind)

    def params(self, owner: str = "") -> dict[str, list[float]]:
        return self.get(owner).params()

    def snapshot(self, primary: str = "") -> dict[str, Any]:
        """``primary``'s model (the one model served, else the shared one) as minor 6 shows
        it, plus every model's under ``by_owner``."""
        out = self.get(primary).snapshot()
        out["owner"] = primary
        out["by_owner"] = {o: self.get(o).snapshot() for o in ["", *self.owners()]}
        return out

    def maybe_save(self, force: bool = False) -> None:
        with self._lock:
            models = list(self._models.values())
        for m in models:
            m.maybe_save(force=force)


class TieredCounts(list):  # type: ignore[type-arg]
    """``lookup_many``'s counts, with the daemon's tier report (minor 6) beside them:
    ``tiers[i]`` is ``[ram_lead, ram_blocks, nvme_blocks, ram_bytes, nvme_bytes]`` of query
    i's stored prefix; ``lines`` is the daemon's cost model (``lines_from_params``)."""

    tiers: list[list[int]] | None = None
    lines: dict[str, Line] | None = None


# ---- reading the model on the connector side ----------------------------------------


def lines_from_params(params: object) -> dict[str, Line] | None:
    """The reply's ``cost`` field -> lines, or None when it is missing or malformed."""
    if not isinstance(params, Mapping):
        return None
    out: dict[str, Line] = {}
    for k in KINDS:
        v = params.get(k)
        if (
            not isinstance(v, list | tuple)
            or len(v) not in (2, 3)
            or not all(isinstance(x, int | float) and not isinstance(x, bool) for x in v)
            or v[0] < 0
            or v[1] <= 0
        ):
            return None
        # a pair (no flag) is read as fitted: it has no default marker to say otherwise
        out[k] = Line(float(v[0]), float(v[1]), 0, bool(v[2]) if len(v) == 3 else True)
    return out


def default_lines() -> dict[str, Line]:
    return {k: Line(a, b, 0, False) for k, (a, b) in DEFAULTS.items()}
