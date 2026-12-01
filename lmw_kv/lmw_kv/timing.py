"""Always-on, cheap timing of the daemon's operations and of its one big lock.

Why: on d5 a ``begin_saves`` or ``begin_load`` now and then timed out at the client and
nothing in the daemon said why (queued for a thread? waiting for the store lock, held by
whom? slow itself?). Every daemon op, and the background jobs (promotion, NVMe write,
persist), runs in a ``Recorder.span``; the store's condition lock is a ``TimedCondition``
that charges each thread's waiting and holding to the span it is in. Per op the recorder
keeps a sliding window of samples (queue wait, lock wait, lock held, run time, free RAM
slots at the call) and answers p50/p90/p99/max in the ``stats`` reply (``timings``).

A span that waited, queued or ran longer than ``SLOW_S`` logs one WARNING line with the
breakdown: which op, how long it waited for a thread, how long for the lock and who held
it, how long it ran and held the lock itself, slots free, queue depths.

Cost per op: a handful of ``perf_counter`` calls and one deque append under a small lock.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

log = logging.getLogger("lmw_kv.timing")

#: Samples kept per op (the percentiles are over the latest of these).
WINDOW = 512
#: A span that queued, waited for the lock or ran longer than this many seconds logs a warning.
SLOW_S = 1.0
#: Most slow ops kept for the stats reply.
SLOW_KEPT = 20
#: Seconds between two warnings of the same op (a stall hits every caller at once).
WARN_EVERY_S = 0.5
_FIELDS = ("queue", "lock_wait", "lock_held", "run")

_clock = time.perf_counter


class _Span:
    __slots__ = (
        "name", "queue", "t0", "lock_wait", "lock_held", "holder", "holder_wait", "free_slots",
    )  # fmt: skip

    def __init__(self, name: str, queue: float) -> None:
        self.name, self.queue, self.t0 = name, queue, _clock()
        self.lock_wait = self.lock_held = self.holder_wait = 0.0
        self.holder = ""
        self.free_slots = -1


def _quantiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {"p50": 0.0, "p90": 0.0, "p99": 0.0, "max": 0.0}
    v = sorted(values)
    n = len(v)

    def at(q: float) -> float:
        return v[min(n - 1, int(q * n))]

    return {"p50": at(0.5), "p90": at(0.9), "p99": at(0.99), "max": v[-1]}


class _Op:
    def __init__(self) -> None:
        self.count = 0
        self.max_ever = dict.fromkeys(_FIELDS, 0.0)
        self.window: deque[tuple[float, float, float, float, int]] = deque(maxlen=WINDOW)
        self.last_warn = float("-inf")


class Recorder:
    """The daemon's timings. Thread-safe."""

    def __init__(
        self,
        gauges: Callable[[bool], dict[str, Any]] | None = None,
        slow_s: float = SLOW_S,
        clock: Callable[[], float] = _clock,
    ) -> None:
        self._lock = threading.Lock()
        self._ops: dict[str, _Op] = {}
        self._tls = threading.local()
        self._gauges = gauges
        self.slow_s = slow_s
        self._clock = clock
        self.slow: deque[dict[str, Any]] = deque(maxlen=SLOW_KEPT)
        self.slow_total = 0
        # who holds the store lock right now (set by ``TimedCondition``)
        self.holder = ""
        self.holder_since = 0.0

    # ---- spans -----------------------------------------------------------------------

    def _stack(self) -> list[_Span]:
        st: list[_Span] | None = getattr(self._tls, "stack", None)
        if st is None:
            st = self._tls.stack = []
        return st

    def current(self) -> _Span | None:
        st = self._stack()
        return st[-1] if st else None

    @contextmanager
    def span(self, name: str, queue: float = 0.0) -> Iterator[_Span]:
        """Time one op. ``queue`` is how long it waited for a thread before this starts."""
        sp = _Span(name, queue)
        if self._gauges is not None:
            try:
                sp.free_slots = int(self._gauges(False).get("slots_free", -1))
            except Exception:  # a gauge never breaks an op
                pass
        st = self._stack()
        st.append(sp)
        try:
            yield sp
        finally:
            st.pop()
            self._finish(sp, self._clock() - sp.t0)

    def wrap(self, name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        """``fn`` run inside a span ``name`` (for background jobs)."""

        def timed(*args: Any, **kw: Any) -> Any:
            with self.span(name):
                return fn(*args, **kw)

        timed.__wrapped__ = fn  # type: ignore[attr-defined]
        return timed

    def lock_waited(self, wait: float, holder: str) -> None:
        sp = self.current()
        if sp is None:
            self._add_other(wait, 0.0)
            return
        sp.lock_wait += wait
        if wait >= sp.holder_wait:
            sp.holder_wait, sp.holder = wait, holder

    def lock_released(self, held: float) -> None:
        sp = self.current()
        if sp is None:
            self._add_other(0.0, held)
        else:
            sp.lock_held += held

    def _add_other(self, wait: float, held: float) -> None:
        """Lock time spent outside any span (a thread nobody instrumented)."""
        if wait or held:
            self._record("(other)", 0.0, wait, held, wait + held, -1)

    # ---- recording ---------------------------------------------------------------------

    def _finish(self, sp: _Span, run: float) -> None:
        self._record(sp.name, sp.queue, sp.lock_wait, sp.lock_held, run, sp.free_slots)
        worst = max(sp.queue, sp.lock_wait, run)
        if worst > self.slow_s:
            self._warn(sp, run)

    def _record(
        self, name: str, queue: float, wait: float, held: float, run: float, free: int
    ) -> None:
        with self._lock:
            op = self._ops.get(name)
            if op is None:
                op = self._ops[name] = _Op()
            op.count += 1
            op.window.append((queue, wait, held, run, free))
            for f, v in zip(_FIELDS, (queue, wait, held, run), strict=True):
                if v > op.max_ever[f]:
                    op.max_ever[f] = v

    def _warn(self, sp: _Span, run: float) -> None:
        now = self._clock()
        gauges: dict[str, Any] = {}
        if self._gauges is not None:
            try:
                gauges = self._gauges(True)
            except Exception:
                gauges = {}
        row = {
            "op": sp.name,
            "at": round(time.time(), 1),
            "queue_s": round(sp.queue, 3),
            "lock_wait_s": round(sp.lock_wait, 3),
            "lock_holder": sp.holder,
            "lock_held_s": round(sp.lock_held, 3),
            "run_s": round(run, 3),
            "slots_free_at_call": sp.free_slots,
            "gauges": gauges,
        }
        with self._lock:
            self.slow.append(row)
            self.slow_total += 1
            op = self._ops.get(sp.name)
            quiet = op is not None and now - op.last_warn < WARN_EVERY_S
            if op is not None and not quiet:
                op.last_warn = now
        if quiet:
            return
        log.warning(
            "slow %s: queued %.2fs for a thread, waited %.2fs for the store lock%s, "
            "held it %.2fs, ran %.2fs; slots free at call %d, now %s",
            sp.name,
            sp.queue,
            sp.lock_wait,
            f" (held by {sp.holder})" if sp.holder else "",
            sp.lock_held,
            run,
            sp.free_slots,
            gauges,
        )

    # ---- reading -----------------------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            items = [(n, o.count, list(o.window), dict(o.max_ever)) for n, o in self._ops.items()]
            slow = list(self.slow)
            slow_total = self.slow_total
        ops: dict[str, Any] = {}
        for name, count, win, ever in items:
            row: dict[str, Any] = {"count": count, "window": len(win)}
            for i, f in enumerate(_FIELDS):
                q = _quantiles([w[i] for w in win])
                q = {k: round(v, 5) for k, v in q.items()}
                q["max_ever"] = round(ever[f], 5)
                row[f] = q
            frees = [w[4] for w in win if w[4] >= 0]
            row["slots_free_at_call_min"] = min(frees) if frees else None
            ops[name] = row
        gauges: dict[str, Any] = {}
        if self._gauges is not None:
            try:
                gauges = self._gauges(True)
            except Exception:
                gauges = {}
        return {
            "window": WINDOW,
            "slow_s": self.slow_s,
            "ops": ops,
            "gauges": gauges,
            "slow_total": slow_total,
            "slow": slow,
        }


class TimedCondition(threading.Condition):
    """``threading.Condition`` that reports each outermost acquire's wait and hold to the
    recorder, charged to the acquiring thread's current span. A ``wait()`` releases the lock:
    that time is not "held". Re-entrant acquires (the store takes its lock inside itself) are
    not counted again."""

    def __init__(self, rec: Recorder) -> None:
        super().__init__()  # an RLock, as before
        self._rec = rec
        self._depth = threading.local()

    def _state(self) -> Any:
        d = self._depth
        if not hasattr(d, "n"):
            d.n, d.t, d.slept = 0, 0.0, 0.0
        return d

    def __enter__(self) -> bool:
        d = self._state()
        if d.n:  # re-entrant
            d.n += 1
            return super().__enter__()
        rec = self._rec
        holder = rec.holder
        t0 = _clock()
        got = super().__enter__()
        t1 = _clock()
        d.n, d.t, d.slept = 1, t1, 0.0
        if t1 - t0 > 0.0005:  # an uncontended acquire is not worth a sample
            rec.lock_waited(t1 - t0, holder)
        sp = rec.current()
        rec.holder, rec.holder_since = (sp.name if sp else "(other)"), t1
        return got

    def __exit__(self, *exc: Any) -> None:
        d = self._state()
        d.n -= 1
        if d.n == 0:
            held = max(_clock() - d.t - d.slept, 0.0)
            self._rec.holder = ""
            self._rec.lock_released(held)
        super().__exit__(*exc)

    def wait(self, timeout: float | None = None) -> bool:
        d = self._state()
        holder = self._rec.holder
        self._rec.holder = ""
        t0 = _clock()
        try:
            return super().wait(timeout)
        finally:
            d.slept += _clock() - t0  # the lock was let go for all of it
            self._rec.holder = holder
