"""A stand-in for ``lmw``'s model table routes (lmw/src/engine/supervisor/api.rs),
served through ``lmw_internal._transport`` (``httpx.MockTransport``).

It keeps the table the way lmw does: the port pool (10000-10999, lowest first,
a released port back at the front), the GPU ledger with today's conflict text,
the entries with their states and generations (never reset), the claims, and
one exit record per model. An engine "exits" when a test calls ``exit_engine``.

A load whose ``meta`` carries ``runner`` gets a load outcome, as lmw's runner
records it (lmw/src/engine/load/runner.rs): a test sets it with ``set_outcome``;
an exit, an unload or ``load-end`` closes it (``stopped`` if none), ``ready``
closes it (``healthy`` if none), and only ``gave_up`` may replace ``healthy``.
``GET models/<id>/load-outcome`` long-polls it (``skip=<kind>``), ``ready``
answers ``ready_times``, and ``GET load-progress[/<id>]`` answers ``progress``
(raw snapshots by model id; ``progress_answer`` overrides).
Every request is recorded in ``requests`` (method, path, JSON body), and
``on_request`` lets a test fail or watch a request as it arrives.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import unquote

import httpx

from app.runtime.lmw_supervisor import conflict_message

PREFIX = "/internal/v1/"


def _bad(text: str) -> httpx.Response:
    return httpx.Response(422, json={"detail": text})


def _conflict(detail: str, kind: str, **extra: Any) -> httpx.Response:
    return httpx.Response(409, json={"detail": detail, "kind": kind, **extra})


@dataclass
class Entry:
    run_id: str
    port: int
    host: str
    state: str
    generation: int
    meta: Any
    pid: int | None


@dataclass
class FakeLmw:
    secret: str
    docker: bool = False
    pid: int = 4242
    admission: dict[str, Any] = field(default_factory=lambda: {"kind": "gpus"})
    # The answer the next unload gives as the run's code (lmw's terminate code).
    unload_rc: int | None = -15
    # Set: the load answers this instead of spawning (an httpx.Response or an exception).
    load_answer: Any = None
    # Seconds a load waits before it registers (a docker pull, say).
    load_delay: float = 0.0
    # The load registers the model, then the connection drops (the answer is lost).
    drop_after_register: bool = False
    # Set: the unload / the snapshot answers this instead (an httpx.Response or an
    # exception the transport raises); an unload answered this way changes nothing.
    unload_answer: Any = None
    snapshot_answer: Any = None
    requests: list[tuple[str, str, Any]] = field(default_factory=list)
    on_request: Callable[[str, str, Any], None] | None = None
    free: list[int] = field(default_factory=lambda: list(range(10000, 11000)))
    used: set[int] = field(default_factory=set)
    entries: dict[str, Entry] = field(default_factory=dict)
    generations: dict[str, int] = field(default_factory=dict)
    claims: dict[str, str] = field(default_factory=dict)
    gpus: dict[int, str] = field(default_factory=dict)
    labels: dict[str, str] = field(default_factory=dict)
    unified: dict[str, Any] = field(default_factory=dict)
    exits: dict[str, tuple[int, int]] = field(default_factory=dict)
    # model_id -> [generation, outcome dict or None, closed]
    outcomes: dict[str, list[Any]] = field(default_factory=dict)
    # The ``ready`` answer of a load with a runner.
    ready_times: dict[str, Any] = field(
        default_factory=lambda: {"total_s": 12.5, "step_durations": {"WEIGHTS": 4.0, "WARMUP": 1.5}}
    )
    progress: dict[str, dict[str, Any]] = field(default_factory=dict)
    progress_answer: Any = None
    # The watchdog's health watch and restart budget (slice 1 MR5b): scripted answers,
    # consumed in order per model (the last one repeats). An entry is a dict (200 JSON),
    # an int (that status) or an exception the transport raises.
    health_watch_answers: dict[str, list[Any]] = field(default_factory=dict)
    restart_budget_answers: dict[str, list[Any]] = field(default_factory=dict)
    # Set: every watchdog route answers this instead (an httpx.Response or an exception).
    watchdog_answer: Any = None
    _runs: int = 0
    _ops: asyncio.Lock | None = None
    _waiters: list[asyncio.Event] = field(default_factory=list)

    # ---- helpers for tests ----------------------------------------------------

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def paths(self, method: str | None = None) -> list[str]:
        return [p for m, p, _ in self.requests if method is None or m == method]

    def bodies(self, path: str) -> list[Any]:
        return [b for _, p, b in self.requests if p == path]

    def snapshot(self) -> dict[str, Any]:
        return {
            "models": {
                mid: {
                    "run_id": e.run_id,
                    "port": e.port,
                    "host": e.host,
                    "state": e.state,
                    "generation": e.generation,
                    "meta": e.meta,
                    "pid": e.pid,
                }
                for mid, e in self.entries.items()
            },
            "generations": dict(self.generations),
            "claims": dict(self.claims),
            "gpus": {str(g): m for g, m in self.gpus.items()},
        }

    def register(
        self, model_id: str, *, port: int, gpu_indices: list[int], meta: Any = None
    ) -> int:
        """Put a running model in the table as a load would."""
        for g in gpu_indices:
            self.gpus[g] = model_id
        self._runs += 1
        gen = self.generations.get(model_id, 0) + 1
        self.generations[model_id] = gen
        self.entries[model_id] = Entry(
            run_id=f"run{self._runs:030d}",
            port=port,
            host="127.0.0.1" if not self.docker else f"vllm-warden-engine-{model_id}",
            state="loading",
            generation=gen,
            meta=meta,
            pid=self.pid,
        )
        return gen

    def set_outcome(
        self,
        model_id: str,
        kind: str,
        *,
        reason: str | None = None,
        fatal: bool = False,
        elapsed_s: float = 3.0,
    ) -> None:
        """The runner records ``kind`` for the model's newest load (refused once the
        load is closed, and over an outcome unless ``gave_up`` replaces ``healthy``)."""
        rec = self.outcomes.get(model_id)
        if rec is None or rec[2]:
            return
        cur = rec[1]
        if cur is not None and not (cur["kind"] == "healthy" and kind == "gave_up"):
            return
        rec[1] = {"kind": kind, "reason": reason, "fatal": fatal, "elapsed_s": elapsed_s}
        self._wake()

    def _close(self, model_id: str, generation: int, kind: str = "stopped") -> None:
        rec = self.outcomes.get(model_id)
        if rec is None or rec[0] != generation or rec[2]:
            return
        rec[2] = True
        if rec[1] is None:
            rec[1] = {"kind": kind, "reason": None, "fatal": False, "elapsed_s": 0.5}
        self.progress.pop(model_id, None)
        self._wake()

    def _wake(self) -> None:
        for w in self._waiters:
            w.set()

    def exit_engine(self, model_id: str, rc: int) -> None:
        """The model's engine exits by itself: lmw frees its port and GPUs."""
        self._remove(model_id, rc)

    def _remove(self, model_id: str, rc: int) -> None:
        e = self.entries.pop(model_id, None)
        if e is None:
            return
        self._release_port(e.port)
        self._release_gpus(model_id)
        self.exits[model_id] = (e.generation, rc)
        self._close(model_id, e.generation)
        self._wake()

    def _release_port(self, port: int) -> None:
        if port in self.used:
            self.used.discard(port)
            self.free.insert(0, port)

    def _release_gpus(self, model_id: str) -> None:
        self.gpus = {g: m for g, m in self.gpus.items() if m != model_id}
        self.labels.pop(model_id, None)
        self.unified.pop(model_id, None)

    # ---- the transport --------------------------------------------------------

    def handle(self, req: httpx.Request) -> Any:
        if req.headers.get("authorization") != f"Bearer {self.secret}":
            return httpx.Response(401, json={"detail": "unauthorized"})
        path = req.url.path.removeprefix(PREFIX)
        body = json.loads(req.content) if req.content else None
        self.requests.append((req.method, path, body))
        if self.on_request is not None:
            self.on_request(req.method, path, body)
        parts = [unquote(p) for p in path.split("/")]
        if path == "admission" and req.method == "POST":
            if self.gpus or self.unified:
                return _conflict("admission already has claims", "admission_busy")
            self.admission = body
            return httpx.Response(200, json={})
        if path == "ports/allocate" and req.method == "POST":
            if not self.free:
                return _conflict("no free ports in subprocess range", "port_exhausted")
            p = self.free.pop(0)
            self.used.add(p)
            return httpx.Response(200, json={"port": p})
        if path == "ports/release" and req.method == "POST":
            self._release_port(body["port"])
            return httpx.Response(200, json={})
        if path == "load-progress" and req.method == "GET":
            return self._canned(self.progress_answer) or httpx.Response(
                200, json=[self.progress[m] for m in sorted(self.progress)]
            )
        parts0 = [unquote(p) for p in path.split("/")]
        if len(parts0) == 2 and parts0[0] == "load-progress" and req.method == "GET":
            canned = self._canned(self.progress_answer)
            if canned is not None:
                return canned
            snap = self.progress.get(parts0[1])
            if snap is None:
                return httpx.Response(404, json={"detail": "no active load"})
            return httpx.Response(200, json=snap)
        if (path == "watchdog" and req.method == "GET") or (
            path == "watchdog/retain" and req.method == "POST"
        ):
            return self._canned(self.watchdog_answer) or httpx.Response(
                200, json={"streaks": {}, "restarts": {}} if req.method == "GET" else {}
            )
        if path == "models" and req.method == "GET":
            return self._canned(self.snapshot_answer) or httpx.Response(200, json=self.snapshot())
        if len(parts) == 3 and parts[0] == "models":
            mid, verb = parts[1], parts[2]
            if verb == "claim":
                cur = self.claims.get(mid)
                if cur is None or cur == body["holder"]:
                    self.claims[mid] = body["holder"]
                    return httpx.Response(200, json={"holder": None})
                return httpx.Response(200, json={"holder": cur})
            if verb == "release-claim":
                if self.claims.get(mid) == body["holder"]:
                    del self.claims[mid]
                return httpx.Response(200, json={})
            if verb == "health-watch" and req.method == "POST":
                return self._scripted(self.health_watch_answers, mid, {"probed": False})
            if verb == "restart-budget" and req.method == "POST":
                return self._scripted(self.restart_budget_answers, mid, {"allowed": True})
            if verb == "reap-orphans" and req.method == "POST":
                # Nothing to kill; the request (the doomed pids) is in ``requests``.
                return httpx.Response(200, json={"killed": [], "declined": [], "released": True})
            if verb == "load":
                return self._load(mid, body)
            if verb == "state":
                return self._state(mid, body["to"])
            if verb == "unload":
                return self._canned(self.unload_answer) or self._unload(
                    mid, bool(body.get("force", False))
                )
            if verb == "exit":
                return self._exit(mid, req.url.params)
            if verb == "load-outcome":
                return self._load_outcome(mid, req.url.params)
            if verb == "load-end":
                self._close(mid, int(body["generation"]))
                return httpx.Response(200, json={})
        return httpx.Response(404, json={"detail": "not found"})

    def _scripted(
        self, scripts: dict[str, list[Any]], mid: str, default: dict[str, Any]
    ) -> httpx.Response:
        canned = self._canned(self.watchdog_answer)
        if canned is not None:
            return canned
        queue = scripts.get(mid)
        if not queue:
            return httpx.Response(200, json=default)
        answer = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(answer, BaseException):
            raise answer
        if isinstance(answer, int):
            return httpx.Response(answer, json={"detail": "scripted"})
        return httpx.Response(200, json=answer)

    def _lock(self) -> asyncio.Lock:
        self._ops = self._ops or asyncio.Lock()
        return self._ops

    @staticmethod
    def _canned(answer: Any) -> httpx.Response | None:
        if isinstance(answer, BaseException):
            raise answer
        return answer

    async def _load(self, mid: str, body: dict[str, Any]) -> httpx.Response:
        # As lmw: the load runs detached under the load lock, so a caller that goes
        # away does not stop it; an unload of the same model waits for it.
        task = asyncio.ensure_future(self._load_locked(mid, body))
        answer = await asyncio.shield(task)
        if self.drop_after_register:
            raise httpx.ReadError("connection reset")
        return answer

    async def _load_locked(self, mid: str, body: dict[str, Any]) -> httpx.Response:
        async with self._lock():
            return await self._do_load(mid, body)

    async def _do_load(self, mid: str, body: dict[str, Any]) -> httpx.Response:
        if mid in self.entries:
            return _conflict(f"model {mid} already running", "already_running")
        claim = body["claim"]
        if self.admission.get("kind") == "gpus":
            conflicts = [g for g in claim["gpu_indices"] if self.gpus.get(g, mid) != mid]
            if conflicts:

                def occupant(g: int) -> str:
                    owner = self.gpus[g]
                    return self.labels.get(owner, owner)

                return _conflict(conflict_message(conflicts, occupant), "gpu_conflict")
            for g in claim["gpu_indices"]:
                self.gpus[g] = mid
            if claim.get("label"):
                self.labels[mid] = claim["label"]
        else:
            self.unified[mid] = claim
        if self.load_delay:
            await asyncio.sleep(self.load_delay)
        if self.load_answer is not None:
            self._release_gpus(mid)
            if isinstance(self.load_answer, BaseException):
                raise self.load_answer
            return self.load_answer
        gen = self.register(mid, port=body["port"], gpu_indices=[], meta=body.get("meta"))
        meta = body.get("meta")
        if isinstance(meta, dict) and meta.get("runner") is not None:
            self.outcomes[mid] = [gen, None, False]
        e = self.entries[mid]
        return httpx.Response(
            200, json={"run_id": e.run_id, "pid": e.pid, "host": e.host, "generation": gen}
        )

    def _state(self, mid: str, to: str) -> httpx.Response:
        e = self.entries.get(mid)
        cur = f"ModelState.{e.state.upper()}" if e is not None else "None"
        want, frm = ("warming", "loading") if to == "warming" else ("ready", "warming")
        if e is None or e.state != frm:
            return _conflict(
                f"cannot mark {to} from state {cur}: expected {frm.upper()}", "bad_state"
            )
        e.state = want
        rec = self.outcomes.get(mid)
        if rec is not None and rec[0] == e.generation:
            if to == "ready":
                self._close(mid, e.generation, "healthy")
                return httpx.Response(200, json=self.ready_times)
        return httpx.Response(200, json={})

    async def _unload(self, mid: str, force: bool) -> httpx.Response:
        async with self._lock():
            return self._do_unload(mid, force)

    def _do_unload(self, mid: str, force: bool) -> httpx.Response:
        e = self.entries.get(mid)
        if e is None:
            self._release_gpus(mid)
            return httpx.Response(200, json={"returncode": None})
        if e.state != "ready" and not force:
            return _conflict(
                f"refusing to unload model {mid!r}: state is {e.state.upper()}, "
                "not READY (pass force=True to override)",
                "unload_refused",
                state=e.state.upper(),
            )
        e.state = "unloading"
        rc = self.unload_rc
        self._remove(mid, -1 if rc is None else rc)
        return httpx.Response(200, json={"returncode": rc})

    async def _exit(self, mid: str, params: Any) -> httpx.Response:
        gen = int(params["generation"])
        timeout = min(float(params.get("timeout_s", "30")), 30.0)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            e = self.entries.get(mid)
            if e is None or e.generation != gen:
                rec = self.exits.get(mid)
                rc = rec[1] if rec is not None and rec[0] == gen else -1
                return httpx.Response(200, json={"exited": True, "returncode": rc})
            left = deadline - loop.time()
            if left <= 0:
                return httpx.Response(200, json={"exited": False})
            woken = asyncio.Event()
            self._waiters.append(woken)
            try:
                await asyncio.wait_for(woken.wait(), timeout=left)
            except TimeoutError:
                pass
            finally:
                self._waiters.remove(woken)

    async def _load_outcome(self, mid: str, params: Any) -> httpx.Response:
        gen = int(params["generation"])
        skip = params.get("skip")
        timeout = min(float(params.get("timeout_s", "30")), 30.0)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            rec = self.outcomes.get(mid)
            if rec is None or rec[0] != gen:
                out: dict[str, Any] | None = {
                    "kind": "stopped",
                    "reason": None,
                    "fatal": False,
                    "elapsed_s": 0.0,
                }
            else:
                out = rec[1]
            if out is not None and out["kind"] != skip:
                return httpx.Response(200, json={"done": True, **out})
            if out is not None and (rec is None or rec[0] != gen or rec[2]):
                # As lmw: a closed outcome of kind ``skip`` answers, as ``stopped``.
                return httpx.Response(200, json={"done": True, **out, "kind": "stopped"})
            left = deadline - loop.time()
            if left <= 0:
                return httpx.Response(200, json={"done": False})
            woken = asyncio.Event()
            self._waiters.append(woken)
            try:
                await asyncio.wait_for(woken.wait(), timeout=left)
            except TimeoutError:
                pass
            finally:
                self._waiters.remove(woken)
