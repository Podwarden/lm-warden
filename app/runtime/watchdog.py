"""Engine watchdog: detect a dead engine under a live wrapper, preserve the
evidence, and restore the model to its pre-crash condition.

Why this exists (2026-08-17). The supervisor's exit watcher waited on the
process the driver spawned — for the local driver that is the ``vllm serve``
**wrapper** (today ``lmw`` watches it the same way). vLLM v1 runs ``EngineCore`` and the TP workers
underneath it. Four times in one day EngineCore died while the wrapper stayed
alive, so the wait never returned, ``on_exit`` never fired, the row kept
``status='loaded'`` and the proxy forwarded to a dead engine indefinitely:

    794285  uvicorn (warden api)
    800137  └─ vllm serve          <-- ALIVE, RSS 2.1 GB
    801311     └─ resource_tracker   <-- only child left

The wrapper is also an unreliable signal in the other direction: at 07:39 it did
exit, at 09:03 it was still alive seven minutes later. So this watchdog does not
watch processes at all — it asks the engine's own /health endpoint, which is the
same signal the load path already trusts.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from app.config import Settings
from app.db.database import open_db
from app.db.repos.models import ModelRepo
from app.db.repos.settings import SettingsRepo
from app.runtime.backends import registry

if TYPE_CHECKING:  # pragma: no cover - typing only
    # Imported for annotations only. watchdog is imported BY the
    # supervisor's callers, not the other way round, so a runtime
    # import here would risk a cycle for no benefit.
    from app.runtime.lmw_supervisor import LmwSupervisor
    from app.system import lmw_internal

logger = logging.getLogger(__name__)

PROBE_TIMEOUT_S = 5.0


# Runtime-tunable knobs, read from the settings KV on every tick so an operator's
# change in the Settings UI takes effect on the next pass rather than at the next
# warden restart. The env-derived Settings values are the fallback/default.
WATCHDOG_KEYS = (
    "watchdog_enabled",
    "watchdog_restore_on_boot",
    "watchdog_interval_s",
    "watchdog_failure_threshold",
    "watchdog_max_restarts",
)


async def live_config(settings) -> dict:
    """Effective watchdog config: KV overrides on top of the env defaults."""
    cfg = {
        "enabled": settings.watchdog_enabled,
        "restore_on_boot": True,
        "interval_s": settings.watchdog_interval_s,
        "failure_threshold": settings.watchdog_failure_threshold,
        "max_restarts": settings.watchdog_max_restarts,
    }
    try:
        async with open_db(settings.db_path) as db:
            kv = await SettingsRepo(db).get_many(list(WATCHDOG_KEYS))
    except Exception:  # noqa: BLE001 — a KV read must never stop the watchdog
        logger.warning("watchdog: could not read settings KV; using defaults")
        return cfg
    if (v := kv.get("watchdog_enabled")) is not None:
        cfg["enabled"] = v in ("1", "true", "True")
    if (v := kv.get("watchdog_restore_on_boot")) is not None:
        cfg["restore_on_boot"] = v in ("1", "true", "True")
    for key, name in (
        ("watchdog_interval_s", "interval_s"),
        ("watchdog_failure_threshold", "failure_threshold"),
        ("watchdog_max_restarts", "max_restarts"),
    ):
        if (v := kv.get(key)) is not None:
            try:
                cfg[name] = int(v)
            except ValueError:
                logger.warning("watchdog: ignoring non-numeric %s=%r", key, v)
    return cfg


async def probe_health(
    host: str, port: int, path: str = "/health", *, client: httpx.AsyncClient | None = None
) -> tuple[bool, str]:
    """Probe the engine's own health path. Returns (healthy, detail-for-the-record).

    ``path`` is engine-specific: each backend declares ``capabilities.health_path``
    and the caller resolves it, so the watchdog never hardcodes an engine's route.
    The default keeps a bare call probing the historical /health.

    Both a non-200 and a connection error count as unhealthy. The detail string
    is stored in the crash report: if a dead engine ever answers 200 here, that
    record is what proves this probe is too weak and must escalate to a real
    generation.

    ``client`` lets a frequent caller (/readyz, #342) reuse one pooled client;
    its own timeout then applies. Without one, a client is made per call.
    """
    url = f"http://{host}:{port}{path}"
    try:
        if client is not None:
            r = await client.get(url)
        else:
            async with httpx.AsyncClient(timeout=PROBE_TIMEOUT_S) as c:
                r = await c.get(url)
        return r.status_code == 200, f"HTTP {r.status_code}: {r.text[:200]}"
    except Exception as exc:  # noqa: BLE001 — any failure to reach it is unhealthy
        return False, f"{type(exc).__name__}: {exc}"


def engine_health_path(row: Any) -> str:
    """The row's backend health path (``capabilities.health_path``); /health
    when the registry cannot say, so a registry hiccup never stops a probe."""
    try:
        return str(registry.for_model(row).capabilities.health_path)
    except Exception:  # noqa: BLE001
        logger.debug("watchdog: could not resolve backend health path for %s; /health", row.id)
        return "/health"


def _write(path: Path, text: str) -> None:
    path.write_text(text, errors="replace")


def _capture_command(path: Path, argv: list[str]) -> None:
    out = subprocess.run(  # noqa: S603
        argv, capture_output=True, text=True, timeout=15, check=False
    )
    _write(path, out.stdout or out.stderr)


def _copy_tail(src: Path, dst: Path, max_bytes: int) -> None:
    """Copy at most the last ``max_bytes`` of ``src`` into ``dst``.

    The crash is at the end of the file, so the tail is the part anyone reads.
    Copying the whole log made /data occupancy scale with uptime rather than
    with a fixed retention count (see Settings.watchdog_crash_log_bytes).
    """
    size = src.stat().st_size
    with src.open("rb") as fh:
        if size > max_bytes:
            fh.seek(size - max_bytes)
        with dst.open("wb") as out:
            if size > max_bytes:
                out.write(b"[truncated: copied the last %d of %d bytes]\n" % (max_bytes, size))
            shutil.copyfileobj(fh, out)


def capture_evidence(settings, model_id: str, *, report: dict) -> Path | None:
    """Write the crash scene to disk BEFORE recovery destroys it.

    Every step is individually guarded: evidence collection must never prevent a
    restart. A missing artefact is logged, not raised.
    """
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    crash_dir = settings.crashes_dir / model_id / stamp
    try:
        crash_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        logger.exception("watchdog: cannot create crash dir for %s", model_id)
        return None

    for name, fn in (
        # The live log is reused by the next load, so the crash tail would
        # otherwise be buried under a fresh startup.
        (
            "engine.log",
            lambda: _copy_tail(
                settings.logs_dir / f"{model_id}.log",
                crash_dir / "engine.log",
                settings.watchdog_crash_log_bytes,
            ),
        ),
        # Shows whether the wrapper outlived the engine — the signature failure.
        (
            "processes.txt",
            lambda: _capture_command(
                crash_dir / "processes.txt", ["ps", "-eo", "pid,ppid,stat,etime,rss,args"]
            ),
        ),
        (
            "meminfo.txt",
            lambda: _write(
                crash_dir / "meminfo.txt",
                Path("/proc/meminfo").read_text()
                # Node-wide and NOT namespaced: settles OOM questions with no node
                # access. It read 0 across all four deaths, refuting the OOM theory.
                + "\n--- /proc/vmstat oom ---\n"
                + "\n".join(
                    ln for ln in Path("/proc/vmstat").read_text().splitlines() if "oom" in ln
                ),
            ),
        ),
        ("gpu.txt", lambda: _capture_command(crash_dir / "gpu.txt", ["nvidia-smi"])),
    ):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 — best effort, never fatal
            logger.warning("watchdog: could not capture %s: %s", name, exc)

    try:
        _write(crash_dir / "report.json", json.dumps(report, indent=2, default=str))
    except Exception:  # noqa: BLE001
        logger.exception("watchdog: could not write report.json")
    return crash_dir


def prune_crash_dirs(settings, model_id: str) -> None:
    """Keep only the newest N crash dirs so a crash loop cannot fill the volume."""
    root = settings.crashes_dir / model_id
    try:
        dirs = sorted((d for d in root.iterdir() if d.is_dir()), key=lambda d: d.name)
    except OSError:
        return
    for stale in dirs[: max(0, len(dirs) - settings.watchdog_crash_keep)]:
        try:
            shutil.rmtree(stale)
        except OSError:
            logger.warning("watchdog: could not prune %s", stale)


def _restart_superseded(
    sup: LmwSupervisor, model_id: str, generation_at_start: int, spawned_generation: int | None
) -> bool:
    """#278 — True when a newer load has since owned ``model_id`` so this
    restart's terminal status write must be dropped, not applied.

    A restart that fails (or is force-unloaded) must never write 'failed' over a
    load it did not start. Two shapes of "lost the race":

    * The spawn actually ran and bumped the generation (``spawned_generation``
      is set by start_engine's on_spawn). Then we own that generation and a
      mismatch against get_generation() means someone loaded again on top of us.
    * The spawn never completed (it raised before spawning, or was cancelled
      mid-flight). Then ``spawned_generation`` is None and we fall back to the
      start-from generation: it moved, OR an engine we did not spawn is running.
    """
    if spawned_generation is not None:
        return sup.get_generation(model_id) != spawned_generation
    return sup.get_generation(model_id) != generation_at_start or sup.is_running(model_id)


async def _reap_in_lmw(model_id: str, doomed_pids: list[int | None]) -> None:
    """The restart's orphan reap: one call to ``lmw``'s ``reap-orphans`` with the
    pids sampled before the force-unload. lmw logs what it kills and declines;
    the "VRAM still held" line is logged here from its answer. lmw unavailable:
    proceed as with no GPU apps, with one warning."""
    from app.system import lmw_internal  # noqa: PLC0415

    try:
        answer = await lmw_internal.reap_orphans(model_id, doomed_pids)
    except lmw_internal.Unavailable as e:
        logger.warning(
            "watchdog: lmw could not reap orphaned GPU processes of %s (%s); reloading anyway",
            model_id,
            e.reason,
        )
        return
    if answer.killed and not answer.released:
        logger.error("watchdog: VRAM still held after killing %s; reloading anyway", answer.killed)


async def _charge_in_lmw(settings: Any, model_id: str, max_restarts: int) -> bool | None:
    """Charge one restart to the model's crash-loop budget in ``lmw``. ``None`` when
    lmw cannot answer: the caller skips the model this pass (no evidence, no restart,
    no write: an unreachable lmw must never look like an exhausted budget)."""
    from app.system import lmw_internal  # noqa: PLC0415

    try:
        return await lmw_internal.charge_restart_budget(
            model_id, max_restarts, settings.watchdog_restart_window_s
        )
    except lmw_internal.Unavailable:
        return None


async def _retain_in_lmw(model_ids: list[str]) -> None:
    """Tell lmw which models still have a loaded row; it drops every other streak.
    lmw unavailable: ignored (the next pass retains again)."""
    from app.system import lmw_internal  # noqa: PLC0415

    try:
        await lmw_internal.retain_watch(model_ids)
    except lmw_internal.Unavailable:
        pass


async def _health_watch_in_lmw(row: Any, threshold: int) -> lmw_internal.HealthWatch | None:
    """lmw's probe and streak for ``row``; ``None`` when lmw cannot answer (the model
    is skipped this pass: an unreachable lmw is not a dead engine)."""
    from app.system import lmw_internal  # noqa: PLC0415

    try:
        return await lmw_internal.health_watch(row.id, engine_health_path(row), threshold)
    except lmw_internal.Unavailable:
        return None


async def _restart(
    settings: Settings,
    app_state: Any,
    model_id: str,
    overrides: dict[str, Any] | None,
    *,
    recheck: Callable[[Any], bool] | None = None,
) -> str:
    """Claim the model, then force-unload the corpse and reload through the
    shared load path.

    The claim (#278 slice 1) is what stops this from unloading an operator's
    in-flight /load (or a sibling restart): it is taken before ANY engine or
    row touch, and a refused claim returns without doing either. ``recheck``,
    when the caller passes one, re-runs the caller's restart predicate against
    a FRESH row read after the claim, so a trigger snapshot that has gone stale
    (an operator force-unload rewrote the row under us) cannot drive a respawn
    that is no longer warranted. ``None`` — the default, used by the stress
    harness — skips the re-read and acts on the row as it was when the caller
    saw it.
    """
    sup = app_state.supervisor
    held = sup.claim(model_id, "watchdog")
    if held is not None:
        logger.warning("watchdog: restart of %s skipped — %s in flight", model_id, held)
        return f"skipped: {held} in flight"
    try:
        if recheck is not None:
            async with open_db(settings.db_path) as db:
                fresh = await ModelRepo(db).get(model_id)
            if fresh is None:
                return "model row vanished"
            if not recheck(fresh):
                logger.info(
                    "watchdog: restart of %s skipped — the row no longer needs it",
                    model_id,
                )
                return "skipped: row changed"
        # Sampled BEFORE the unload: this pid is the session id of the very
        # workers the reaper has to find (#218), and ``unload`` pops the handle
        # in a ``finally``, after which it is unrecoverable. lmw's engine table
        # holds the earlier wrappers of a double spawn (#278 slice 3).
        doomed_pids = [sup.get_pid(model_id)]
        # force=True is the step a plain reload misses: the stale wrapper still
        # holds its port and GPU claims, so a fresh spawn would fail on both.
        await sup.unload(model_id, force=True)

        # force-unload kills only the wrapper the driver spawned; the TP workers
        # are its grandchildren and survive, still holding all the VRAM.
        await _reap_in_lmw(model_id, doomed_pids)

        async with open_db(settings.db_path) as db:
            model = await ModelRepo(db).get(model_id)
        if model is None:
            return "model row vanished"

        # Imported here: routes_api imports heavy siblings, and a module-level
        # import would make the runtime package depend on the API package.
        from app.models.routes_api import start_engine  # noqa: PLC0415

        # The load ROUTE marks the row 'loading' before calling start_engine;
        # this path must do the same or the row reads 'loaded' for the whole
        # reload and lies to the UI. Deliberately here and not inside
        # start_engine: an extra write at the top of the shared path serializes
        # against SQLite's 30s busy_timeout and can delay every engine spawn.
        # Captured BEFORE the 'loading' write below, which clears prior_status
        # by design (see ModelRepo.update_status). Without this the failure
        # path cannot put the flag back and the row loses its only claim to a
        # retry.
        was = model.prior_status or "loaded"

        async with open_db(settings.db_path) as db:
            await ModelRepo(db).update_status(model_id, "loading")
            # ...and put it straight back, so the flag is true for the WHOLE
            # restore attempt rather than only at its edges (#236). While this
            # await runs the row reads 'loading' with no prior_status, which is
            # indistinguishable from an operator's first-ever load of a model —
            # and boot reconciliation now demotes THAT to 'pulled' rather than
            # retrying it forever. Keeping the flag lit is what lets a warden
            # restart mid-restore still restore, instead of quietly leaving a
            # model that was serving parked at 'pulled'.
            await ModelRepo(db).set_prior_status(model_id, was)

        port = app_state.port_allocator.allocate()
        # #278 — run the respawn as a REGISTERED load runner, exactly as the
        # load route does, so an operator's force-unload cancels it the way it
        # cancels a manual load instead of leaving it to run its health timeout
        # against an engine the unload already tore down. The generation it
        # started from (read before the spawn) and the one it actually spawned
        # as (reported by start_engine's on_spawn) let us tell "this attempt
        # lost the race to a newer load" apart from "this attempt genuinely
        # failed", so a restart never writes 'failed' over a load it did not
        # start.
        generation_at_start = sup.get_generation(model_id)
        spawned_generation: list[int | None] = [None]

        def _on_spawn(gen: int) -> None:
            spawned_generation[0] = gen

        load_task = asyncio.create_task(
            start_engine(
                settings,
                sup,
                app_state.port_allocator,
                model,
                port,
                overrides,
                on_spawn=_on_spawn,
            )
        )
        sup.register_load_runner(model_id, load_task)
        try:
            await load_task
        except asyncio.CancelledError:
            # Two very different cancellations reach here. If our spawn task
            # was cancelled (an operator force-unloaded the model) while
            # _restart ITSELF is not being torn down, the model is now owned by
            # someone else: write no terminal status, just report that we were
            # superseded. If _restart itself is being cancelled (a warden
            # shutdown), that cancellation must keep propagating — swallowing
            # it would escape into the callers' `except Exception` and kill the
            # watchdog loop.
            current = asyncio.current_task()
            if load_task.cancelled() and current is not None and current.cancelling() == 0:
                logger.warning(
                    "watchdog: restart of %s superseded by a newer load; not writing state",
                    model_id,
                )
                app_state.port_allocator.release(port)
                return "superseded"
            if not load_task.done():
                load_task.cancel()
            raise
        except Exception as exc:  # noqa: BLE001 — re-raised after repairing state
            if _restart_superseded(sup, model_id, generation_at_start, spawned_generation[0]):
                # A newer load owns model_id by the time our spawn errors: it
                # moved the generation (or left an engine we did not spawn
                # running). A 'failed' write here would clobber its row with
                # this superseded attempt's stale result, so drop it — and the
                # flag restore with it, since that belongs to the failure path
                # we are abandoning.
                logger.warning(
                    "watchdog: restart of %s superseded by a newer load (%s); not writing state",
                    model_id,
                    exc,
                )
                app_state.port_allocator.release(port)
                return "superseded"
            # A spawn that fails here would otherwise strand the row in
            # 'loading' FOREVER: nothing resets it, on_exit never fires (no
            # process was ever supervised long enough to exit), and no recovery
            # path inspects 'loading'. Prod sat dead 11.5h in exactly this
            # state on 2026-08-18 -- the sweep restarted a crashed engine, the
            # respawn produced no engine log at all, and the row was still
            # 'loading' when the pod restarted hours later.
            #
            # Put it back to 'failed' and restore the restart flag, so the next
            # sweep retries it under the crash-loop budget rather than the row
            # silently leaving the recoverable set.
            async with open_db(settings.db_path) as db:
                await ModelRepo(db).update_status(
                    model_id, "failed", last_error=f"restart failed to spawn: {exc}"
                )
                await ModelRepo(db).set_prior_status(model_id, was)
            app_state.port_allocator.release(port)
            raise

        async with open_db(settings.db_path) as db:
            row = await ModelRepo(db).get(model_id)
        return row.status if row else "unknown"
    finally:
        # The claim is ours from the top of this function, however it ended —
        # success, a refused row, a superseded spawn, or a warden shutdown.
        sup.release_claim(model_id, "watchdog")


def wants_restart(row, leases=None) -> bool:
    """True when a row is a crashed engine that WAS serving, so restart it.

    One predicate, deliberately, for both ways a serving engine can end up
    dead: the warden restarted underneath it (boot reconciliation sets
    prior_status), or the engine died while the warden kept running
    (``on_exit`` sets it). Those used to be handled by different mechanisms
    and only the first one worked.

    This reads ``prior_status``, NOT ``last_error``. The old code compared
    last_error against an exact sentence, so any diagnosis written on the
    crash path displaced the sentinel and silently disabled recovery -- the
    2026-08-18 outage, where the model sat dead for 1h43m advertising a
    completely unrelated "requires trust_remote_code" message.

    ``loading`` counts too, and that is safe for a non-obvious reason: the
    ONLY writer of ``prior_status='loading'`` is boot reconciliation, i.e.
    "the warden restarted while this model was mid-load". ``on_exit`` sets
    ``prior_status`` exclusively for rows that were ``loaded``, so a model
    that failed on its own merits during a user-initiated load never gets the
    flag and is never retried here. Bad configs still stay down for a human.

    Without ``loading``, a model interrupted while it was being auto-restarted
    became permanently unrecoverable -- which is exactly how prod stayed dead
    for 11.5 hours on 2026-08-18/19: the engine crashed, the sweep restarted
    it, the respawn stalled in ``loading``, the pod later restarted, and the
    row was then ineligible forever.

    ``pulling`` and ``unloading`` are deliberately excluded: a half-finished
    pull is not a serving model, and an unload is an operator's stated intent.

    ``leases`` is the stress-test registry (``app/stress/lease.py``), optional
    so every existing caller is unaffected. A model under an unexpired stress
    lease is skipped: its run crashed the engine on purpose, is already probing
    far more tightly than this loop's ~90s detection latency, and will restart
    it itself. Without this, the sweep and the runner both call ``_restart``,
    which force-unloads unconditionally, and whichever loses the race destroys
    the other's freshly loaded engine -- while both charge the restart budget
    that leaves the model dead after three.

    The check belongs HERE rather than in ``check_once`` because this predicate
    is what both recovery paths consult. ``check_once`` only ever sees rows
    whose status is ``loaded``, and a crash sets ``failed`` first, so guarding
    it would guard the path that does not fire.
    """
    if leases is not None and leases.is_held(row.id):
        return False
    return row.status == "failed" and (row.prior_status or "") in (
        "loaded",
        "loading",
    )


async def restore_after_warden_restart(settings, app_state) -> list[str]:
    """Reload models that were serving when the warden itself went down.

    The engine is a child of the warden process, so a warden restart takes the
    engine with it and boot reconciliation marks the row `failed`. Nothing then
    brings it back: observed 2026-08-17, when a routine redeploy left the model
    unloaded and every request 404'd until a human loaded it by hand.

    Only rows marked as having been *loaded* are restored. A model that was
    mid-pull, or that a human deliberately unloaded, is left alone.

    Note (#218): a restart also wipes the wrapper-pid ledger, so any VRAM still
    held by the PREVIOUS generation's workers cannot be attributed to us and is
    therefore not reaped here — the reload may fail on free memory and say so.
    That is the intended trade: a fresh warden has no way to tell its own
    predecessor's orphans from another tenant's engine, and guessing means
    killing strangers.
    """
    async with open_db(settings.db_path) as db:
        rows = await ModelRepo(db).list_all()
    leases = getattr(app_state, "stress_leases", None)
    candidates = [r for r in rows if wants_restart(r, leases=leases)]
    restored = []
    for row in candidates:
        logger.warning("watchdog: %s was loaded before the warden restarted — restoring", row.id)
        try:
            outcome = await _restart(
                settings,
                app_state,
                row.id,
                None,
                # The candidate list is a snapshot; re-veto against the fresh
                # row so a row that moved under us is not restarted.
                recheck=lambda r: wants_restart(r, leases=leases),
            )
            restored.append(f"{row.id}:{outcome}")
        except Exception:  # noqa: BLE001 — one bad model must not block the others
            logger.exception("watchdog: could not restore %s", row.id)
    return restored


async def restart_crashed_models(settings, app_state) -> list[str]:
    """Restart engines that died while the warden stayed up.

    ``check_once`` only probes rows the DB believes are ``loaded``. When the
    engine's own wrapper exits, the supervisor's exit watcher gets there
    first and flips the row to ``failed`` -- at which point the health-probe
    loop stops looking at it forever and NOTHING restarts it. That is the gap
    that kept prod down twice on 2026-08-18 (09:15 and 13:11), both times
    until a human noticed.

    Charges the SAME crash-loop budget (in ``lmw``) as the probe path on purpose:
    a model flapping between the two paths must still hit one combined ceiling
    rather than getting a fresh allowance from each.

    Evidence is captured BEFORE the restart, because the restart overwrites
    the live engine log with a fresh startup. The probe path already did this;
    the exit path did not, which is why /data/crashes was empty after a real
    crash.
    """
    async with open_db(settings.db_path) as db:
        rows = await ModelRepo(db).list_all()
    out = []
    leases = getattr(app_state, "stress_leases", None)
    for row in (r for r in rows if wants_restart(r, leases=leases)):
        # The crash-loop budget lives in lmw; max_restarts is the loop's live value.
        cfg = getattr(app_state, "watchdog_cfg", None) or {}
        max_restarts = cfg.get("max_restarts", settings.watchdog_max_restarts)
        allowed = await _charge_in_lmw(settings, row.id, max_restarts)
        if allowed is None:
            continue  # lmw unavailable: not an exhausted budget; try next tick
        if not allowed:
            logger.error("watchdog: %s exceeded the restart budget — leaving it failed", row.id)
            # Drop the flag so the sweep stops retrying it every tick and the
            # row settles into a state an operator has to look at.
            async with open_db(settings.db_path) as db:
                await ModelRepo(db).set_prior_status(row.id, None)
            out.append(f"{row.id}:budget-exhausted")
            continue
        logger.warning("watchdog: %s died while serving — restarting", row.id)
        capture_evidence(
            settings,
            row.id,
            report={
                "model_id": row.id,
                "detected_by": "exit-path sweep",
                "last_error": row.last_error,
                "prior_status": row.prior_status,
            },
        )
        prune_crash_dirs(settings, row.id)
        try:
            outcome = await _restart(
                settings,
                app_state,
                row.id,
                None,
                # The candidate list is a snapshot; re-veto against the fresh
                # row so a row that moved under us is not restarted.
                recheck=lambda r: wants_restart(r, leases=leases),
            )
            out.append(f"{row.id}:{outcome}")
        except Exception:  # noqa: BLE001 — one bad model must not block the others
            logger.exception("watchdog: could not restart %s", row.id)
    return out


async def check_once(settings, app_state, cfg: dict | None = None) -> None:
    """One watchdog pass over every model the DB believes is loaded."""
    cfg = cfg or {
        "failure_threshold": settings.watchdog_failure_threshold,
        "max_restarts": settings.watchdog_max_restarts,
    }
    threshold = cfg["failure_threshold"]
    sup = app_state.supervisor
    async with open_db(settings.db_path) as db:
        rows = await ModelRepo(db).list_all()

    # 'loading' is deliberately skipped: the load path owns that window and has
    # its own timeout. Probing it would restart a model that is merely slow.
    loaded = [r for r in rows if r.status == "loaded"]
    await _retain_in_lmw([r.id for r in loaded])

    leases = getattr(app_state, "stress_leases", None)
    for row in loaded:
        # A stress run deliberately provokes exactly what this loop hunts: an
        # engine that stops answering. THIS is the path that fires for it --
        # the row still reads 'loaded' because nothing set it 'failed', so
        # wants_restart (which both recovery paths consult) is never reached
        # here and its lease guard never applies. Without this check the run
        # and the watchdog both call _restart, which force-unloads
        # unconditionally, and whichever loses the race destroys the other's
        # engine while charging a restart budget that leaves the model dead
        # after three.
        if leases is not None and leases.is_held(row.id):
            continue
        # lmw probes, keeps the streak and answers; the lines stay Python's.
        watch = await _health_watch_in_lmw(row, threshold)
        if watch is None or not watch.probed:
            continue  # lmw unavailable, or no entry for the model: nothing to probe
        if watch.healthy:
            if watch.recovered:
                logger.info("watchdog: %s recovered on its own", row.id)
            continue
        fails, detail = watch.fails, watch.detail
        due = watch.due
        logger.warning(
            "watchdog: %s health probe failed (%d/%d): %s",
            row.id,
            fails,
            threshold,
            detail,
        )
        if not due:
            continue

        handle = sup._handles.get(row.id)  # noqa: SLF001 — exit code is the evidence
        overrides = sup.get_overrides(row.id)  # preserves an auto-capped context
        report = {
            "model_id": row.id,
            "served_model_name": row.served_model_name,
            "detected_at": datetime.now(UTC).isoformat(),
            "consecutive_failures": fails,
            # If a dead engine ever answers 200 here, this field is the proof that
            # /health is too weak a probe and it must escalate to a generation.
            "health_probe": detail,
            # Negative => killed by that signal. This is the discriminator between
            # an external kill and a native crash, and it is exactly what was
            # missing when the root cause could not be determined.
            "wrapper_returncode": getattr(handle, "returncode", None),
            "wrapper_pid": sup.get_pid(row.id),
            "config": {
                "hf_repo": row.hf_repo,
                "gpu_indices": row.gpu_indices,
                "tensor_parallel_size": row.tensor_parallel_size,
                "max_model_len": row.max_model_len,
                "gpu_memory_utilization": row.gpu_memory_utilization,
                "extra_args": row.extra_args,
            },
            "effective_overrides": overrides,
        }

        allowed = await _charge_in_lmw(settings, row.id, cfg["max_restarts"])
        if allowed is None:
            # lmw already reset the streak when it answered `due`, so the next restart
            # attempt comes only after another `failure_threshold` failed probes.
            continue  # lmw unavailable: skip this pass, no evidence and no write
        if not allowed:
            report["restart"] = "refused: crash-loop guard"
            capture_evidence(settings, row.id, report=report)
            prune_crash_dirs(settings, row.id)
            msg = (
                f"engine died {cfg['max_restarts']}+ times within "
                f"{settings.watchdog_restart_window_s:.0f}s — automatic restart "
                f"disabled; see {settings.crashes_dir / row.id}"
            )
            logger.error("watchdog: %s", msg)
            async with open_db(settings.db_path) as db:
                await ModelRepo(db).update_status(row.id, "failed", last_error=msg)
            continue

        # Evidence BEFORE recovery — the restart destroys the scene.
        crash_dir = capture_evidence(settings, row.id, report=report)
        logger.error(
            "watchdog: %s engine is dead (%s); evidence in %s — restarting",
            row.id,
            detail,
            crash_dir,
        )
        try:
            outcome = await _restart(
                settings,
                app_state,
                row.id,
                overrides,
                # The trigger was 'this loaded row is not answering'; if the
                # row is no longer 'loaded' the respawn is no longer owed.
                recheck=lambda r: r.status == "loaded",
            )
        except Exception as exc:  # noqa: BLE001 — a failed restart must not kill the loop
            logger.exception("watchdog: restart of %s failed", row.id)
            outcome = f"restart raised: {type(exc).__name__}: {exc}"
        report["restart"] = outcome
        if crash_dir is not None:
            try:
                (crash_dir / "report.json").write_text(json.dumps(report, indent=2, default=str))
            except OSError:
                logger.warning("watchdog: could not update report.json")
        prune_crash_dirs(settings, row.id)
        logger.warning("watchdog: %s restart finished with status=%s", row.id, outcome)


async def run_watchdog_forever(settings, app_state) -> None:
    cfg = await live_config(settings)
    logger.info(
        "engine watchdog started (every %ss, %s consecutive failures to act, restore-on-boot=%s)",
        cfg["interval_s"],
        cfg["failure_threshold"],
        cfg["restore_on_boot"],
    )
    # Published for /readyz (#342): a failed row waiting for a restore reads
    # "loading" only while something will actually restore it.
    app_state.watchdog_cfg = cfg
    if cfg["restore_on_boot"]:
        try:
            restored = await restore_after_warden_restart(settings, app_state)
            if restored:
                logger.warning("watchdog: restored after warden restart: %s", restored)
        except Exception:
            logger.exception("watchdog: post-restart restore failed; continuing")
    app_state.watchdog_boot_restore_done = True
    while True:
        try:
            cfg = await live_config(settings)
            app_state.watchdog_cfg = cfg
            # lmw sweeps the engine logs on its own tick.
            if cfg["enabled"]:
                await check_once(settings, app_state, cfg)
                # Runs AFTER check_once so a model the probe path just gave up
                # on is picked up on the next tick rather than restarted twice
                # in the same pass. Covers the engines that died with their
                # wrapper, which check_once can never see (it only looks at
                # rows the DB believes are 'loaded').
                swept = await restart_crashed_models(settings, app_state)
                if swept:
                    logger.warning("watchdog: restarted crashed engines: %s", swept)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("watchdog iteration failed; continuing")
        await asyncio.sleep(cfg["interval_s"])
