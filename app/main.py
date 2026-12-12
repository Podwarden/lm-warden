import asyncio
import dataclasses
import logging
import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.auth.csrf import csrf_check, ensure_csrf_id
from app.config import load_settings
from app.db.database import open_db
from app.db.migrations import apply_migrations, verify_migrations
from app.db.repos.models import ModelRepo
from app.db.repos.runtime import RuntimeRepo
from app.db.repos.stress_runs import StressRunRepo
from app.runtime.backends.vllm.env import warn_if_shm_undersized
from app.runtime.boot_reconcile import (
    reconcile_legacy_data_parallel_rows,
    reconcile_legacy_template_parallel_flags,
    reconcile_poisoned_extra_fields,
    reconcile_stranded_models,
)
from app.runtime.engine.lmw_driver import LmwDockerDriver, LmwSubprocessDriver
from app.runtime.lmw_supervisor import (
    LmwPortAllocator,
    LmwSupervisor,
    configure_admission,
)


def _warn_if_engine_spawn_set() -> None:
    """``VW_ENGINE_SPAWN`` selected who starts the engines while the Python engine
    path existed. It is gone: ``lmw`` starts them, whatever the value."""
    value = os.environ.get("VW_ENGINE_SPAWN", "")
    if value:
        logging.getLogger(__name__).warning(
            "VW_ENGINE_SPAWN=%r is ignored: lmw starts the engines "
            "(the Python engine path was removed)",
            value,
        )


async def _build_supervisor(
    settings: Any, *, profile: str, kv_store: Any
) -> tuple[LmwPortAllocator, LmwSupervisor]:
    """The port allocator and the supervisor: the state, the port pool and the load
    admission live in ``lmw`` (``LmwPortAllocator``, ``LmwSupervisor``), after
    ``lmw`` is told how to admit loads. Without ``lmw`` (``LMW_INTERNAL_URL`` not
    set) they are the same objects, and every call to ``lmw`` fails as
    ``Unavailable``. ``lmw`` keeps the wrapper ledger and reaps orphans itself."""
    driver = _build_engine_driver(settings)
    lmw_ports = LmwPortAllocator()
    admission = await configure_admission(profile)
    return lmw_ports, LmwSupervisor(
        settings,
        ports=lmw_ports,
        driver=driver,
        kv_store=kv_store,
        admission_kind=admission.kind,
        admission_pending=None if admission.configured else admission.body,
        budget_bytes=admission.body.get("budget_bytes"),
    )


def _build_engine_driver(settings: Any) -> LmwSubprocessDriver | LmwDockerDriver:
    """Pick the engine driver from settings (#160). Default is the
    in-container subprocess driver. The docker driver is opt-in and, until
    image-channel resolution lands in P2 (#161), requires an explicit
    VLLM_ENGINE_IMAGE so it never guesses an image."""
    from pathlib import Path

    log_dir = str(Path(settings.data_dir) / "logs")
    if settings.engine_driver == "docker":
        from app.runtime.engine.lmw_driver import HFCACHE_MOUNT

        # #265 — the engine container is given the model-cache volume and
        # nothing else; the warden's data volume (SQLite DB + jwt_secret) is no
        # longer mounted into it. The cache volume lands at a FIXED path, so a
        # deployment that moved VW_HF_CACHE_DIR elsewhere hands the engine an
        # HF_HUB_CACHE that nothing is mounted at: it would re-download every
        # model into the container's writable layer. Say so while the operator
        # is still reading the startup log rather than after the first 40 GB.
        # This is a warning, not a refusal — the warden serves fine, and a
        # deployment whose cache path merely differs by a symlink should not be
        # taken down by a string comparison.
        if str(settings.hf_cache_dir) != HFCACHE_MOUNT:
            logging.getLogger(__name__).warning(
                "VW_HF_CACHE_DIR is %s, but the docker engine driver mounts the "
                "model-cache volume at %s inside the engine container. The "
                "engine's HF_HUB_CACHE will point at a path with no volume "
                "behind it and every model will be re-downloaded into the "
                "container's writable layer. Move the cache back to %s, or use "
                "the local engine driver.",
                settings.hf_cache_dir,
                HFCACHE_MOUNT,
                HFCACHE_MOUNT,
            )

        image = os.environ.get("VLLM_ENGINE_IMAGE")
        if not image:
            raise RuntimeError(
                "VW_ENGINE_DRIVER=docker requires VLLM_ENGINE_IMAGE to be set "
                "(the engine container image). Channel-based image resolution "
                "lands in P2/#161; until then the image must be explicit."
            )
        # Pass the same per-model logs dir the subprocess driver uses so the
        # docker driver mirrors the engine container's stdout+stderr into
        # <data_dir>/logs/<model_id>.log — the only place routes_logs.py reads
        # from. Without it the UI Live-logs panel is stale/empty under the
        # docker driver. (#177 follow-up)
        # lmw runs the engine containers over the Docker socket itself, so
        # this path never imports the docker SDK.
        return LmwDockerDriver(image=image, log_dir=log_dir)
    return LmwSubprocessDriver(log_dir=log_dir, log_max_bytes=settings.engine_log_max_bytes)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Metal design s2 — the VW_PARENT_PID belt. Parsed BEFORE any background
    # task starts: an unset var means no watcher (Linux stays byte-identical),
    # and a malformed value must fail boot loud — a silently disabled belt is
    # the orphan hazard it exists to prevent.
    from app.runtime.parent_watch import parse_parent_pid

    parent_pid = parse_parent_pid(os.environ)
    # What Prompt Lens may do with request text (LMW_LENS_POLICY, set by lmw), parsed here for
    # the same reason: a value it does not understand stops start-up before any task starts.
    # It never falls back to storing text. Applied in the Prompt Lens block below.
    from app.lens import text_policy

    lens_policy = text_policy.from_env()

    settings = load_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.logs_dir.mkdir(parents=True, exist_ok=True)
    settings.hf_cache_dir.mkdir(parents=True, exist_ok=True)
    app.state.settings = settings

    # Behind lmw: read the installed engine modules (template-launched ones become
    # backends). Never fatal: if lmw does not answer there are no template modules, and
    # the built-in engines carry on.
    from app.runtime.backends import registry as _backend_registry

    await asyncio.to_thread(_backend_registry.refresh_modules)

    from app.auth.jwt_secret import load_jwt_secret

    app.state.jwt_secret = load_jwt_secret(settings.db_path)

    from app.kvsig_layer.keys import load_or_create_network_key

    app.state.kvsig_key = load_or_create_network_key(settings.db_path)

    from app.kvsig_layer.lineage import Lineage

    # In-process session lineage (ids and digests only), like PrefixMemory.
    app.state.kvsig_lineage = Lineage()

    from app.lens.heads import RecentHeads
    from app.lens.hot import ParentHeads

    # Prompt Lens layer 1 (lens spec 4.6): each key's recent heads, and the head
    # each recent request was sent with. Ids and keyed digests only, bounded.
    app.state.lens_heads = RecentHeads()
    app.state.lens_parents = ParentHeads()

    from app.auth.stream_registry import StreamRegistry

    app.state.stream_registry = StreamRegistry()

    async with open_db(settings.db_path) as db:
        # Under lmw the Rust front door has already run the migrations (lmw/src/migrate.rs).
        if os.environ.get("VW_MIGRATIONS_BY_LMW") == "1":
            await verify_migrations(db)
        else:
            await apply_migrations(db)
        # Optional prompt shaping, install-wide (#363): the runtime setting, on when absent.
        # The settings PATCH keeps it current (app/settings/routes_api.py).
        from app.db.repos.settings import SettingsRepo
        from app.proxy.prompt_lens_switch import parse_stored

        app.state.prompt_shaping_on = (
            parse_stored(await SettingsRepo(db).get("prompt_shaping")) is not False
        )
        # The session and SSE-ticket lifetimes saved in Settings (warden-restart settings).
        from app.auth.session_settings import LIFETIME_KEYS, with_stored_lifetimes

        settings = with_stored_lifetimes(
            settings, await SettingsRepo(db).get_many(list(LIFETIME_KEYS))
        )
        app.state.settings = settings

    from app.auth.sse_tickets import TicketStore

    app.state.sse_tickets = TicketStore(
        secret=app.state.jwt_secret,
        ttl_seconds=settings.sse_ticket_ttl_seconds,
    )

    # lifecycle.bootstrap-admin: LM_BOOTSTRAP_ADMIN_* create the first admin,
    # else the wizard is locked by a one-time setup code. A half-set or weak
    # configuration raises here and the app does not start.
    from app.setup.bootstrap import prepare_first_run

    app.state.setup_lock = await prepare_first_run(settings.db_path, settings.data_dir, os.environ)

    # KV-cache tier daemon: runs only while some model has kv_store != "off".
    # Starts in the background so it never delays api startup.
    from app.runtime.kv_store import KvStoreSupervisor

    app.state.kv_store = KvStoreSupervisor(settings)
    # Every daemon generation, the first included, gets the eviction policy, the weights
    # and the full retired scope list (app/kv/policy_sync.py); a load waits for that.
    from app.kv import policy_sync

    app.state.kv_sync = policy_sync.PolicySync()
    app.state.kv_store.on_healthy(lambda _gen: policy_sync.request_sync(app.state))
    app.state.kv_store.sync_before_loads()
    await app.state.kv_store.start()

    # #210 — under the local-subprocess driver the vLLM engine inherits this
    # process's /dev/shm. On Kubernetes that is 64 MiB unless the pod spec asks
    # for more, which is far too little for tensor-parallel workers and shows
    # up as an uncatchable SIGBUS minutes into serving rather than as a startup
    # failure. Say so in the log while the operator is still reading it.
    warn_if_shm_undersized(settings.engine_driver)

    # Metal design s10: lmw's load admission is chosen once from the deployment
    # profile -- one model per GPU on linux, unified-memory bytes on apple.
    from app import platform_profile

    _warn_if_engine_spawn_set()
    app.state.port_allocator, app.state.supervisor = await _build_supervisor(
        app.state.settings,
        profile=platform_profile.PROFILE,
        kv_store=app.state.kv_store,
    )

    # #236 — a row left in a transient status ('loading'/'unloading'/'pulling')
    # by a warden that died mid-operation describes an in-process object that
    # no longer exists, and BOTH routes out of those statuses 409. Demote them
    # to something an operator can act on before anything else touches the
    # table.
    #
    # ORDER MATTERS TWICE:
    #   * after the supervisor exists, because "is this load real?" is
    #     answered by the supervisor holding a handle — at boot it never does,
    #     nothing has been spawned yet, but keying on the handle is what makes
    #     the function safe to reuse outside boot;
    #   * before mark_runtime_dead_on_startup, which would otherwise have
    #     already swept every transient row into 'failed' and left this with
    #     nothing to see.
    # Rows that were genuinely SERVING ('loaded', or a watchdog restore in
    # flight) are deliberately left to the call below, which records
    # prior_status so the watchdog restores them.
    # A pull the restart killed is started again further down, once
    # model_bg_tasks exists (lmwarden.com, 2026-11-04: a restart used to
    # strand it at "0 B" with nothing running).
    interrupted_pulls: list[str] = []
    await reconcile_stranded_models(
        settings, app.state.supervisor, on_interrupted_pull=interrupted_pulls.append
    )

    # #266 — a settings PATCH could, before tonight's fix, write an
    # extra_env/extra_args value POST /api/models would have refused (a
    # hard-locked key, or either column in a shape register never allowed).
    # Independent of the transient-status sweep above: the poisoning has
    # nothing to do with whether a process is or was live, so this checks
    # every row. Runs here — before the app accepts its first HTTP request —
    # so the log naming the affected model arrives before any load attempt
    # or models-list poll can hit the failure it explains. See the module
    # comment in app/runtime/boot_reconcile.py for why this strips rather
    # than only logs.
    await reconcile_poisoned_extra_fields(settings)
    # #286: promote a legacy --data-parallel-size flag in extra_args into the columns.
    await reconcile_legacy_data_parallel_rows(settings)
    # Same for saved user templates (they would otherwise 422 every register).
    await reconcile_legacy_template_parallel_flags(settings)

    async with open_db(settings.db_path) as db:
        await ModelRepo(db).mark_runtime_dead_on_startup()
        await RuntimeRepo(db).clear_all()
        # A stress run is an in-process asyncio task, so it dies with the
        # warden. A row left 'running' would block the cooldown forever AND
        # carry a search bracket that was never confirmed -- publishing its
        # lower bound would understate the limit at full confidence.
        #
        # Deliberately AFTER reconcile_stranded_models (#236): a run that died
        # mid-load leaves both a stress row and a model row stranded, and the
        # model is the one an operator will look at first.
        interrupted = await StressRunRepo(db).mark_interrupted_on_startup()
        if interrupted:
            logging.getLogger(__name__).warning(
                "stress: marked %d run(s) interrupted -- the warden restarted "
                "while they were in progress",
                interrupted,
            )

    # The watchdog stands down for a model under a live lease
    # (``watchdog.wants_restart`` reads ``app_state.stress_leases``), so this
    # must exist before ``run_watchdog_forever`` starts below. Cleared
    # explicitly rather than relying on the registry being fresh: leases are
    # in-memory precisely because nothing that outlives this process may hold
    # one, and boot is where that is asserted.
    from app.stress.lease import LeaseRegistry

    app.state.stress_leases = LeaseRegistry()
    app.state.stress_leases.clear_all()

    from app.proxy.tokenizers import TokenizerCache

    app.state.tokenizers = TokenizerCache(state=app.state)

    # S5 (#104) — STRICT priority scheduler. An in-process singleton because
    # the warden runs a single uvicorn worker per pod; if we ever scale
    # workers, swap for a Redis-backed implementation (see
    # app/proxy/scheduler.py module docstring).
    from app.proxy.scheduler import PriorityScheduler

    app.state.scheduler = PriorityScheduler()

    # #286 — per-rank in-flight counts + routing counters for data-parallel
    # models. In-process for the same single-worker reason as the scheduler.
    from app.proxy.dp_affinity import DpRoutingState

    app.state.dp_routing = DpRoutingState()
    from app.proxy.dp_affinity import PrefixMemory

    app.state.prefix_memory = PrefixMemory()
    from app.tiering.manager import CacheManager

    app.state.cache_manager = CacheManager()

    def _kv_daemon_client() -> object | None:
        sup = getattr(app.state, "kv_store", None)
        try:
            return sup.stats_client() if sup is not None else None  # its own connection
        except Exception:  # noqa: BLE001
            return None

    app.state.cache_manager.set_kv_client_source(_kv_daemon_client)
    from app.cache_obs.index import PrefixIndex

    # Content prefix index for cache observation (spec 2026-10-07 §2).
    app.state.cache_index = PrefixIndex()
    from app.stats.prefill_model import PrefillModelState

    app.state.prefill_model = PrefillModelState()
    from app.proxy.routes_dp import RankScrapeCache

    app.state.dp_rank_scrape_cache = RankScrapeCache()
    from app.cache_obs.block_size import BlockSizes

    # #301 -- the engine's KV block size per engine run, learned off-path.
    app.state.engine_block_sizes = BlockSizes()

    # #287 — Claude Code model router: in-process rule cache / breakers /
    # counters (single worker, like the two above) and the ONE shared httpx
    # client its passthrough leg uses. Long generations are legitimate, so only
    # connect is bounded; no redirects, no proxy env surprises.
    from app.router.passthrough import make_relay_client
    from app.router.state import RouterState

    app.state.router = RouterState()
    app.state.router_http = make_relay_client()

    # #279 stage 2 -- one pooled httpx client per engine run for the /v1 proxy.
    from app.proxy.upstream import UpstreamClients

    app.state.upstream_clients = UpstreamClients()

    # S8 (#117) — chat playground singletons. ``playground_store`` caches
    # the `vw-playground` bearer plaintext server-side (browser never sees
    # it). ``chat_active_requests`` is a counter the Playwright suite polls
    # to verify abort-cleanup. Both are process-local for the same reason
    # the scheduler is — single uvicorn worker.
    from app.chat.active_requests import ActiveRequestCounter
    from app.chat.playground_store import PlaygroundStore

    app.state.playground_store = PlaygroundStore()
    app.state.chat_active_requests = ActiveRequestCounter()

    # Prompt Lens (live prompt/output viewer) — in-memory broadcast hub. Always
    # instantiated (cheap); the proxy taps only publish while Prompt Lens is on
    # (app/proxy/prompt_lens_switch.py: the runtime setting, else the env), so
    # when off the hot path never touches it. Bounds are read once here from
    # settings.
    from app.proxy.prompt_lens import PromptLensHub
    from app.proxy.prompt_lens_kept import KeptCaptures
    from app.proxy.prompt_lens_sections import PromptLensSections

    # The Lens policy (parsed at the top). Under memory-only nothing writes request text to
    # disk: the kept-capture writer refuses every record, debug capture has no store (below)
    # and the content log is off.
    app.state.lens_policy = lens_policy
    if lens_policy.memory_only and app.state.settings.content_log_enabled:
        logging.getLogger(__name__).warning(text_policy.CONTENT_LOG_IGNORED)
        settings = dataclasses.replace(app.state.settings, content_log_enabled=False)
        app.state.settings = settings

    # Prompt Lens keep captures (G-R4): the writer in front of prompt_lens_kept.
    # Idle (one awaiting task) unless a key with keep_captures on finishes a
    # request while Prompt Lens is on.
    app.state.prompt_lens_kept = KeptCaptures(settings.db_path, enabled=not lens_policy.memory_only)
    # The memory window: under memory-only the hub, the media store and the sections forget
    # text the policy's window after it was published (sections: after request_end; a live
    # request keeps its start). None under stored: today's stores, nothing ages.
    lens_window = lens_policy.window_s if lens_policy.memory_only else None
    # The three take their own clock: none is passed, so all three read time.monotonic and
    # agree. A caller that injects a clock into one must inject the same into the others.
    # G9: the whole-section store beside the ring, fed by the hub.
    app.state.prompt_lens_sections = PromptLensSections(
        total_chars=settings.prompt_lens_section_chars,
        max_channel_chars=settings.prompt_lens_section_max_chars,
        ttl_s=settings.prompt_lens_section_ttl_s if lens_window is None else lens_window,
        on_kept=app.state.prompt_lens_kept.offer,
    )
    app.state.prompt_lens_hub = PromptLensHub(
        ring_events=settings.prompt_lens_ring_events,
        ring_chars=settings.prompt_lens_ring_chars,
        sections=app.state.prompt_lens_sections,
        max_age_s=lens_window,
    )

    # Prompt Lens media store (inline images) — out-of-band blob store so image
    # payloads never inflate the event ring. Always instantiated (cheap);
    # only written while Prompt Lens is on.
    from app.proxy.prompt_lens import PromptLensMediaStore

    app.state.prompt_lens_media = PromptLensMediaStore(
        store_chars=settings.prompt_lens_media_store_chars,
        max_item_chars=settings.prompt_lens_max_image_chars,
        max_age_s=lens_window,
    )
    # The runtime switch (Settings page) over the env value.
    from app.config import warn_removed_prompt_lens_env
    from app.proxy import prompt_lens_switch

    warn_removed_prompt_lens_env()

    await prompt_lens_switch.load(app)

    # Live request registry (feature/live-stats-dashboard, Plane B). In-process,
    # single-worker, lock-light — tracks every in-flight /v1 request with token
    # name + client IP + context tokens for GET /api/stats/requests. dev-2 hooks
    # register/deregister into app/proxy/routes.py::_forward (fail-open).
    from app.proxy.request_registry import RequestRegistry

    app.state.request_registry = RequestRegistry()
    from app.proxy.session_turns import SessionTurns

    app.state.session_turns = SessionTurns()

    # Requests that have COMPLETED. The registry holds only in-flight ones and
    # drops each in the streaming `finally`, taking its duration, TTFT and
    # finish reason with it. They go to SQLite (request_history) through a
    # queue: the proxy enqueues from `_deregister` and never touches the DB
    # on the slot-release path; the writer task below drains in batches. This
    # replaced an in-memory ring that kept 15 minutes and died with the
    # process -- see app/stats/request_history.py for why.
    from app.stats.request_history import RequestHistoryStore

    request_history = RequestHistoryStore(settings.db_path)
    app.state.request_history = request_history
    from app.auth.sessions import AuthSessions

    app.state.auth_sessions = AuthSessions(settings.db_path)
    await asyncio.to_thread(app.state.auth_sessions.load)
    from app.guard.routes_api import load_platform

    app.state.guard_platform = await load_platform(app.state)
    from app.proxy.capture import CaptureStore

    app.state.capture_store = (
        None
        if lens_policy.memory_only
        else CaptureStore(
            app.state.settings.capture_dir, max_bytes=app.state.settings.capture_max_bytes
        )
    )

    # #279 stage 3 -- request/usage counters and token last-used accumulate in
    # memory and are written once a second (and at shutdown, below).
    from app.proxy.ledger import Ledger

    app.state.ledger = Ledger(settings.db_path)

    from app.proxy.token_cache import TokenCache

    app.state.token_cache = TokenCache()

    # #293 -- the models table, so /v1 resolves a model without a DB read.
    from app.proxy.model_cache import ModelCache

    app.state.model_cache = ModelCache()

    # Admin-token audit trail (#258). Same shape and the same reason as the
    # history writer above: AdminAuditMiddleware enqueues a finished request
    # and never touches the database on the response path; the flusher below
    # drains the queue in batches, one transaction each, and flushes what is
    # queued when it is cancelled at shutdown.
    from app.auth.admin_audit import AdminAuditWriter

    admin_audit = AdminAuditWriter(settings.db_path)
    app.state.admin_audit = admin_audit

    from app.runtime.stats_pruner import run_pruner_forever
    from app.runtime.stats_sampler import run_sampler_forever
    from app.runtime.watchdog import run_watchdog_forever

    sampler_task = asyncio.create_task(run_sampler_forever(settings))
    pruner_task = asyncio.create_task(run_pruner_forever(settings))
    watchdog_task = asyncio.create_task(run_watchdog_forever(settings, app.state))
    history_task = asyncio.create_task(request_history.run_forever())
    ledger_task = asyncio.create_task(app.state.ledger.run_forever())
    from app.proxy.routes_dp import run_rank_scraper
    from app.stats import prefill_model as _prefill_model

    rank_scraper_task = asyncio.create_task(run_rank_scraper(app.state))
    from app.cache_obs.block_size import run_block_size_learner

    block_size_task = asyncio.create_task(run_block_size_learner(app.state))
    prefill_task = asyncio.create_task(
        _prefill_model.run_forever(app.state.prefill_model, settings.db_path)
    )
    audit_task = asyncio.create_task(admin_audit.run_forever())
    kept_task = asyncio.create_task(app.state.prompt_lens_kept.run_forever())
    # Under memory-only, a sweep forgets expired Lens text on an idle box too (publish and
    # read expire it otherwise). No task under stored.
    from app.proxy import prompt_lens as _prompt_lens

    lens_sweep_task: asyncio.Task[None] | None = None
    if lens_window is not None:
        lens_sweep_task = asyncio.create_task(
            _prompt_lens.run_sweeper(
                (
                    app.state.prompt_lens_hub,
                    app.state.prompt_lens_media,
                    app.state.prompt_lens_sections,
                ),
                _prompt_lens.sweep_interval_s(lens_window),
            ),
            name=_prompt_lens.SWEEP_TASK_NAME,
        )
    app.state.prompt_lens_sweep_task = lens_sweep_task
    from app.lens.scorer_job import ScorerJob

    lens_scorer_task = asyncio.create_task(ScorerJob(app.state).run_forever())
    # Daily update check (spec 2026-11-20). Decides per pass whether it is on.
    from app.updates.client import run_forever as run_update_check
    from app.updates.version import release_version

    update_task = asyncio.create_task(
        run_update_check(settings.db_path, app.state.ext.edition, release_version())
    )

    # Price catalogue (#347): seeds from the bundled snapshot at once, then refreshes
    # on the settings interval. Never blocks startup; a network failure keeps the table.
    from app.lens.price_store import run_forever as run_price_refresh

    price_task = asyncio.create_task(run_price_refresh(settings.db_path))

    # Metal design s2 — on the macOS launcher, a force-quit must not leave a
    # headless uvicorn behind: when VW_PARENT_PID is set, watch the launcher
    # and SIGTERM ourselves (the normal graceful shutdown) if it dies. Unset
    # (Linux) -> no task, byte-identical.
    parent_watch_task = None
    if parent_pid is not None:
        from app.runtime.parent_watch import watch_parent

        parent_watch_task = asyncio.create_task(watch_parent(parent_pid))

    # Chat2 (2026-08-23) — orphan/TTL/LRU collector for attachments (spec §3).
    # Same "log and keep going" shape as the other background loops above.
    from app.chat2.gc import run_gc_forever

    gc_task = asyncio.create_task(run_gc_forever(settings))
    app.state.chat2_gc_task = gc_task

    # CI audit A1 (#270) — the model routes' background runners (the pull,
    # start_engine and unload runners in app/models/routes_api.py) register
    # themselves here. A bare asyncio.create_task is only weakly referenced,
    # so without this set the finally below could not reach them.
    app.state.model_bg_tasks = set()
    if interrupted_pulls:
        from app.models.pull_task import run_pull

        for model_id in interrupted_pulls:
            task = asyncio.create_task(run_pull(model_id, settings))
            app.state.model_bg_tasks.add(task)
            task.add_done_callback(app.state.model_bg_tasks.discard)

    try:
        yield
    finally:
        # CI audit A1 (#270) — cancel + gather the model routes' background
        # runners BEFORE the DB-using loops stop. A shutdown mid-unload used
        # to abandon the runner: it outlived the app, kept polling (or
        # holding an open_db connection) after the loop closed — the "Event
        # loop is closed" flakes — and skipped the terminal row write and the
        # port release. Finished runners have already discarded themselves
        # via their done callback; the rest are cancelled and awaited here
        # so none of them outlives the lifespan.
        bg_tasks = list(app.state.model_bg_tasks)
        if bg_tasks:
            for task in bg_tasks:
                task.cancel()
            await asyncio.gather(*bg_tasks, return_exceptions=True)
        # Daemon goes with the api; engine connectors fail open without it.
        try:
            await app.state.kv_sync.aclose()
            await app.state.kv_store.stop()
        except Exception:  # noqa: BLE001 -- shutdown must proceed
            logging.getLogger(__name__).warning("shutdown: kv store stop failed", exc_info=True)
        _closers = [app.state.router_http.aclose, app.state.upstream_clients.aclose_all]
        if (_readiness := getattr(app.state, "readiness", None)) is not None:
            _closers.append(_readiness.aclose)  # /readyz's pooled engine-probe client
        for _closer in _closers:
            try:
                await _closer()
            except Exception:  # noqa: BLE001 -- one failed close must not skip the rest
                logging.getLogger(__name__).warning(
                    "shutdown: http client close failed", exc_info=True
                )
        # #279 stage 3 -- write what the ledger still holds while the DB is
        # usable, before the loops stop. The loop cancel below also makes one
        # last bounded (2 s) flush, for records that settle after this one.
        # Bounded (asyncio.timeout, not wait_for: see database.py on wait_for
        # swallowing a cancel): the ledger connection waits a held write lock
        # for its 2 s busy_timeout per attempt, and shutdown must not run past
        # the container's grace period.
        try:
            async with asyncio.timeout(5):
                await app.state.ledger.flush()
        except Exception:  # noqa: BLE001 -- shutdown must proceed (TimeoutError included)
            logging.getLogger(__name__).warning("ledger: final flush failed", exc_info=True)
        # Kept captures still queued are written while the DB is usable
        # (bounded), BEFORE the writer is cancelled, so the one it has in hand
        # is not lost (review M6).
        try:
            async with asyncio.timeout(5):
                await app.state.prompt_lens_kept.flush()
        except Exception:  # noqa: BLE001 -- shutdown must proceed (TimeoutError included)
            logging.getLogger(__name__).warning("prompt_lens: kept captures final flush failed")
        kept_task.cancel()
        price_task.cancel()
        lens_scorer_task.cancel()
        sampler_task.cancel()
        pruner_task.cancel()
        watchdog_task.cancel()
        gc_task.cancel()
        # The history writer flushes what is queued on cancellation, so a
        # request that finished a moment before shutdown is not lost. The
        # admin-audit flusher does the same for its rows (#258).
        history_task.cancel()
        ledger_task.cancel()
        prefill_task.cancel()
        rank_scraper_task.cancel()
        block_size_task.cancel()
        audit_task.cancel()
        update_task.cancel()
        # Metal design s2 — the parent watcher only ever SIGTERMs itself (the
        # normal graceful shutdown, which runs this finally), so on a clean
        # exit it is still polling and must be cancelled and awaited with the
        # other loops so it does not outlive the app.
        if parent_watch_task is not None:
            parent_watch_task.cancel()
        if lens_sweep_task is not None:
            lens_sweep_task.cancel()
        await asyncio.gather(
            sampler_task,
            pruner_task,
            watchdog_task,
            gc_task,
            history_task,
            ledger_task,
            prefill_task,
            rank_scraper_task,
            block_size_task,
            audit_task,
            update_task,
            kept_task,
            price_task,
            lens_scorer_task,
            *((parent_watch_task,) if parent_watch_task is not None else ()),
            *((lens_sweep_task,) if lens_sweep_task is not None else ()),
            return_exceptions=True,
        )

        # Chat2 detached turns — cancel still-running turn runners FIRST so
        # their CancelledError path persists an 'aborted' tail (shielded, so
        # this really waits for the persist) and releases the chat locks
        # while the loop is still alive. Runs before the _BACKGROUND grace
        # below because the runners live in that same set.
        live_turns = getattr(app.state, "chat2_live_turns", None)
        if live_turns is not None:
            await live_turns.shutdown()

        # Chat2 (2026-08-23) review finding — the turn endpoint's fire-and-forget
        # persistence tasks (app.chat2.routes_turn._BACKGROUND) are kept alive by
        # a strong ref specifically so they survive their originating request's
        # cancellation (see that module's docstring). Nothing else awaits them,
        # so without this the app can shut down mid-persist and drop an
        # assistant row/ledger entry. Give them a short grace period to finish
        # instead of hanging shutdown on them forever. Note `asyncio.wait_for`
        # DOES cancel what it is waiting on when the timeout fires: a task
        # still running after 5s is cancelled, not left alone — the warning
        # below is the record that a persist may have been cut short.
        from app.chat2.routes_turn import _BACKGROUND

        if _BACKGROUND:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*_BACKGROUND, return_exceptions=True),
                    timeout=5.0,
                )
            except TimeoutError:
                logging.getLogger(__name__).warning(
                    "chat2: %d background turn-persistence task(s) still running "
                    "at shutdown after 5s grace period",
                    len(_BACKGROUND),
                )


def build_app() -> FastAPI:
    # Extensions (the Enterprise and website packages) plug in through entry points;
    # core only ever sees the registry. Empty when none is installed.
    from app.ext import Registry
    from app.ext.loader import load_extensions

    reg = Registry()
    load_extensions(reg)

    # SSE tickets ride in the query string; keep them out of the access log.
    from app.auth.sse_tickets import install_access_log_redaction

    install_access_log_redaction()

    app = FastAPI(
        title="LM Warden",
        lifespan=lifespan,
        # No anonymous API map (spec 2026-09-19, decision 11). The document is
        # served at GET /api/openapi.json behind a session or an admin token
        # (app/openapi_spec.py); CI still builds it in-process via app.openapi().
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    app.state.ext = reg

    from app.editions import routes_api as editions_routes_api

    app.include_router(editions_routes_api.router)

    from app.setup import routes_api as setup_routes_api

    app.include_router(setup_routes_api.router)

    from app.models import routes_api as models_routes_api

    app.include_router(models_routes_api.router)

    # #286 — GET /api/models/{id}/dp-routing (replica routing + per-rank metrics).
    from app.proxy import routes_dp as proxy_routes_dp

    app.include_router(proxy_routes_dp.router)

    from app.models import routes_logs as models_routes_logs

    app.include_router(models_routes_logs.router)

    # Model stress test (docs/superpowers/specs/2026-09-03-model-stress-test-design.md).
    # Shares the /api/models prefix: POST /{id}/stress starts a run,
    # GET /{id}/capabilities returns the measured record. A signed-in
    # session or an admin token only -- a run deliberately crashes the
    # engine, so it is not reachable with a /v1 API token (see
    # app/stress/routes_api.py::require_operator).
    from app.stress import routes_api as stress_routes_api

    app.include_router(stress_routes_api.router)

    # #177: engine-version dropdown — GET /api/templates/engine-versions.
    # Backs the try-stack vLLM-version field with the published
    # vllm/vllm-openai semver tags (6h family-keyed cache over Docker Hub).
    from app.templates import routes_api as templates_routes_api

    app.include_router(templates_routes_api.router)

    from app.auth.routes import router as auth_router

    app.include_router(auth_router)

    from app.tokens import routes_api as tokens_routes_api

    app.include_router(tokens_routes_api.router)

    # The KV store's use per model and per key (spec 2026-11-21, Plan 2, section 6).
    from app.kv import routes_api as kv_routes_api

    app.include_router(kv_routes_api.router)

    # Claude Code model router control API (#287).
    from app.router import routes_api as router_routes_api

    app.include_router(router_routes_api.router)

    # Model aliases: a named, ordered list of target models plus optional
    # proxy-side settings, managed next to the Models page.
    from app.aliases import routes_api as aliases_routes_api

    app.include_router(aliases_routes_api.router)

    # Connect a client: GET /api/connect/clients, the per-tool setup recipes
    # (docs/superpowers/plans/2026-10-04-connect-clients.md).
    from app.connect import routes_api as connect_routes_api

    app.include_router(connect_routes_api.router)

    # Admin tokens (spec 2026-09-19): Settings -> Admin tokens. Session-only.
    from app.admin_tokens import routes_api as admin_tokens_routes_api

    app.include_router(admin_tokens_routes_api.router)

    from app import openapi_spec

    app.include_router(openapi_spec.router)

    from app.stats import routes_api as stats_routes_api

    app.include_router(stats_routes_api.router)

    from app.stats import routes_forest as stats_routes_forest

    app.include_router(stats_routes_forest.router)
    from app.sessions import routes as sessions_routes

    app.include_router(sessions_routes.router)
    from app.guard import routes_api as guard_routes
    from app.tokens import routes_me

    app.include_router(routes_me.router)
    from app.tokens import routes_me_engine, routes_me_prompt_lens, routes_me_stats

    app.include_router(routes_me_stats.router)
    app.include_router(routes_me_prompt_lens.router)
    app.include_router(routes_me_engine.router)
    # Prompt Lens request findings (both scopes).
    from app.lens import routes_ui as lens_routes_ui

    app.include_router(lens_routes_ui.router)
    # The Prompt Lens REST API and MCP endpoint (an inference key, a sign-in, or the admin).
    from app.lens import api as lens_api

    app.include_router(lens_api.router)
    from app.lens import mcp as lens_mcp

    app.include_router(lens_mcp.router)

    app.include_router(guard_routes.router)

    # Live realtime stats dashboard (feature/live-stats-dashboard). Two
    # independent planes behind a fixed API contract (docs/live-stats-spec.md):
    #   Plane A — engine /metrics scraper SSE:  GET /api/stats/live
    #   Plane B — live per-request registry:     GET /api/stats/requests
    # Registered here up front so the two backend slices never collide in
    # main.py. Both surface on the NEW /ui/stats/live page; /stats is untouched.
    from app.stats import live_engine as stats_live_engine
    from app.stats import live_requests as stats_live_requests

    app.include_router(stats_live_engine.router)
    app.include_router(stats_live_requests.router)

    # HF cache management — vllm-warden#114. Lives next to stats because
    # the UI surfaces it as a section on /stats; the routes are
    # JWT-gated like every other /api/*.
    from app.cache import routes_api as cache_routes_api

    app.include_router(cache_routes_api.router)

    from app.settings import routes_api as settings_routes_api

    app.include_router(settings_routes_api.router)
    app.include_router(settings_routes_api.model_settings_router)
    app.include_router(settings_routes_api.lens_prices_router)
    from app.lens.prices_routes import router as prices_router

    app.include_router(prices_router)

    from app.proxy import routes as proxy_routes

    app.include_router(proxy_routes.router)

    # OpenAI Responses API (Codex CLI): the same forward, Responses-shaped.
    # BEFORE routes_messages, whose /v1/{rest:path} catch-all would shadow it.
    from app.proxy import routes_responses as proxy_routes_responses

    app.include_router(proxy_routes_responses.router)

    # Anthropic Messages API (#281): the same forward, Anthropic-shaped.
    from app.proxy import routes_messages as proxy_routes_messages

    app.include_router(proxy_routes_messages.router)

    from app.proxy import routes_prompt_lens as proxy_routes_prompt_lens

    app.include_router(proxy_routes_prompt_lens.router)

    from app.system import routes_version as system_routes_version

    app.include_router(system_routes_version.router)

    from app.updates import routes_api as updates_routes_api

    app.include_router(updates_routes_api.router)

    from app.system import routes_gpus as system_routes_gpus

    app.include_router(system_routes_gpus.router)

    # #177: active engine-driver capability (can it swap the engine image to a
    # pinned vLLM version?). Consumed by the Try-stack panel to disable +
    # explain the version selector under the in-container subprocess driver.
    from app.system import routes_engine as system_routes_engine

    app.include_router(system_routes_engine.router)

    # #148: static system inventory (CPU/RAM/GPU/OS/Docker) consumed by
    # the /stats System Configuration panel. 60s in-process cache lives
    # on app.state.system_info_cache (lazy-init on first request).
    from app.system import routes_info as system_routes_info

    app.include_router(system_routes_info.router)

    # /api/admin/readiness: /readyz with the per-model detail (#342).
    from app.system import readiness as system_readiness

    app.include_router(system_readiness.router)

    # Shell status feed (planner iter 44): mounted ONLY when the macOS shell
    # injected a valid per-launch bearer as VW_SHELL_TOKEN; unset/empty keeps
    # the route table byte-identical on Linux/CI. A malformed token fails boot
    # loud (parse_shell_token names the variable, never the value). The
    # variable is popped after reading so engine subprocesses and any later
    # child cannot inherit the token.
    import os

    from app.system.shell_auth import parse_shell_token

    shell_token = parse_shell_token(os.environ)
    os.environ.pop("VW_SHELL_TOKEN", None)
    # lmw's internal API URL and secret, likewise: moved out of os.environ
    # (already at lmw_internal's import; again here, idempotent, so the order
    # of imports above never decides it). VW_BEHIND_LMW stays.
    from app.system import lmw_internal

    lmw_internal.take_env()
    app.state.shell_token = shell_token
    if shell_token is not None:
        from app.system import routes_shell

        app.include_router(routes_shell.router)

    from app.header import routes_api as header_routes_api

    app.include_router(header_routes_api.router)

    # S4: built-in tuning presets ("Apply preset" dropdown on /settings).
    # Read-only — FE applies preset.settings via the existing PATCH
    # /api/models/{id}/settings endpoint, no new write path.
    from app.presets import routes_api as presets_routes_api

    app.include_router(presets_routes_api.router)

    # S8 (#117): /chat playground — JWT-authed SSE proxy + admin
    # active-requests diagnostic. Mounts /api/chat/* and
    # /api/admin/active-requests; routes are in app/chat/routes_api.py.
    from app.chat import routes_api as chat_routes_api

    app.include_router(chat_routes_api.router)

    # Home page (spec 2026-11-04): core's dispatcher owns /, /_landing and
    # /robots.txt and asks the registered home providers. Core's welcome page
    # is the lowest-priority `builtin` one; an extension's (the vendor build's
    # website) outranks it and brings its own routes through reg.routers.
    from app.ext import PublicRoute
    from app.home import routes as home_routes
    from app.home.provider import WelcomePage

    app.include_router(home_routes.router)
    reg.home_providers.append(WelcomePage())
    # Public, and a cacheable document whatever answers: no CSRF cookie.
    reg.public_routes.extend(
        PublicRoute("GET", p, mint_csrf=False) for p in ("/", "/_landing", "/robots.txt")
    )

    from app.help import routes as help_routes

    app.include_router(help_routes.router)

    # The public compliance statement (issue #376): public, read-only, no cookie.
    from app.compliance import routes as compliance_routes

    app.include_router(compliance_routes.router)

    # Unknown paths get the active home provider's HTML 404 (when the mode is
    # not off); everything else, the API included, keeps FastAPI's JSON body.
    from fastapi.exception_handlers import http_exception_handler
    from starlette.exceptions import HTTPException as StarletteHTTPException
    from starlette.responses import Response

    async def _site_404(request: Request, exc: Exception) -> Response:
        assert isinstance(exc, StarletteHTTPException)
        if exc.status_code == 404:
            page = await home_routes.not_found_response(request)
            if page is not None:
                return page
        return await http_exception_handler(request, exc)

    app.add_exception_handler(StarletteHTTPException, _site_404)

    # #349: a /v1 request for a model that cannot be served is explained (state,
    # closest name, what the key may call), in the dialect of the route it hit.
    from app.proxy.unavailable import ModelUnavailable
    from app.proxy.unavailable import handle as _model_unavailable

    app.add_exception_handler(ModelUnavailable, _model_unavailable)

    # 422 validation errors are redacted app-wide: FastAPI's default handler
    # echoes the offending 'input' (for a model-level validator, the WHOLE
    # body), which can carry secret-looking extra_args/extra_env values. The
    # shared redactor keeps only loc/msg/type per error.
    from typing import Any, cast

    from fastapi.exceptions import RequestValidationError

    from app.utils.validation_errors import redacted_validation_exception_handler

    # Starlette types handlers as (Request, Exception); the redactor takes the
    # narrower RequestValidationError, which is the only type routed to it.
    # cast, not a wrapper, so the registered handler IS the shared redactor.
    app.add_exception_handler(
        RequestValidationError, cast(Any, redacted_validation_exception_handler)
    )

    # Chat2 (2026-08-23) — T5 image attachments (upload/serve/delete under
    # /api/chat2/attachments) + T13 chats CRUD/fork/defaults/models/budget
    # under /api/chat2/chats, /defaults, /models, /budget, /_whoami + T14 the
    # streaming turn (POST /api/chat2/chats/{id}/turns).
    from app.chat2 import routes_attachments as chat2_routes_attachments
    from app.chat2 import routes_chats as chat2_routes_chats
    from app.chat2 import routes_turn as chat2_routes_turn
    from app.chat2.body_limit import Chat2BodyLimitMiddleware
    from app.chat2.budget import AlwaysAllow
    from app.chat2.live import LiveTurns
    from app.chat2.locks import TurnLocks

    # In-process singletons — single uvicorn worker, same rationale as
    # the scheduler above. TurnLocks enforces one turn in flight
    # per chat; AlwaysAllow is the warden's no-op budget policy (the Hub
    # wires its rolling-window budget checker in here instead). LiveTurns is
    # the detached-turn registry (feat/chat2-detached-turns): a turn's SSE
    # frames live here so a disconnected client can re-attach and the runner
    # survives navigation/reload.
    app.state.chat2_turn_locks = TurnLocks()

    # Brute-force throttles for login and bearer secrets (app/auth/throttle.py).
    # In-process by design: one uvicorn worker, and a restart clearing every
    # lock is the operator's escape hatch.
    from app.auth.throttle import BearerThrottle, LoginThrottle

    app.state.login_throttle = LoginThrottle()
    app.state.bearer_throttle = BearerThrottle()
    app.state.chat2_budget = AlwaysAllow()
    app.state.chat2_live_turns = LiveTurns()

    app.include_router(chat2_routes_attachments.router)
    app.include_router(chat2_routes_chats.router)
    app.include_router(chat2_routes_turn.router)

    # Middleware registration order matters: in Starlette the LAST-added middleware
    # (whether via @app.middleware("http") or app.add_middleware() — the decorator
    # is sugar for the latter) is the OUTERMOST wrapper (first to run on every
    # request).
    #
    # Desired request-path order:
    #   LmwPeerMiddleware        (outermost — restores the client behind lmw,
    #                             strips X-LMW-Peer; app/utils/lmw_peer.py)
    #   SecurityHeadersMiddleware (adds headers to every response)
    #   Chat2BodyLimitMiddleware (reject an oversized declared
    #                             Content-Length on POST /api/chat2/attachments
    #                             before anything else, including CSRF, runs)
    #   AdminAuditMiddleware     (wraps the CSRF pair; pure ASGI; reads
    #                             request.state.admin_audit after the app
    #                             returns)
    #   PathBypass               (/v1/* skips the CSRF pair below -- bearer
    #                             authenticated, no cookie, and the pair's
    #                             BaseHTTPMiddleware re-wraps every streamed
    #                             chunk; everything else goes through it)
    #   ensure_csrf_id           (populates request.state.csrf_id / csrf_token)
    #   csrf_check               (validates X-CSRF-Token after csrf_id is set)
    #
    # Therefore: the CSRF stack is added first (→ innermost; inside it
    # csrf_check is built first, ensure_csrf_id wraps it), AdminAuditMiddleware
    # next, Chat2BodyLimitMiddleware next, BodyCapMiddleware, SecurityHeadersMiddleware,
    # then LmwPeerMiddleware last (→ outermost).

    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.types import ASGIApp

    from app.proxy.asgi_bypass import PathBypass

    def _csrf_stack(app: ASGIApp) -> ASGIApp:
        # Names are looked up at call time so tests can wrap them.
        inner = BaseHTTPMiddleware(app, dispatch=lambda r, n: csrf_check(r, n))
        inner = BaseHTTPMiddleware(inner, dispatch=lambda r, n: ensure_csrf_id(r, n))
        return PathBypass(app, inner=inner, prefixes=("/v1/",))

    app.add_middleware(_csrf_stack)

    # Admin-token audit trail (spec 2026-09-19, decision 7). Pure ASGI, so a
    # streamed response passes through untouched and the row is written after
    # its last byte. Added here: it wraps the CSRF pair, and the chat2 body
    # limit below stays outside it.
    from app.auth.admin_audit import AdminAuditMiddleware

    app.add_middleware(AdminAuditMiddleware)

    # Chat2 (2026-08-23) — T5 fix round 2: FastAPI resolves route dependencies
    # (the UploadFile/Form parameters on POST /api/chat2/attachments) by
    # awaiting Request.form(), which spools the ENTIRE multipart body before
    # the route function body ever runs — an in-route Content-Length check
    # alone is too late to stop a huge declared upload from being read onto
    # disk/into memory. This raw-ASGI middleware runs ahead of FastAPI's
    # routing entirely, so it can reject on the header alone.
    app.add_middleware(Chat2BodyLimitMiddleware)

    # Every request body is bounded before anything reads it, CSRF included (verified findings #5,
    # #6): a declared size over the cap is 413 at once, and a chunked body is counted as it arrives.
    from app.utils.body_cap import BodyCapMiddleware

    app.add_middleware(BodyCapMiddleware)

    # Security headers (nosniff, Referrer-Policy, framing, Permissions-Policy,
    # a default CSP, HSTS over HTTPS only) on every response -- including the
    # body limit's 413 -- so it wraps all of them. Pure ASGI: streams untouched.
    # See app/utils/security_headers.py.
    from app.utils.security_headers import SecurityHeadersMiddleware

    app.add_middleware(SecurityHeadersMiddleware)

    # Behind lmw (VW_BEHIND_LMW=1) the socket peer is lmw's loopback
    # connection; this puts the client lmw accepted (X-LMW-Peer) back into
    # scope["client"] and strips that header from every request. Added LAST,
    # so it is outermost: everything above, and every dependency, sees the
    # client as uvicorn showed it before lmw. See app/utils/lmw_peer.py.
    from app.utils.lmw_peer import LmwPeerMiddleware

    app.add_middleware(LmwPeerMiddleware)

    @app.get("/api/csrf")
    async def get_csrf_token(request: Request) -> dict:
        return {"csrf": request.state.csrf_token}

    @app.get("/healthz")
    async def healthz(request: Request) -> dict[str, object]:
        # Always 200 while the control plane is up: this is the container's
        # liveness probe, and failing it over lost GPU telemetry would get a
        # still-serving engine restarted. The GPU state rides along for
        # operators and the Hub to read (#255) -- the last-known result of
        # the GPU probe, from memory, never a fresh nvidia-smi call.
        #
        # The models block (#342) is the same kind of passenger: it reports
        # whether any model can serve, but never changes the status code --
        # a model load takes minutes and a failing liveness probe meanwhile
        # restarts the api mid-load. Readiness is /readyz below.
        from app.system.gpu import gpu_probe_health
        from app.system.readiness import models_health

        return {
            "ok": True,
            "gpu": gpu_probe_health().as_dict(),
            "models": await models_health(request.app.state),
        }

    @app.get(
        "/readyz",
        responses={503: {"description": "No model can serve a completion right now"}},
    )
    async def readyz(request: Request) -> JSONResponse:
        # 200 only when at least one model passes the router's own check AND
        # its engine answers its health path now; 503 with a reason otherwise
        # (#342). Not a liveness signal: a warden with no model loaded on
        # purpose is alive and correctly not ready.
        # The body is {ready, reason} only: the route is public, so the model
        # names, timestamps and errors are on /api/admin/readiness.
        from app.system.readiness import public_readiness

        ready, body = await public_readiness(request.app.state)
        return JSONResponse(body, status_code=200 if ready else 503)

    # After every route exists: the bearer scheme and the public exemptions are
    # computed from the mounted routes.
    openapi_spec.install_openapi(app)

    # Extension routers go in before the /v1 catch-all check below.
    for ext_router in reg.routers:
        app.include_router(ext_router)

    # #287: the /v1 catch-all must stay the last /v1 route. Cheap guard, logs only.
    shadowed = proxy_routes_messages.find_routes_after_catch_all(app)
    if shadowed:
        logging.getLogger(__name__).error(
            "router: /v1 routes registered after the catch-all are unreachable: %s", shadowed
        )

    # The UI static export (BACKLOG-macos P4, Metal design sec. 1): the one
    # process serves the exported Next.js app at /ui next to the api. The
    # env names the export directory at BUILD time; unset means a
    # Linux/CI-style install and the route table stays byte-identical.
    import os
    from pathlib import Path

    webui_dir = os.environ.get("VW_WEBUI_DIR")
    if webui_dir:
        from app.webui.mount import mount_webui
        from app.webui.redirects import build_redirect_router

        # LAST registration of all: after /healthz, install_openapi and the
        # guard above, so nothing registered before it can be shadowed by
        # the /ui mount and the mount cannot shadow an API route.
        app.include_router(build_redirect_router())
        # /ui/healthz is aliased to the api's /healthz (the standalone UI's
        # rewrite under basePath /ui); registered before the mount so the
        # route wins over the export's 404.
        app.add_api_route("/ui/healthz", healthz, methods=["GET"], include_in_schema=False)
        mount_webui(app, Path(webui_dir))

    return app


app = build_app()
