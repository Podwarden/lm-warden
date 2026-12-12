"""Per-model token counting for the proxy's accounting (#369).

Each model is counted from the first of three sources that answers:

1. **tokenizer** -- the tokenizer the engine itself was launched with, read from the
   local cache only (``app/proxy/tokenizer_source.py``: ``--tokenizer`` /
   ``--tokenizer-revision`` in ``extra_args``, then ``tokenizer_repo``, then ``hf_repo``
   at its pinned commit). Exact, in-process.
2. **engine** -- the running engine's own ``/tokenize`` over loopback
   (``app/proxy/engine_tokenize.py``), when the warden cannot read that tokenizer (a GGUF
   repo, a path only the engine's container sees). Exact, one bounded round trip.
3. **estimate** -- ``len(text) // 4``, when neither answers. Logged once per model and
   reported through ``estimating()`` and ``status()``.

The source is resolved from the variant the engine was LAUNCHED as
(``running_variant(...).descriptor``), so editing a loaded model's row changes nothing
until it is reloaded -- just as the engine's tokenizer does not change. The unload calls
``evict(model_id)``, which forgets the model's status and its remembered failures, so
the next load counts from its new source at once.

A failure caused by one request's TEXT (a lone surrogate the tokenizer cannot encode or
that cannot be sent to the engine, a text the engine refuses with a 4xx) is estimated
for that one call and changes nothing else: not the engine back-off, not the
load-failure memory, and not the reported mode -- unless PER_CALL_FAULTS_TO_ESTIMATE of
them come in a row, when the model reports ``estimate`` until its next successful count,
so an engine that refuses every text (a llama-server whose ``--api-key`` covers
/tokenize) is not hidden. Only engine-side faults back off.

The live counts (``live=True``, every 0.5 s while a stream runs) never call the engine:
they use the local tokenizer when there is one and the estimate otherwise.

Each loaded tokenizer is ~1 MiB to ~20+ MiB of process RSS, cached by
``TokenizerSource.key`` -- shared by models with the same source.

#264 -- **this cache never trusts remote code.** ``trust_remote_code=False`` is
hard-coded in ``load_local`` and is not a parameter anywhere on this path. Until #264
the cache took the model row's ``models.trust_remote_code`` column and passed it to
``AutoTokenizer.from_pretrained``, which made that column the one and only thing in the
product that executed a Hugging Face repository's Python -- and it did so *inside the
warden process*, the process holding the SQLite DB and ``VW_JWT_SECRET``, on a ``/v1``
data-plane request, for token accounting only, under every driver. (No engine ever
received the flag: app/runtime/backends/vllm/args.py does not emit
``--trust-remote-code``, pinned by tests/unit/runtime/backends/
test_launch_characterisation.py::test_no_case_sets_trust_remote_code.) A repo whose
tokenizer genuinely needs custom code is therefore "no local tokenizer" here, and is
counted by the engine or estimated. See tests/unit/proxy/test_tokenizer_no_remote_code.py.

S7 (#124) -- code-review finding #5: the cache was once **never** flushed on model
unload, so a long-lived warden loading a rotating set of models accumulated one entry
per repo ever seen, eventually OOMing the process. ``evict(model_id)``, called from the
unload path (app/models/routes_api.py::unload_model), drops the model's tokenizer unless
another model still uses the same source. Loading it again later re-reads it from disk.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from app.proxy.engine_tokenize import (
    EngineTokenizeFailed,
    EngineTokenizeRejected,
    EngineTokenizeUnsupported,
    engine_count,
)
from app.proxy.tokenizer_source import (
    TokenizerNotLocal,
    TokenizerSource,
    load_local,
    resolve_source,
)

logger = logging.getLogger(__name__)

Mode = Literal["tokenizer", "engine", "estimate"]

# Average characters per token across the tokenizers this product serves. A
# crude constant, and deliberately so: this number is only ever reached when no
# exact count is available, and pretending to more precision than
# "approximately four" would disguise an estimate as a measurement.
_CHARS_PER_TOKEN = 4

# Above this many characters the encode runs in a worker thread (#279).
OFFLOOP_TOKENIZE_CHARS = 4096

# A tokenizer source that failed to load is not tried again for this long. The
# load is local-only now, but it is still a directory walk plus a parse per
# request for a load that keeps failing. ``evict`` clears it at once, so a
# corrected source applies on the next load without waiting.
FAILED_LOAD_RETRY_S = 300.0

# Ask the engine's /tokenize when no local tokenizer loads. A module constant,
# not a setting: the unit suite switches it off in tests/conftest.py, because
# every proxy test has an empty HF cache and would otherwise POST /tokenize to
# its mock upstream.
ENGINE_FALLBACK: bool = True

# The hard wall-clock bound on one engine /tokenize call.
ENGINE_TOKENIZE_TIMEOUT_S = 1.0

# After an engine /tokenize failure (timeout, connection, 5xx), the model is
# estimated without asking again for this long. An engine without the route
# (404/405/422) is not asked again for FAILED_LOAD_RETRY_S.
ENGINE_RETRY_S = 30.0

# After this many per-call faults IN A ROW for one model (a text its local tokenizer
# cannot encode, a text the engine refuses), the model's status flips to "estimate":
# every count is then an estimate, and that must not stay hidden behind the old mode
# (#369 design point 3). The engine back-off is NOT armed -- one bad string must not
# keep a model on estimates -- and the next success restores the real mode.
PER_CALL_FAULTS_TO_ESTIMATE = 20

_SOURCE_HINT = "the counting source is the engine's own --tokenizer / tokenizer_repo / hf_repo"


def _now() -> float:
    return time.monotonic()


def _estimate(text: str) -> int:
    return max(1, len(text) // _CHARS_PER_TOKEN)


def _is_borrowed(exc: BaseException) -> bool:
    return isinstance(exc, RuntimeError) and "Already borrowed" in str(exc)


@dataclass(frozen=True)
class _TextFault:
    """The engine could not count THIS text (it refused it, or it could not be sent)."""

    reason: str


class _RecentLoadFailure(LookupError):
    """The load failed within FAILED_LOAD_RETRY_S; not retried yet. The message is
    the original one-line reason."""


@dataclass(frozen=True)
class CountingStatus:
    """How a model's tokens are being counted right now."""

    mode: Mode
    reason: str
    source: str | None

    def as_dict(self) -> dict[str, str | None]:
        return {"mode": self.mode, "reason": self.reason, "source": self.source}


def _one_line(exc: BaseException) -> str:
    text = " ".join(str(exc).split())
    return text[:160] or type(exc).__name__


def _describe(source: TokenizerSource) -> str:
    where = "--tokenizer" if source.origin == "extra_args" else source.origin
    return f"{source.ref}@{source.revision or 'main'} (from {where})"


class TokenizerCache:
    """Counts tokens per model: local tokenizer, else the engine, else an estimate."""

    def __init__(
        self,
        *,
        state: Any = None,
        hf_cache_dir: Path | None = None,
        engine_fallback: bool | None = None,
    ) -> None:
        self._state = state
        self._hf_cache_dir = hf_cache_dir
        # None: read ENGINE_FALLBACK at call time, so the test switch applies to a
        # cache built before it was set.
        self._engine_fallback = engine_fallback
        # TokenizerSource.key -> loaded tokenizer.
        self._cache: dict[str, Any] = {}
        # TokenizerSource.key -> (monotonic time before which it is not retried, reason).
        self._failed_until: dict[str, tuple[float, str]] = {}
        # model id -> the source key it last tried (for evict: the sharing check and
        # that source's load-failure marker).
        self._model_key: dict[str, str] = {}
        # model id -> status, and the model's hf_repo for ``estimating()``.
        self._status: dict[str, CountingStatus] = {}
        self._repo: dict[str, str] = {}
        # model id -> (monotonic time before which the engine is not asked, reason).
        self._engine_until: dict[str, tuple[float, str]] = {}
        # model id -> per-call faults in a row (see PER_CALL_FAULTS_TO_ESTIMATE).
        self._faults: dict[str, int] = {}
        # Guards evict's bookkeeping. A load holds only its own source's lock, so a cache
        # hit never waits behind another model's load (a slow disk or a hung mount).
        self._lock = asyncio.Lock()
        self._load_locks: dict[str, asyncio.Lock] = {}

    # ---- reporting ---------------------------------------------------------------

    def status(self, model_id: str) -> CountingStatus | None:
        """The model's counting mode; ``None`` before its first count since load/evict."""
        return self._status.get(model_id)

    def estimating(self) -> frozenset[str]:
        """hf_repos of the models currently counted by character estimate.

        Keyed by the model's own hf_repo -- what an operator looking for the row to fix
        searches for. Approximate accounting feeds the per-token usage rollups, and an
        operator is entitled to know their billing is an estimate.
        """
        return frozenset(
            self._repo[mid]
            for mid, st in self._status.items()
            if st.mode == "estimate" and mid in self._repo
        )

    def size(self) -> int:
        """Number of cached tokenizers. For tests + observability."""
        return len(self._cache)

    # ---- counting ----------------------------------------------------------------

    async def count(self, model: Any, text: str, *, live: bool = False) -> int:
        """Token count of ``text`` for ``model``. NEVER raises.

        It sits on the proxy's hot path with no try/except above it, so an exception
        here would be a 500 on a request the engine could have served. ``live=True``
        (the 0.5 s progress counts) never calls the engine and never changes the
        model's reported mode.
        """
        if not text:
            return 0
        try:
            return await self._count(model, text, live=live)
        except Exception:  # noqa: BLE001 -- accounting must not fail a request
            logger.debug("TokenizerCache.count failed; estimating", exc_info=True)
            return _estimate(text)

    async def _count(self, model: Any, text: str, *, live: bool) -> int:
        mid = str(getattr(model, "id", None) or model.hf_repo)
        descriptor = self._descriptor(model)
        source = resolve_source(model, descriptor)
        self._model_key[mid] = source.key
        try:
            tok = await self._get(source)
        except (TokenizerNotLocal, _RecentLoadFailure) as exc:
            local_reason = str(exc)
        else:
            try:
                n = await self._encode(tok, text)
            except Exception as exc:  # noqa: BLE001 -- THIS text: a per-call fault
                # The tokenizer loaded, so the model's mode is still "tokenizer": one text
                # it cannot encode (a lone surrogate, say) is estimated alone and must not
                # change what is reported for every other request -- unless it keeps
                # happening (PER_CALL_FAULTS_TO_ESTIMATE).
                logger.debug("TokenizerCache: encode failed for %r; estimating", mid, exc_info=True)
                if not live:
                    self._per_call_fault(
                        model,
                        mid,
                        f"the local tokenizer {_describe(source)} could not encode "
                        f"{PER_CALL_FAULTS_TO_ESTIMATE} texts in a row, last: "
                        f"{_one_line(exc)}",
                    )
                return _estimate(text)
            if not live:
                self._faults.pop(mid, None)
                self._set(
                    model, mid, "tokenizer", f"local tokenizer {_describe(source)}", source.key
                )
            return n

        if live:
            return _estimate(text)
        got = await self._engine_count_or_reason(model, descriptor, mid, text)
        if isinstance(got, _TextFault):
            # This text only: the back-off is untouched, and the status too until the
            # faults run to PER_CALL_FAULTS_TO_ESTIMATE in a row.
            self._per_call_fault(
                model,
                mid,
                f"{local_reason}; the engine could not count "
                f"{PER_CALL_FAULTS_TO_ESTIMATE} texts in a row, last: {got.reason}",
            )
            return _estimate(text)
        self._faults.pop(mid, None)
        if isinstance(got, tuple):
            n, dialect = got
            self._set(model, mid, "engine", local_reason, f"engine:{dialect}")
            return n
        self._set(model, mid, "estimate", f"{local_reason}; {got}", None)
        return _estimate(text)

    def _per_call_fault(self, model: Any, mid: str, reason: str) -> None:
        """Count one per-call fault; at PER_CALL_FAULTS_TO_ESTIMATE in a row the model
        reports ``estimate`` (with ``reason``) until its next successful count."""
        n = self._faults.get(mid, 0) + 1
        self._faults[mid] = n
        if n >= PER_CALL_FAULTS_TO_ESTIMATE:
            self._set(model, mid, "estimate", reason, None)

    async def _encode(self, tok: Any, text: str) -> int:
        off_loop = len(text) > OFFLOOP_TOKENIZE_CHARS
        for attempt in (1, 2):
            try:
                if off_loop:
                    # #279 stage 2: a long prompt's encode is milliseconds of CPU;
                    # off the event loop it no longer stalls every other stream.
                    return len(await asyncio.to_thread(tok.encode, text))
                return len(tok.encode(text))
            except RuntimeError as exc:
                # A concurrent encode held the Rust tokenizer: transient, retry once,
                # and never let it change the model's mode.
                if not _is_borrowed(exc):
                    raise
                if attempt == 2:
                    return _estimate(text)
        raise AssertionError("unreachable")

    def _descriptor(self, model: Any) -> Any:
        if self._state is None:
            return None
        from app.runtime.variants import running_variant

        return running_variant(self._state, model).descriptor

    def _cache_dir(self) -> Path:
        if self._hf_cache_dir is not None:
            return self._hf_cache_dir
        settings = getattr(self._state, "settings", None)
        d = getattr(settings, "hf_cache_dir", None)
        if d is not None:
            return Path(d)
        # No state (a bare cache in a test or a tool): the default HF hub cache.
        from huggingface_hub.constants import HF_HUB_CACHE

        return Path(HF_HUB_CACHE)

    async def _get(self, source: TokenizerSource) -> Any:
        """The cached tokenizer for ``source``, loading it from disk on a miss.

        Raises ``TokenizerNotLocal`` or ``_RecentLoadFailure`` (with the reason).
        """
        key = source.key
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        lock = self._load_locks.setdefault(key, asyncio.Lock())
        async with lock:
            hit = self._cache.get(key)
            if hit is not None:
                return hit
            failed = self._failed_until.get(key)
            if failed is not None and _now() < failed[0]:
                raise _RecentLoadFailure(failed[1])
            loop = asyncio.get_running_loop()
            try:
                tok = await loop.run_in_executor(None, load_local, source, self._cache_dir())
            except TokenizerNotLocal as exc:
                self._failed_until[key] = (_now() + FAILED_LOAD_RETRY_S, str(exc))
                raise
            except Exception as exc:  # noqa: BLE001 -- any load failure is "not local"
                reason = f"tokenizer {_describe(source)} cannot be loaded here: {exc}"
                self._failed_until[key] = (_now() + FAILED_LOAD_RETRY_S, reason)
                raise TokenizerNotLocal(reason) from exc
            self._failed_until.pop(key, None)
            self._cache[key] = tok
            return tok

    async def _engine_count_or_reason(
        self, model: Any, descriptor: Any, mid: str, text: str
    ) -> tuple[int, str] | str | _TextFault:
        """``(count, dialect)`` from the engine; or the one-line reason it cannot count
        for this model; or a ``_TextFault`` when only THIS text failed (estimate it
        alone).

        Only engine-side faults arm the back-off: no route (``FAILED_LOAD_RETRY_S``), or
        connect / timeout / 5xx / an unreadable answer (``ENGINE_RETRY_S``). A text the
        engine refuses or that cannot be sent never does -- otherwise one bad string,
        resent every window, would keep a model's accounting on estimates for everyone.
        """
        enabled = ENGINE_FALLBACK if self._engine_fallback is None else self._engine_fallback
        if not enabled:
            return "the engine's /tokenize is not consulted (engine fallback off)"
        backoff = self._engine_until.get(mid)
        if backoff is not None and _now() < backoff[0]:
            return backoff[1]
        state = self._state
        sup = getattr(state, "supervisor", None)
        pool = getattr(state, "upstream_clients", None)
        port = sup.get_port(mid) if sup is not None else None
        if sup is None or port is None or pool is None:
            return "the engine is not running, so it cannot count"
        dialect = self._dialect(model, descriptor)
        if dialect is None:
            return "the engine has no /tokenize route"
        host = sup.get_host(mid) or "127.0.0.1"
        get_gen = getattr(sup, "get_generation", None)
        gen = get_gen(mid) if get_gen is not None else 0
        get_eid = getattr(sup, "get_engine_model_id", None)
        engine_model_id = get_eid(mid) if get_eid is not None else None
        # The pooled upstream client: no default headers and a cookie jar that accepts
        # nothing, so no caller's credentials reach the engine on this call.
        client = pool.get(host, port, gen, model_id=mid)
        try:
            n = await engine_count(
                client,
                f"http://{host}:{port}",
                dialect,
                text,
                engine_model_id=engine_model_id,
                timeout_s=ENGINE_TOKENIZE_TIMEOUT_S,
            )
        except EngineTokenizeUnsupported as exc:
            reason = f"the engine cannot count: {exc}"
            self._engine_until[mid] = (_now() + FAILED_LOAD_RETRY_S, reason)
            return reason
        except EngineTokenizeRejected as exc:
            logger.debug("engine /tokenize refused one text for %r", mid, exc_info=True)
            return _TextFault(_one_line(exc))
        except EngineTokenizeFailed as exc:
            logger.debug("engine /tokenize for %r failed", mid, exc_info=True)
            reason = f"the engine's /tokenize failed: {str(exc) or type(exc).__name__}"
            self._engine_until[mid] = (_now() + ENGINE_RETRY_S, reason)
            return reason
        except Exception as exc:  # noqa: BLE001 -- engine_count types every failure; be safe
            logger.debug("engine /tokenize for %r raised", mid, exc_info=True)
            return _TextFault(_one_line(exc))
        self._engine_until.pop(mid, None)
        return n, dialect

    def _dialect(self, model: Any, descriptor: Any) -> str | None:
        try:
            from app.runtime.backends import registry

            desc = descriptor or {}
            name = desc.get("backend") or getattr(model, "backend", None)
            pin = registry.pin_of(model)
            backend = registry.get(name, pin) if pin else registry.get(name)
            dialect = backend.capabilities.tokenize_dialect
        except Exception:  # noqa: BLE001 -- an unknown backend has no /tokenize
            return None
        return dialect if isinstance(dialect, str) else None

    def _set(self, model: Any, mid: str, mode: Mode, reason: str, source: str | None) -> None:
        prev = self._status.get(mid)
        self._status[mid] = CountingStatus(mode, reason, source)
        self._repo[mid] = model.hf_repo
        if prev is not None and prev.mode == mode:
            return
        if mode == "estimate":
            logger.warning(
                "TokenizerCache: no usable tokenizer for %r (tried %s); token accounting "
                "for this model is a CHARACTER ESTIMATE, which also feeds the per-token "
                "usage figures. %s.",
                model.hf_repo,
                reason,
                _SOURCE_HINT,
            )
        elif mode == "engine":
            logger.warning(
                "TokenizerCache: %r has no local tokenizer (%s); counting through the "
                "engine's /tokenize",
                model.hf_repo,
                reason,
            )
        elif prev is not None:
            logger.info("TokenizerCache: %r counts with its %s", model.hf_repo, reason)

    # ---- unload ------------------------------------------------------------------

    async def evict(self, model_id: str) -> int:
        """Forget ``model_id``: its status, and its cached tokenizer unless another model
        still counts with the same source. Returns the number of tokenizers dropped (0 or
        1). Idempotent.

        This model's remembered failures are cleared too: the load failure of the source
        it last tried (the variant's, which is the row's OLD source once the operator has
        fixed it) and its engine back-off. That is how an operator applies a corrected
        ``extra_args``/``tokenizer_repo`` without waiting out the retry windows. Other
        models' failures are left alone: unloading A must not make B's next request
        wait on an engine already known to hang.
        """
        key = self._model_key.get(model_id)
        load_lock = self._load_locks.get(key) if key is not None else None
        if load_lock is not None:
            # Wait out an in-flight load of this model's source, so it cannot put the
            # tokenizer back into the cache after the evict.
            async with load_lock, self._lock:
                return self._evict_locked(model_id)
        async with self._lock:
            return self._evict_locked(model_id)

    def _evict_locked(self, model_id: str) -> int:
        self._faults.pop(model_id, None)
        self._status.pop(model_id, None)
        self._repo.pop(model_id, None)
        key = self._model_key.pop(model_id, None)
        dropped = 0
        if key is not None and key not in self._model_key.values():
            if self._cache.pop(key, None) is not None:
                dropped = 1
        if key is not None:
            self._failed_until.pop(key, None)
        self._engine_until.pop(model_id, None)
        if dropped:
            logger.debug("TokenizerCache.evict(%r) dropped %s", model_id, key)
        return dropped
