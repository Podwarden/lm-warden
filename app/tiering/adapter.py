"""The cache adapter interface: what an engine can do, and the policy the manager applies.

One manager (``app.tiering.manager``) owns the policy and the accounting for every engine. An
adapter is the thin, engine-specific part: it says what the engine can do (capabilities) and
does the engine's own calls. No adapter may patch or fork an engine; an engine without a hook
reports the capability as absent and the manager adapts.

See docs/superpowers/specs/2026-11-28-unified-cache-manager-design.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

#: The only placeholder defaults live here, so every engine's tier reads the same ones.
DEFAULT_MIN_TOKENS = 32768
DEFAULT_MAX_GB = 60


@dataclass(frozen=True)
class CacheCapabilities:
    """What the engine can do. False means "the manager adapts", never "error"."""

    #: engine/daemon moves blocks GPU <-> RAM <-> NVMe itself (vLLM connector, SGLang HiCache)
    block_tiers: bool = False
    #: save / restore / erase of one sequence state (llama.cpp slots)
    session_state_io: bool = False
    ram_tier: bool = False
    disk_tier: bool = False
    #: per-request slot or replica pin (llama.cpp ``id_slot``)
    request_pinning: bool = False
    #: cache keys can be salted per API key
    per_key_isolation: bool = False
    reports_cached_tokens: bool = False
    #: the adapter can say how many tokens came from RAM and from disk
    reports_tier_hits: bool = False
    #: a restore needs free KV cells in a pool shared by all slots (llama.cpp ``--kv-unified``)
    shared_pool_limits_restore: bool = False
    #: tier configuration changes argv or env, so it applies at the next load
    reload_only: bool = True


@dataclass(frozen=True)
class CachePolicy:
    """The one policy, read from the model row. Same fields for every engine."""

    enabled: bool = True
    min_tokens: int = DEFAULT_MIN_TOKENS
    max_bytes: int = DEFAULT_MAX_GB * 1_000_000_000
    weight: int = 1
    evict: Literal["lru", "fair"] = "lru"

    @classmethod
    def from_model(cls, model: Any) -> CachePolicy:
        # Step 3 of the rollout renames these columns to cache_*; this is the only reader.
        tier = getattr(model, "cache_tier", "on")
        return cls(
            enabled=tier != "off",
            min_tokens=int(getattr(model, "cache_min_tokens", DEFAULT_MIN_TOKENS) or 0)
            or DEFAULT_MIN_TOKENS,
            max_bytes=int(
                float(getattr(model, "cache_max_gb", DEFAULT_MAX_GB) or DEFAULT_MAX_GB)
                * 1_000_000_000
            ),
        )


@dataclass
class RequestCtx:
    """What an adapter needs to know about one request."""

    model: Any
    #: a stable id of one engine run (variant + load generation): a state is valid for one run
    epoch: str
    #: hashed per key and model; None for a request with no session
    session: str | None
    prompt_tokens: int
    #: the engine's HTTP endpoint and the shared client used for it
    client: Any
    base_url: str
    #: where the adapter keeps its files (None: it has none, or the folder does not exist)
    directory: Path | None
    #: set when the files share a disk (and its one cap) with the vLLM block tier
    shared_disk: Any = None


@dataclass
class CachePlan:
    """What the proxy does for one request."""

    #: fields merged into the engine request body
    body_edits: dict[str, Any] = field(default_factory=dict)

    @property
    def pinned(self) -> bool:
        return bool(self.body_edits)


@dataclass
class TierHits:
    gpu: int | None = None
    ram: int | None = None
    disk: int | None = None
    load_s: float | None = None


class CacheAdapter(Protocol):
    name: str
    capabilities: CacheCapabilities
    #: body fields only the manager may set (a client's copy is removed while the tier is active)
    reserved_body_fields: tuple[str, ...]

    async def plan(self, ctx: RequestCtx, policy: CachePolicy) -> Any:
        """Before the request is forwarded: a CachePlan (or subclass) or None. Fail-open."""

    def dispatched(self, plan: Any) -> None:
        """The request is being handed to the engine."""

    def finish(self, plan: Any, *, ok: bool, prompt_tokens: int) -> None:
        """The request ended on any path. Never raises."""

    def annotate(self, plan: Any, req: Any, cached: int | None) -> None:
        """Write the request-history tier columns."""

    def stats(self, model_id: str) -> dict[str, float | int] | None: ...
