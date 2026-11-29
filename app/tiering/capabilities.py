"""Capability records for engines that have no adapter behind them yet.

Upstream facts only; each says what the engine offers so the manager and the UI can reason
about it without special cases. An engine with no hook reports the capability as absent and the
manager adapts (same accounting, no tiering).
"""

from __future__ import annotations

from app.tiering.adapter import CacheCapabilities

#: vLLM: block-level tiers through the lmw_kv connector and daemon (app/kv, app/runtime/kv_store).
#: The adapter behind the interface comes in rollout step 4.
VLLM = CacheCapabilities(
    block_tiers=True,
    ram_tier=True,
    disk_tier=True,
    per_key_isolation=True,
    reports_cached_tokens=True,
    reports_tier_hits=True,
)

#: MLX (mlx_lm.server): an in-process LRU prompt cache with count and byte limits; no HTTP
#: save/restore of a prompt cache and no cached-token usage in responses at the pinned version.
#: Upstream asks: a server-side prompt-cache save/restore endpoint and cached-token usage.
MLX = CacheCapabilities()

#: SGLang (not a backend yet): hierarchical cache (GPU -> host memory -> storage backend) set
#: by launch flags, radix-tree eviction inside the engine. Whether it reports per-tier hits is
#: to be checked when the backend is built.
SGLANG = CacheCapabilities(
    block_tiers=True,
    ram_tier=True,
    disk_tier=True,
    reports_cached_tokens=True,
)

BY_BACKEND: dict[str, CacheCapabilities] = {"vllm": VLLM, "mlx": MLX, "sglang": SGLANG}
