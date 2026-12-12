"""The single place a ``ModelRow`` becomes an API response.

Why this module exists, and why it is not just three more keys in two dicts:

``GET /api/models/{id}`` and ``GET /api/models`` each hand-built a dict literal.
Migration 0027 added ``backend`` and 0028 added ``mmproj_filename`` /
``n_gpu_layers``; ``ModelRow`` and ``_decode_row`` grew all three, the write path
persisted them correctly, and both read paths silently dropped them. The
operator saw the consequence as "every model reports Engine: vllm" on a model
that was demonstrably running ``llama-server`` — the UI's ``backend ?? "vllm"``
fallback firing on a key that was never sent.

That is a drift bug, not a typo, and it recurs on every migration. The remedy is
to make the *whole row* the default and require an explicit decision to withhold
a column:

* ``_serialise`` starts from ``dataclasses.asdict`` and subtracts. A new column
  is therefore published unless someone names it in ``_PRIVATE_FIELDS`` or
  ``_ENGINE_FIELDS``, and ``tests/unit/models/test_model_serialisation.py``
  fails the build if it is in neither.
* ``model_detail`` and ``model_summary`` both call ``_serialise`` and return the
  SAME dict. #237 is why: ``/api/models`` used to hand-maintain a second, leaner
  allowlist (``SUMMARY_FIELDS``) on the theory that the list endpoint is polled
  every 2s and cheapness there is a real constraint. In practice that second
  allowlist is exactly what let ``max_model_len`` / ``gpu_memory_utilization`` /
  ``extra_args`` — and, worse, all three tri-state capability flags — reach
  ``GET /api/models/{id}`` while staying invisible on ``GET /api/models``, so a
  list view could not show engine sizing at all and a write-then-verify against
  the list endpoint looked like the API silently ignored the write. A model row
  is a few dozen scalars; serialising it twice is not the expensive part of a 2s
  poll. Keeping two allowlists in lockstep by hand was. One function, called
  from both routes, makes that drift structurally impossible instead of merely
  fixed.

Sub-project E appends ``actions`` and ``backend_verdicts`` to both responses.
Those are computed, not persisted, so they belong at the call site on top of
what these functions return -- this module deliberately does not grow a notion
of lifecycle legality, which is E's alone.
"""

import dataclasses
from pathlib import Path
from typing import Any

from app.chat2.catalog import chat_template_suggests_reasoning, read_hf_chat_template
from app.db.repos.models import ModelRow
from app.proxy.kv_scope import cache_isolation
from app.runtime.backends.registry import DEFAULT_BACKEND

# Folded into the nested ``engine`` object rather than published flat. Kept as a
# set (not just a comment) so the coverage test can account for them.
_ENGINE_FIELDS = frozenset({"engine_channel", "engine_vllm_version", "engine_image"})

# Folded into the nested ``layout_notice`` object (#286): the boot reconcile's
# operator-visible outcome, ``null`` when there is nothing to say.
_LAYOUT_NOTICE_FIELDS = frozenset({"layout_notice_level", "layout_notice"})

# Deliberately withheld from the models API.
#
# ``updated_at`` and ``prior_status`` are bookkeeping for the GC sweep and the
# crash-restart sweep respectively; neither is an operator-facing fact about the
# model.
_PRIVATE_FIELDS = frozenset(
    {
        "updated_at",
        "prior_status",
    }
)

# Capability flags are TRI-state, not boolean: 1 = operator said yes, 0 =
# operator said no, NULL = nobody has said. The third state is load-bearing --
# see the comment on ``ModelRow`` in app/db/repos/models.py and
# app/chat2/catalog.py, which only auto-detects ``supports_vision`` from the
# on-disk HF config while the column is NULL. ``dataclasses.asdict`` hands these
# back as the raw ``int | None`` SQLite gave them (1 / 0 / None); ``_tristate``
# is the one place that turns them into real JSON booleans without collapsing
# the NULL state, so every consumer of these two functions gets the same
# ``true`` / ``false`` / ``null`` contract.
_CAPABILITY_FIELDS = frozenset(
    {
        "supports_tools",
        "supports_vision",
        "supports_reasoning",
    }
)

# Plain stored booleans (0/1 in SQLite) published as real JSON booleans.
_BOOL_FIELDS = frozenset({"dp_affinity_enabled", "prompt_shaping"})


def _tristate(value: int | None) -> bool | None:
    """Map a raw 1/0/NULL capability column onto true/false/null.

    Deliberately not ``bool(value)`` -- that reads NULL as ``False`` and erases
    "nobody has said" into "operator said no", which is precisely the
    distinction ``app/chat2/catalog.py`` depends on to auto-detect vision.
    """
    return None if value is None else bool(value)


def _backend_of(row: ModelRow) -> str:
    """``backend``, never NULL.

    ``_decode_row`` already applies ``DEFAULT_BACKEND`` on the way out of
    SQLite, so in production this is a no-op. It is repeated here because the
    UI's own ``backend ?? "vllm"`` fallback is exactly what made the missing key
    look harmless for two migrations, and the serialiser is the last place that
    can guarantee the client never has to guess. D6: NULL means vLLM.
    """
    return row.backend or DEFAULT_BACKEND


def engine_error_of(backend: str, version: str | None = None) -> str | None:
    """``None`` when the engine (at the pinned module ``version``) is installed; else why the
    model cannot be loaded."""
    from app.runtime.backends import registry

    return registry.engine_error(backend, version)


def thinking_policy_supported_for(row: ModelRow, hf_cache_dir: Path | None) -> bool | None:
    """Does the chat template branch on ``enable_thinking``?

    Read from the HF cache on the GET/list path only, never per proxied request.
    ``None`` when the template cannot be read (or no cache dir is known), so the
    UI can tell "no" from "cannot tell".
    """
    if hf_cache_dir is None:
        return None
    template = read_hf_chat_template(hf_cache_dir, row.hf_config_repo or row.hf_repo)
    if template is None:
        return None
    return chat_template_suggests_reasoning(template)


def _serialise(
    row: ModelRow,
    hf_cache_dir: Path | None = None,
    token_counting: dict[str, str | None] | None = None,
) -> dict[str, Any]:
    """Everything ``ModelRow`` carries, minus ``_PRIVATE_FIELDS``.

    The engine pin is presented as a nested object (``None`` until a channel is
    pinned) rather than three flat columns -- the shape the frontend already
    reads -- and the three ``supports_*`` columns are coerced through
    ``_tristate`` so the tri-state survives the trip to JSON. ``model_detail``
    and ``model_summary`` are both thin wrappers around this so the two routes
    can never again disagree about what a model row contains -- see the module
    docstring (#237).
    """
    body = {
        k: v
        for k, v in dataclasses.asdict(row).items()
        if k not in _PRIVATE_FIELDS and k not in _ENGINE_FIELDS and k not in _LAYOUT_NOTICE_FIELDS
    }
    body["backend"] = _backend_of(row)
    # A row whose engine module is not installed stays readable, with the reason; a load of
    # it is refused.
    body["engine_error"] = engine_error_of(body["backend"], row.engine_module_version)
    for name in _CAPABILITY_FIELDS:
        body[name] = _tristate(getattr(row, name))
    for name in _BOOL_FIELDS:
        body[name] = bool(getattr(row, name))
    body["thinking_policy_supported"] = thinking_policy_supported_for(row, hf_cache_dir)
    body["layout_notice"] = (
        {"level": row.layout_notice_level, "message": row.layout_notice}
        if row.layout_notice_level and row.layout_notice
        else None
    )
    # O4: whether an isolated key can use this model (its backend salts the prefix cache).
    body["cache_isolation"] = cache_isolation(row)
    # #343: a bare bundled pin has no channel, so ``engine`` stays null for it;
    # the version is published flat as well so the UI can show which install a
    # model runs on.
    body["engine_vllm_version"] = row.engine_vllm_version
    body["engine"] = (
        None
        if not row.engine_channel
        else {
            "channel": row.engine_channel,
            "vllm_version": row.engine_vllm_version,
            "image": row.engine_image,
        }
    )
    # #369: how this model's tokens are counted right now. Runtime state held by the
    # proxy's tokenizer cache, not a column; null until the model's first count.
    body["token_counting"] = token_counting
    return body


def model_summary(
    row: ModelRow,
    hf_cache_dir: Path | None = None,
    token_counting: dict[str, str | None] | None = None,
) -> dict[str, Any]:
    """One row of ``GET /api/models``.

    Field-for-field identical to ``model_detail`` -- see the module docstring
    for why the two used to diverge and why that was a bug, not a design.
    """
    return _serialise(row, hf_cache_dir, token_counting)


def model_detail(
    row: ModelRow,
    hf_cache_dir: Path | None = None,
    token_counting: dict[str, str | None] | None = None,
) -> dict[str, Any]:
    """The body of ``GET /api/models/{id}``."""
    return _serialise(row, hf_cache_dir, token_counting)
