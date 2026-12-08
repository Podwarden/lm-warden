"""Say why a model cannot be served, and what to call instead (#349).

A /v1 request that names a model LM Warden cannot serve used to get a bare 404
("no model behind alias ... is loaded") answered before any history row existed.
Coding agents feed that text back to the model, so it now names the state, the
closest name this key may call, and the models and aliases it may call right
now. The structured version rides in an ``lmw`` object next to the protocol's
own error.

Two rules shape everything here:

* No disclosure. Only models the key may call are listed or suggested, and a
  name the key may not call is answered exactly as an unknown one: its state
  (pulled, failed, loading ...) is never revealed.
* No silent substitution. The answer suggests; it never serves another model.
  Automatic fallback is what an operator-defined alias is for.

``ModelUnavailable`` is a plain Exception rather than an HTTPException on
purpose: the per-route error wrappers turn an HTTPException into a message-only
envelope, which would drop the ``lmw`` object. One app-level handler
(``handle``) renders it in the dialect of the route that raised it.
"""

from __future__ import annotations

import difflib
import logging
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from starlette.responses import JSONResponse

from app.proxy.auth import token_allows
from app.proxy.model_cache import all_aliases, all_models
from app.proxy.request_id import REQUEST_ID_HEADER, SHAPING_HEADER

if TYPE_CHECKING:
    from fastapi import Request
    from starlette.responses import Response

    from app.db.repos.model_aliases import AliasRow
    from app.db.repos.models import ModelRow
    from app.db.repos.tokens import TokenRow

logger = logging.getLogger(__name__)

#: What ``request_history.finish_reason`` records for these refusals.
HISTORY_OUTCOME = "model_unavailable"

#: Clients show only ``message``, some log it: keep it short. The full list is in ``lmw``.
MESSAGE_MAX = 500

_DEFAULT_LOAD_RETRY_S = 30
_DOWNLOAD_RETRY_S = 60
_UNLOAD_RETRY_S = 15
_RETRY_MIN_S, _RETRY_MAX_S = 5, 300

# state -> (HTTP status, OpenAI error code)
_STATES: dict[str, tuple[int, str]] = {
    "unknown": (404, "model_not_found"),
    "registered": (404, "model_not_loaded"),
    "pulled": (404, "model_not_loaded"),
    "alias_no_target": (404, "model_not_loaded"),
    "downloading": (503, "model_loading"),
    "loading": (503, "model_loading"),
    "unloading": (503, "model_loading"),
    "failed": (503, "model_failed"),
    "not_running": (503, "model_unavailable"),
}


class ModelUnavailable(Exception):  # noqa: N818 -- a refusal answer, not an error condition
    def __init__(
        self,
        state: str,
        message: str,
        lmw: dict[str, Any],
        *,
        retry_after_s: int | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.state = state
        self.status, self.code = _STATES[state]
        self.message = message
        self.lmw: dict[str, Any] = {"model_status": state, **lmw}
        if retry_after_s is not None:
            self.lmw["retry_after_s"] = retry_after_s
        self.retry_after_s = retry_after_s
        self.request_id = request_id


# -- who may call what -----------------------------------------------------------------


def _by_id(models: list[ModelRow]) -> dict[str, ModelRow]:
    return {m.id: m for m in models}


def may_see(token: TokenRow, name: str, alias: AliasRow | None, models: list[ModelRow]) -> bool:
    """Whether ``name`` is visible to the key at all (before any state is told).

    A model: its served name is on the key's allow-list. An alias: the alias name
    OR the served name of one of its targets is (D4d)."""
    if token_allows(token, name):
        return True
    if alias is None:
        return False
    by_id = _by_id(models)
    return any(
        (m := by_id.get(t)) is not None and token_allows(token, m.served_model_name)
        for t in alias.targets
    )


def _capabilities(settings: Any, row: ModelRow) -> dict[str, bool]:  # noqa: ANN401
    try:
        from app.chat2.catalog import _info

        info = _info(settings, row)
        return {
            "tools": info.supports_tools,
            "vision": info.supports_vision,
            "thinking": info.supports_reasoning,
        }
    except Exception:  # noqa: BLE001 -- advisory detail never breaks the refusal
        return {
            "tools": bool(row.supports_tools),
            "vision": bool(row.supports_vision),
            "thinking": bool(row.supports_reasoning),
        }


def available_to(
    request: Request,
    token: TokenRow,
    models: list[ModelRow],
    aliases: list[AliasRow],
) -> list[dict[str, Any]]:
    """The models and aliases ``token`` may call right now, as /v1/models lists them."""
    from app.models.context_window import effective_context_window
    from app.proxy.aliases import first_loaded_target

    settings = request.app.state.settings
    sup = getattr(request.app.state, "supervisor", None)
    alias_names = {a.name for a in aliases if a.enabled}

    def entry(name: str, row: ModelRow, resolves_to: str | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {"name": name}
        if resolves_to is not None:
            out["resolves_to"] = resolves_to
        out["context_length"] = effective_context_window(settings, sup, row)
        out["capabilities"] = _capabilities(settings, row)
        return out

    listed = [
        entry(m.served_model_name, m)
        for m in models
        if m.status == "loaded"
        and m.served_model_name not in alias_names
        and token_allows(token, m.served_model_name)
    ]
    for alias in aliases:
        if not alias.enabled:
            continue
        target = first_loaded_target(alias, models)
        if target is None:
            continue
        if token_allows(token, alias.name) or token_allows(token, target.served_model_name):
            listed.append(entry(alias.name, target, target.served_model_name))
    return listed


def suggest(name: str, candidates: list[str]) -> str | None:
    """The one candidate closest to ``name`` (edit-distance ratio or shared prefix)."""
    if not name or not candidates:
        return None
    lowered = name.lower()
    best: tuple[float, str] | None = None
    for cand in candidates:
        c = cand.lower()
        ratio = difflib.SequenceMatcher(None, lowered, c).ratio()
        prefix = len(_common_prefix(lowered, c))
        # A prefix shared by at least 5 chars and half the asked name is a family match
        # ("qwen3.8-27b" -> "qwen3.8-flash-next-q2-0") even when the lengths differ a lot.
        score = max(ratio, 0.6 + 0.01 * prefix if prefix >= 5 and prefix * 2 >= len(lowered) else 0)
        if score >= 0.6 and (best is None or score > best[0]):
            best = (score, cand)
    return best[1] if best else None


def _common_prefix(a: str, b: str) -> str:
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return a[:n]


# -- the answer ------------------------------------------------------------------------


def _format_eta(seconds: float) -> str:
    if seconds < 45:
        return "under a minute"
    return f"about {max(1, round(seconds / 60))} min"


def _clock(updated_at: str | None) -> str | None:
    """``HH:MM UTC`` from the row's ``updated_at`` (SQLite UTC text)."""
    if not updated_at:
        return None
    try:
        return datetime.fromisoformat(updated_at.replace("Z", "")).strftime("%H:%M UTC")
    except ValueError:
        return None


async def _load_eta_s(request: Request, model: ModelRow) -> float | None:
    """Seconds left of a load, from the usual load time of this very config minus the time
    already spent. None when there is no history: nothing is invented. Behind lmw both come
    from lmw's progress snapshot (none when lmw cannot answer)."""
    from app.runtime.lmw_supervisor import behind_lmw

    if behind_lmw(getattr(request.app.state, "supervisor", None)):
        from app.system import lmw_internal

        try:
            snap = await lmw_internal.load_progress(model.id)
        except lmw_internal.Unavailable:
            return None
        usual = (snap or {}).get("usual_total_s")
        elapsed = (snap or {}).get("elapsed_s")
        if not isinstance(usual, int | float) or not isinstance(elapsed, int | float):
            return None
        left = float(usual) - max(0.0, float(elapsed))
        return left if left > 0 else None
    registry = getattr(request.app.state, "load_progress", None)
    tracker = registry.get(model.id) if registry is not None else None
    usual = getattr(tracker, "usual_total_s", None)
    if tracker is None or usual is None:
        return None
    left = usual - max(0.0, time.monotonic() - tracker.started_at)
    return left if left > 0 else None


def _tail(name_list: list[str], head: str, tail_fmt: str) -> str:
    """``head`` + as many names as fit under MESSAGE_MAX together with ``tail_fmt``."""
    shown = list(name_list)
    while True:
        extra = len(name_list) - len(shown)
        names = ", ".join(shown) + (f" and {extra} more" if extra else "")
        text = head + names + tail_fmt
        if len(text) <= MESSAGE_MAX or not shown:
            return text
        shown.pop()


def _compose(base: str, did_you_mean: str | None, names: list[str]) -> str:
    lead = base
    if did_you_mean:
        lead += f" Did you mean '{did_you_mean}'?"
    if not names:
        text = f"{lead} No model is loaded for this key right now. See GET /v1/models."
    else:
        text = _tail(names, f"{lead} This key can call: ", ". See GET /v1/models.")
    return text[:MESSAGE_MAX]


async def explain(
    request: Request, token: TokenRow, name: str, *, model: ModelRow | None = None
) -> ModelUnavailable:
    """The answer for ``name``, and the history row that records it.

    ``model`` is the row the caller already resolved to (an alias's first loaded target
    whose engine is not running); without it the row is looked up by ``name``."""
    cache = getattr(request.app.state, "model_cache", None)
    db_path = request.app.state.settings.db_path
    models = await all_models(cache, db_path)
    aliases = await all_aliases(cache, db_path)
    alias = next((a for a in aliases if a.name == name and a.enabled), None)
    if model is None:
        model = next((m for m in models if m.served_model_name == name), None)
    else:
        alias = None
    available = available_to(request, token, models, aliases)
    names = [a["name"] for a in available]
    lmw: dict[str, Any] = {"available": available}
    retry: int | None = None
    row_id = ""

    if not may_see(token, name, alias, models):
        state = "unknown"  # an allow-list refusal is indistinguishable from this
    elif alias is not None:
        state = "alias_no_target"
        by_id = _by_id(models)
        targets = [
            {"name": m.served_model_name, "status": m.status}
            for t in alias.targets
            if (m := by_id.get(t)) is not None
        ]
        lmw["alias_targets"] = targets
        listing = ", ".join(f"{t['name']} ({t['status']})" for t in targets) or "none"
        base = f"Alias '{name}' has no loaded target (targets: {listing})."
        return _finish(request, token, name, row_id, "alias_no_target", base, None, names, lmw)
    elif model is None:
        state = "unknown"
    else:
        row_id = model.id
        state = {
            "registered": "registered",
            "pulled": "pulled",
            "pulling": "downloading",
            "loading": "loading",
            "unloading": "unloading",
            "failed": "failed",
            "loaded": "not_running",
        }.get(model.status, "pulled")
        if state == "registered":
            base = f"Model '{name}' is registered but not downloaded; an operator can download it."
        elif state == "pulled":
            base = f"Model '{name}' is downloaded but not loaded; an operator can load it."
        elif state == "downloading":
            retry = _DOWNLOAD_RETRY_S
            pct = None
            if model.pulled_total:
                pct = max(0, min(100, int(model.pulled_bytes * 100 / model.pulled_total)))
                lmw["download_percent"] = pct
            base = f"Model '{name}' is downloading" + (f" ({pct}%)." if pct is not None else ".")
        elif state == "loading":
            eta = await _load_eta_s(request, model)
            if eta is not None:
                lmw["eta_s"] = round(eta)
                retry = max(_RETRY_MIN_S, min(_RETRY_MAX_S, round(eta)))
                base = f"Model '{name}' is loading; ready in {_format_eta(eta)}."
            else:
                retry = _DEFAULT_LOAD_RETRY_S
                base = f"Model '{name}' is loading."
        elif state == "unloading":
            retry = _UNLOAD_RETRY_S
            base = f"Model '{name}' is being unloaded."
        elif state == "failed":
            at = _clock(model.updated_at)
            base = f"Model '{name}' failed to load" + (f" at {at}." if at else ".")
        else:
            base = f"Model '{name}' is marked loaded but its engine is not running."
        return _finish(request, token, name, row_id, state, base, retry, names, lmw)

    base = f"Model '{name}' does not exist on this server."
    return _finish(request, token, name, row_id, "unknown", base, None, names, lmw)


def _finish(
    request: Request,
    token: TokenRow,
    name: str,
    row_id: str,
    state: str,
    base: str,
    retry: int | None,
    names: list[str],
    lmw: dict[str, Any],
) -> ModelUnavailable:
    # Only a name that serves nothing gets a suggestion: any other state names a model
    # that exists, and the right answer for it is its state.
    suggestion = suggest(name, names) if state in ("unknown", "alias_no_target") else None
    message = _compose(base, suggestion, names)
    request_id = uuid4().hex
    _record(request, token, name, row_id, request_id)
    return ModelUnavailable(state, message, lmw, retry_after_s=retry, request_id=request_id)


def _record(request: Request, token: TokenRow, name: str, row_id: str, request_id: str) -> None:
    """A history row for the refusal, so the key's page shows it. Never raises."""
    try:
        from app.proxy.request_registry import LiveRequest, finished_record
        from app.utils.client_ip import client_ip

        history = getattr(request.app.state, "request_history", None)
        if history is None:
            return
        now = time.monotonic()
        req = LiveRequest(
            id=request_id,
            token_id=token.id,
            token_name=token.name,
            client_ip=client_ip(request),
            model=name,
            model_row_id=row_id,
            path=request.url.path,
            prompt_tokens=0,
            max_model_len=None,
            started_monotonic=now,
            started_iso=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            phase="blocked",
        )
        req.finish_reason = HISTORY_OUTCOME
        history.record(finished_record(req, now=now))
    except Exception:  # noqa: BLE001 -- bookkeeping must never change the answer
        logger.debug("model_unavailable: could not record the refusal", exc_info=True)


# -- rendering -------------------------------------------------------------------------


def _is_anthropic(request: Request) -> bool:
    return request.url.path.startswith("/v1/messages")


def render(request: Request, exc: ModelUnavailable) -> JSONResponse:
    headers = {SHAPING_HEADER: "none"}  # refused before the shaping stage: nothing was shaped
    if exc.retry_after_s is not None:
        headers["Retry-After"] = str(exc.retry_after_s)
    if exc.request_id:
        headers[REQUEST_ID_HEADER] = exc.request_id
    if _is_anthropic(request):
        kind = "overloaded_error" if exc.status == 503 else "not_found_error"
        body: dict[str, Any] = {
            "type": "error",
            "error": {"type": kind, "message": exc.message},
            "lmw": exc.lmw,
        }
    else:
        body = {
            "error": {
                "message": exc.message,
                "type": "invalid_request_error",
                "code": exc.code,
                "param": "model",
            },
            "lmw": exc.lmw,
        }
    return JSONResponse(body, status_code=exc.status, headers=headers)


async def handle(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, ModelUnavailable)
    return render(request, exc)
