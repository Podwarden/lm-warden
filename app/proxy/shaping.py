"""Prompt-shaping stage (#363).

One ordered pass over the final chat body: thinking policy, alias params, Inkling
effort, prompt diet. Each rule is fail-open: an exception skips that rule (the serialised body
stays as it was before it) and later rules still run. The body is re-serialised
only when a rule changed it, with default separators, exactly as the inline
blocks in routes.py did.
"""

from __future__ import annotations

import copy
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from app.proxy.alias_overrides import apply_alias_params
from app.proxy.prompt_diet import apply_diet, parse_diet
from app.proxy.request_id import SHAPING_HEADER
from app.proxy.thinking_policy import (
    apply_inkling_reasoning_effort,
    apply_thinking_off,
    apply_thinking_on,
    effective_policy,
)

logger = logging.getLogger(__name__)

Category = Literal["policy", "cache"]


def request_opted_out(headers: Mapping[str, str]) -> bool:
    """The request carries ``X-LMW-Prompt-Shaping: off`` (a header only, never a body field)."""
    # items() on Starlette Headers yields every duplicate; any "off" among them wins.
    name = SHAPING_HEADER.lower()
    return any(k.lower() == name and str(v).strip().lower() == "off" for k, v in headers.items())


def resolve_opt_out(
    *,
    install_on: bool,
    model_on: bool,
    key_admin_off: bool,
    key_holder_off: bool,
    request_off: bool,
) -> str | None:
    """Why optional (cache) shaping is off for this request, or None. Any off wins."""
    if not install_on:
        return "off:install"
    if not model_on:
        return "off:model"
    if key_admin_off or key_holder_off:
        return "off:key"
    if request_off:
        return "off:request"
    return None


@dataclass(frozen=True)
class ShapeContext:
    token: Any
    model: Any
    alias: Any
    opt_out: str | None


@dataclass(frozen=True)
class RuleOutcome:
    changed: bool
    extra: dict[str, Any] = field(default_factory=dict)
    # A replacement document: shape() adopts it (and re-serialises) when set.
    body_json: dict[str, Any] | None = None


@dataclass(frozen=True)
class Rule:
    name: str
    version: int
    category: Category
    apply: Callable[[dict[str, Any], ShapeContext], RuleOutcome]
    # Whether the rule may change what the cache chain reads (tools, messages /
    # prompt, cache_salt). Only then does routes.py build a second chain to tell
    # whether Prompt Lens can keep its marks.
    touches_chain: bool = False


@dataclass
class ShapeRecord:
    rules: list[str] = field(default_factory=list)
    cache_rules: list[str] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)
    diet: str | None = None
    thinking_forced_off: bool = False
    # An applied rule declared touches_chain (not part of the stored JSON).
    chain_touched: bool = False

    def json(self) -> str | None:
        if not self.rules and not self.skipped:
            return None
        return json.dumps(
            {"rules": self.rules, "cache_rules": self.cache_rules, "skipped": self.skipped}
        )


@dataclass(frozen=True)
class ShapeResult:
    body: bytes
    body_json: dict[str, Any]
    record: ShapeRecord


def _thinking(body_json: dict[str, Any], ctx: ShapeContext) -> RuleOutcome:
    policy = effective_policy(
        getattr(ctx.token, "thinking_policy", None),
        getattr(ctx.model, "thinking_policy", None),
        getattr(ctx.alias, "thinking_policy", None),
    )
    if policy == "off":
        changed = bool(apply_thinking_off(body_json))
        # Flag set for every chat body under an effective "off", even when the
        # body already carried enable_thinking=false (translated bodies do).
        forced = isinstance(body_json.get("messages"), list)
        return RuleOutcome(changed, {"forced_off": forced})
    if policy == "on":
        return RuleOutcome(bool(apply_thinking_on(body_json)))
    return RuleOutcome(False)


def _alias_params(body_json: dict[str, Any], ctx: ShapeContext) -> RuleOutcome:
    alias = ctx.alias
    if alias is not None and alias.params:
        return RuleOutcome(bool(apply_alias_params(body_json, alias.params)))
    return RuleOutcome(False)


def _inkling_effort(body_json: dict[str, Any], ctx: ShapeContext) -> RuleOutcome:
    # Inkling has no thinking switch: map chat_template_kwargs.enable_thinking=false
    # (set by the client, the thinking policy, an alias, or the /v1/messages and
    # /v1/responses translations; chat2 reaches this route too) to
    # reasoning_effort="none". An explicit effort is kept.
    return RuleOutcome(
        bool(apply_inkling_reasoning_effort(body_json, getattr(ctx.model, "hf_repo", None)))
    )


def _diet(body_json: dict[str, Any], ctx: ShapeContext) -> RuleOutcome:
    diet = parse_diet(getattr(ctx.token, "prompt_diet", None))
    if diet is None:
        return RuleOutcome(False)
    # Works on a copy, so a diet that raises halfway leaves body_json untouched;
    # the copy is adopted only when it cut something.
    trial = copy.deepcopy(body_json)
    cut = apply_diet(trial, diet)
    if cut is None:
        return RuleOutcome(False)
    return RuleOutcome(True, {"diet": cut.json()}, body_json=trial)


THINKING = Rule("thinking/1", 1, "policy", _thinking)
ALIAS_PARAMS = Rule("alias-params/1", 1, "policy", _alias_params)
INKLING_EFFORT = Rule("inkling-effort/1", 1, "policy", _inkling_effort)
DIET = Rule("diet/1", 1, "policy", _diet, touches_chain=True)

RULES: tuple[Rule, ...] = (THINKING, ALIAS_PARAMS, INKLING_EFFORT, DIET)


def shape(
    body: bytes,
    body_json: dict[str, Any],
    ctx: ShapeContext,
    rules: Sequence[Rule] = RULES,
) -> ShapeResult:
    record = ShapeRecord()
    for rule in rules:
        if rule.category == "cache" and ctx.opt_out:
            record.skipped.append({"rule": rule.name, "why": ctx.opt_out})
            continue
        try:
            out = rule.apply(body_json, ctx)
            if out.extra.get("forced_off"):
                record.thinking_forced_off = True
            if not out.changed:
                continue
            if out.body_json is not None:
                body_json = out.body_json
            new_body = json.dumps(body_json).encode()
            if "diet" in out.extra:
                record.diet = out.extra["diet"]
            body = new_body
        except Exception:
            logger.debug("shaping rule %s: could not apply, skipping", rule.name, exc_info=True)
            record.skipped.append({"rule": rule.name, "why": "error"})
            # Roll back any partial edits the failed rule made to body_json.
            body_json = json.loads(body)
            continue
        record.rules.append(rule.name)
        if rule.touches_chain:
            record.chain_touched = True
        if rule.category == "cache":
            record.cache_rules.append(rule.name)
    return ShapeResult(body, body_json, record)


def header_value(record: ShapeRecord, opt_out: str | None) -> str:
    """``X-LMW-Prompt-Shaping``: the cache rules applied, else the opt-out reason, else "none".

    Rule names only, never content. Policy rules are not listed: they are the deployment's
    own settings, not optional shaping."""
    if record.cache_rules:
        return ",".join(record.cache_rules)
    return opt_out or "none"
