"""A stand-in for lmw's engine module routes (lmw/src/modules/api.rs), served through
``lmw_internal._transport``."""

from __future__ import annotations

import json
from typing import Any

import httpx

from app.system import lmw_internal

CAPS = {
    "name": "strata-like",
    "display_name": "Strata Like",
    "supports_tensor_parallel": False,
    "supports_pipeline_parallel": False,
    "max_gpus": 1,
    "openai_paths": ["/v1/chat/completions", "/v1/models"],
    "health_path": "/ping",
    "metrics_path": None,
    "supports_request_priority": False,
    "supports_lora": False,
    "supports_vision": False,
    "needs_local_model_path": False,
    "supports_version_pin": False,
    "env_prefixes": [],
    "env_exact": [],
    "vram_cap_fraction": None,
    "supports_data_parallel": False,
    "cached_tokens_reporting": "usage",
    "kv_block_size_in_metrics": False,
    "honours_cache_salt": False,
    "health_means_ready": True,
    "telemetry": "engine_prometheus",
}


def entry(
    mid: str = "strata-like",
    version: str = "1.0.0",
    *,
    launch: str = "template",
    prerelease: bool = False,
    source: str = "data",
    form: str | None = "folder",
    trust: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": mid,
        "display_name": mid,
        "version": version,
        "prerelease": prerelease,
        "content_hash": "sha256:00",
        "source": source,
        "launch": launch,
        "form": form if launch == "template" else None,
        "capabilities": {**CAPS, "name": mid},
        "settings": [{"name": "slots", "kind": "int", "default": 4}],
        "behaviours": [],
        "metrics": None,
        "trust": trust
        or {
            "state": "bundled" if source == "bundled" else "unsigned",
            "key_id": None,
            "key_name": None,
        },
    }


class FakeModules:
    """Answers the three module routes; records every request."""

    def __init__(self, valid: list[dict[str, Any]], invalid: list[dict[str, Any]] | None = None):
        self.valid = valid
        self.invalid = invalid or []
        self.requests: list[tuple[str, str, Any]] = []
        self.down = False
        self.allow_unsigned = False
        self.revocation: dict[str, Any] = {"serial": 0, "source": "bundled"}

    def listing(self) -> dict[str, Any]:
        return {
            "generation": 1,
            "instance": "x",
            "allow_unsigned": self.allow_unsigned,
            "revocation": self.revocation,
            "valid": self.valid,
            "invalid": self.invalid,
        }

    def handler(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("refused")
        path = request.url.path.removeprefix("/internal/v1/")
        body = json.loads(request.content) if request.content else None
        query = request.url.query.decode()
        self.requests.append((request.method, f"{path}?{query}" if query else path, body))
        if path == "modules" and request.method == "GET":
            return httpx.Response(200, json=self.listing())
        parts = path.split("/")
        if len(parts) == 3 and parts[0] == "modules" and request.method == "POST":
            if parts[2] == "validate-settings":
                values = body["engine_settings"]
                bad = [
                    {"name": k, "reason": "must be an integer"}
                    for k, v in values.items()
                    if k == "slots" and not isinstance(v, int)
                ]
                if bad:
                    return httpx.Response(
                        422, json={"detail": "invalid engine_settings", "errors": bad}
                    )
                return httpx.Response(200, json={"engine_settings": {"slots": 4, **values}})
            if parts[2] == "plan":
                ctx = body["context"]
                argv = ["/mod/bin/serve", "--port", str(ctx["port"]), "--host", ctx["host"]]
                argv += ["--slots", str(body["engine_settings"].get("slots", 4))]
                for k, v in sorted(body["model_settings"].items()):
                    argv += [f"--{k}", str(v)]
                return httpx.Response(200, json={"argv": argv, "env": {"A": "1"}, "image": None})
        return httpx.Response(404, json={"detail": "unknown module"})


def install(monkeypatch: Any, fake: FakeModules) -> None:
    """Point lmw_internal at ``fake`` (no VW_BEHIND_LMW needed for the blocking calls)."""
    monkeypatch.setattr(lmw_internal, "_url", "http://lmw.test")
    monkeypatch.setattr(lmw_internal, "_secret", "s")
    monkeypatch.setattr(lmw_internal, "_transport", httpx.MockTransport(fake.handler))


def use_listing(monkeypatch: Any, fake: FakeModules) -> None:
    """Puts ``fake``'s listing into the registry the way ``refresh_modules`` does, restored
    after the test."""
    from app.runtime.backends import registry

    picked = registry._pick_modules(fake.listing())
    monkeypatch.setattr(registry, "_MODULES", picked.default)
    monkeypatch.setattr(registry, "_MODULE_VERSIONS", picked.versions)
    monkeypatch.setattr(registry, "_RELEASED", picked.released)
