"""GET /v1/models, pinned against today's Python (``app/proxy/routes.py:4288-4376``).

Only loaded models the key may call are listed (``4300-4306``), then each enabled alias with a
loaded target the key may call by the alias name OR the target's served name (``4311-4320``),
under the alias name with the target's very fields (``4374-4375``). An entry is ``id``,
``object``, ``owned_by`` (``4348-4352``), ``max_model_len`` when a window is known
(``4362-4364``), ``warden`` only with a stress record (``4365-4367``), and
``lmw_cache_isolation`` for an isolated key (``4368-4372``).

Robust to the server's other rows: ``contract-v1-notok`` (test_count_tokens.py) and the
``contract-state-*`` rows (test_unavailable.py) end every module unloaded, and an unloaded row
is never listed.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.contract.conftest import needs_lmw
from tests.contract.v1.harness import (
    ALIAS_NAME,
    MODEL_NAME,
    DataPlane,
    Key,
    allow_models,
    call,
    make_key,
)

pytestmark = [pytest.mark.contract, needs_lmw]

#: contract-v1's entry (routes.py:4348-4352). The fake's snapshot has an empty config.json, so
#: no context window is known and ``max_model_len`` is absent (4380-4382); no stress run, so
#: no ``warden`` block (4383-4385).
MODEL_ENTRY: dict[str, Any] = {"id": MODEL_NAME, "object": "model", "owned_by": "vllm-warden"}
#: The alias: its target's entry under the alias name (routes.py:4374-4375).
ALIAS_ENTRY: dict[str, Any] = {**MODEL_ENTRY, "id": ALIAS_NAME}


def _models(dp: DataPlane, key: Key) -> dict[str, Any]:
    r = call(dp, "GET", "/v1/models", headers=key.headers)
    assert r.status_code == 200, (r.status_code, r.text)
    assert r.headers["content-type"] == "application/json", r.headers
    body: dict[str, Any] = r.json()
    return body


def test_models_payload(dp: DataPlane) -> None:
    body = _models(dp, make_key(dp, "models payload"))
    assert body == {"object": "list", "data": [MODEL_ENTRY, ALIAS_ENTRY]}, body


def test_models_key_filter(dp: DataPlane) -> None:
    # A key allowed the alias only: contract-v1 is not listed under its own name, the alias is.
    key = make_key(dp, "models alias only")
    allow_models(dp, key, [ALIAS_NAME])
    body = _models(dp, key)
    assert body == {"object": "list", "data": [ALIAS_ENTRY]}, body


#: app/proxy/routes.py:4368-4372: contract-v1 is launched as the built-in vllm backend
#: (kv_scope.py:145-152), which honours cache_salt (app/runtime/backends/vllm/__init__.py:51).
ISOLATION = "isolated"


def test_models_isolated_key_field(dp: DataPlane) -> None:
    key = make_key(dp, "models isolated", kv_isolation="isolated")
    body = _models(dp, key)
    want = [{**e, "lmw_cache_isolation": ISOLATION} for e in (MODEL_ENTRY, ALIAS_ENTRY)]
    assert body == {"object": "list", "data": want}, body
