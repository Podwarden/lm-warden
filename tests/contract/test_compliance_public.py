"""The public compliance page through the front door (issue #376), on either target.

The LM Warden OS console shows a QR code for ``<web base>/compliance`` once
``GET /api/compliance/public`` answers 200. Through the public port, logged out:
``/compliance`` sends the browser to the UI page, the page carries the UI's headers, and the
data answers 404 with no summary and 200 with one.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from app.webui.mount import UI_CSP, UI_PERMISSIONS_POLICY
from tests.contract.conftest import Server, contract_target, start_server

API_CSP = "default-src 'none'; frame-ancestors 'none'; sandbox"
DOC = {
    "notice": "Prepared by the vendor; not an audit.",
    "statements": [{"id": "disk", "title": "Disk encryption", "text": "<b>Encrypted.</b>"}],
}


@pytest.fixture(scope="module")
def with_summary(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Server]:
    doc_dir = tmp_path_factory.mktemp("compliance").resolve()
    path = doc_dir / "summary.json"
    path.write_text(json.dumps(DOC), encoding="utf-8")
    env = {"LM_COMPLIANCE_SUMMARY_PATH": str(path)}
    with start_server(contract_target(), tmp_path_factory, env) as s:
        yield s


def _get(base: str, path: str) -> httpx.Response:
    return httpx.get(base + path, follow_redirects=False, timeout=30.0)


def test_compliance_redirects_to_the_ui_page(client: httpx.Client) -> None:
    r = client.get("/compliance")
    assert r.status_code == 307
    assert r.headers["location"] == "/ui/compliance/"
    assert r.headers["content-security-policy"] == API_CSP
    assert r.headers["x-frame-options"] == "DENY"


def test_the_page_carries_the_ui_headers_logged_out(client: httpx.Client) -> None:
    r = client.get("/ui/compliance/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert r.headers["content-security-policy"] == UI_CSP
    assert r.headers["permissions-policy"] == UI_PERMISSIONS_POLICY
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["x-frame-options"] == "DENY"
    assert r.headers["referrer-policy"] == "strict-origin-when-cross-origin"


def test_no_summary_is_404_logged_out(client: httpx.Client) -> None:
    r = client.get("/api/compliance/public")
    assert r.status_code == 404
    assert r.json() == {"detail": {"error_code": "no_statement"}}
    assert r.headers["content-security-policy"] == API_CSP
    assert "set-cookie" not in r.headers


def test_a_summary_is_200_logged_out(with_summary: Server) -> None:
    r = _get(with_summary.base_url, "/api/compliance/public")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/json"
    assert r.headers["content-security-policy"] == API_CSP
    assert "set-cookie" not in r.headers
    assert r.json() == {
        "sections": [
            {
                "source": "os",
                "available": True,
                "notice": DOC["notice"],
                "statements": DOC["statements"],
            }
        ]
    }
    # The data dir and the summary's own path never appear.
    assert str(with_summary.data_dir) not in r.text
    assert "summary.json" not in r.text
    page = _get(with_summary.base_url, "/compliance")
    assert page.status_code == 307


def test_target_is_recorded(with_summary: Server) -> None:
    # Which front door answered (python or lmw): a sanity check that the module server
    # ran the target the session asked for.
    assert with_summary.which == contract_target()
    assert Path(with_summary.data_dir).is_dir()
