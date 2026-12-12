"""GET /api/compliance/public (issue #376): public, read-only, and 200 only when there is
something to show, because the LM Warden OS console shows its compliance QR code once this
answers 200.

  OS summary  LMW summary (paid builds only)    answer
  ok          -                                  200, the OS section
  ok          ok, paid                           200, the OS section then LM Warden's
  -           ok, paid                           200, LM Warden's section
  -           ok, community                      404 (a community build never shows it)
  -           -                                  404 no_statement
  broken      -                                  503 statement_unavailable (never 500)
"""

from __future__ import annotations

import dataclasses
import json
import socket
import sqlite3
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app import __version__
from tests.conftest import seed_admin_token

API = "/api/compliance/public"

OS_DOC = {
    "notice": "Prepared by the vendor; not an audit.",
    "statements": [
        {"id": "disk", "title": "Disk encryption", "text": "The data disk is encrypted."},
        {"id": "egress", "title": "Network", "text": "No outbound calls by default."},
    ],
}
LMW_DOC = {
    "notice": "Vendor-prepared evidence, not an assessment. No certification is claimed.",
    "statements": [{"id": "fips", "title": "FIPS 140-3", "text": "Not validated."}],
}

API_HEADERS = {
    "x-content-type-options": "nosniff",
    "referrer-policy": "strict-origin-when-cross-origin",
    "x-frame-options": "DENY",
    "content-security-policy": "default-src 'none'; frame-ancestors 'none'; sandbox",
}


@pytest.fixture
def make(
    tmp_path: Path,
    tmp_data_dir: Path,
    migrated_db_template: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Callable[..., TestClient]]:
    """``make(os=..., lmw=..., edition=...)``: an app whose OS summary path and LM Warden
    summary path hold ``os`` / ``lmw`` (a dict is written as JSON, a str or bytes as is,
    None leaves the file absent)."""
    import shutil

    from app.main import build_app

    opened: list[TestClient] = []

    def place(name: str, body: Any) -> Path:
        # A fresh directory per app: an earlier app's file must not linger.
        p = tmp_path / f"{name}{len(opened)}" / "summary.json"
        p.parent.mkdir()
        if body is None:
            return p
        if isinstance(body, dict):
            body = json.dumps(body)
        if isinstance(body, str):
            body = body.encode()
        p.write_bytes(body)
        return p

    def build(os: Any = None, lmw: Any = None, edition: str = "community") -> TestClient:
        monkeypatch.setenv("LM_COMPLIANCE_SUMMARY_PATH", str(place("os", os)))
        if not opened:
            shutil.copyfile(migrated_db_template, tmp_data_dir / "vllm-warden.db")
        c = TestClient(build_app())
        c.__enter__()
        opened.append(c)
        app = c.app
        app.state.settings = dataclasses.replace(  # type: ignore[attr-defined]
            app.state.settings,  # type: ignore[attr-defined]
            compliance_lmw_summary_path=place("lmw", lmw),
        )
        app.state.ext.edition = edition  # type: ignore[attr-defined]
        return c

    yield build
    for c in opened:
        c.__exit__(None, None, None)


def sections(r: Any) -> list[tuple[str, bool, list[str]]]:
    return [
        (s["source"], s["available"], [x["id"] for x in s["statements"]])
        for s in r.json()["sections"]
    ]


def test_settings_default_to_the_shipped_paths(make) -> None:
    from app.config import load_settings

    s = load_settings()
    assert isinstance(s.compliance_summary_path, Path)
    assert dataclasses.fields(s)  # a dataclass
    defaults = {f.name: f.default for f in dataclasses.fields(type(s))}
    assert defaults["compliance_summary_path"] == Path(
        "/usr/share/doc/lm-warden-os/compliance/public/summary.json"
    )
    assert defaults["compliance_lmw_summary_path"] == Path(
        "/usr/share/doc/lm-warden/compliance/public/summary.json"
    )


def test_the_env_names_the_os_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tmp_data_dir: Path
) -> None:
    from app.config import load_settings

    monkeypatch.setenv("LM_COMPLIANCE_SUMMARY_PATH", str(tmp_path / "s.json"))
    assert load_settings().compliance_summary_path == tmp_path / "s.json"
    monkeypatch.setenv("LM_COMPLIANCE_SUMMARY_PATH", "  ")
    assert load_settings().compliance_summary_path == Path(
        "/usr/share/doc/lm-warden-os/compliance/public/summary.json"
    )


def test_os_summary_alone(make) -> None:
    r = make(os=OS_DOC).get(API)
    assert r.status_code == 200
    body = r.json()
    assert body == {
        "sections": [
            {
                "source": "os",
                "available": True,
                "notice": OS_DOC["notice"],
                "statements": OS_DOC["statements"],
            }
        ]
    }


def test_paid_build_appends_lmw_after_the_os(make) -> None:
    for edition in ("enterprise", "vendor"):
        r = make(os=OS_DOC, lmw=LMW_DOC, edition=edition).get(API)
        assert r.status_code == 200
        assert sections(r) == [("os", True, ["disk", "egress"]), ("lmw", True, ["fips"])]
        assert r.json()["sections"][1]["notice"] == LMW_DOC["notice"]


def test_paid_build_without_an_os_summary_shows_lmw(make) -> None:
    r = make(lmw=LMW_DOC, edition="enterprise").get(API)
    assert r.status_code == 200
    assert sections(r) == [("lmw", True, ["fips"])]


def test_community_never_shows_lmw_statements(make) -> None:
    c = make(os=OS_DOC, lmw=LMW_DOC, edition="community")
    assert sections(c.get(API)) == [("os", True, ["disk", "egress"])]
    r = make(lmw=LMW_DOC, edition="community").get(API)
    assert r.status_code == 404
    assert r.json() == {"detail": {"error_code": "no_statement"}}


def test_nothing_to_show_is_404(make) -> None:
    for edition in ("community", "enterprise"):
        r = make(edition=edition).get(API)
        assert r.status_code == 404
        assert r.json() == {"detail": {"error_code": "no_statement"}}


@pytest.mark.parametrize(
    "broken",
    [
        "{oops",
        b"\xff\xfe\x00{",
        json.dumps({"statements": []}),
        json.dumps({"statements": [{"id": "x", "title": "t"}]}),
        "[" * 100_000,
    ],
)
def test_a_broken_summary_is_unavailable_never_500(make, broken: Any) -> None:
    r = make(os=broken).get(API)
    assert r.status_code == 503
    assert r.json() == {"detail": {"error_code": "statement_unavailable"}}


def test_a_huge_summary_is_unavailable(make) -> None:
    from app.compliance.public import MAX_BYTES

    r = make(os=json.dumps(OS_DOC) + " " * MAX_BYTES).get(API)
    assert r.status_code == 503


def test_one_broken_source_is_marked_and_the_other_shown(make) -> None:
    r = make(os="{oops", lmw=LMW_DOC, edition="enterprise").get(API)
    assert r.status_code == 200
    assert sections(r) == [("os", False, []), ("lmw", True, ["fips"])]
    assert r.json()["sections"][0]["notice"] is None
    r = make(os=OS_DOC, lmw="{oops", edition="enterprise").get(API)
    assert r.status_code == 200
    assert sections(r) == [("os", True, ["disk", "egress"]), ("lmw", False, [])]


def test_logged_out_no_cookie_and_the_api_security_headers(make) -> None:
    c = make(os=OS_DOC)
    c.cookies.clear()
    r = c.get(API)
    assert r.status_code == 200
    assert "set-cookie" not in r.headers
    for name, value in API_HEADERS.items():
        assert r.headers[name] == value, name
    assert r.headers["content-type"] == "application/json"
    assert r.headers["cache-control"] == "no-cache"
    # The 404 and the 503 carry them too.
    for c2 in (make(), make(os="{oops")):
        r = c2.get(API)
        assert "set-cookie" not in r.headers
        for name, value in API_HEADERS.items():
            assert r.headers[name] == value, name


def test_a_credential_is_not_needed_and_not_harmful(make) -> None:
    c = make(os=OS_DOC)
    _tid, secret = seed_admin_token(c.app.state.settings.db_path)  # type: ignore[attr-defined]
    assert c.get(API, headers={"Authorization": f"Bearer {secret}"}).status_code == 200
    assert c.get(API, headers={"Authorization": "Bearer junk"}).status_code == 200


def test_read_only(make) -> None:
    c = make(os=OS_DOC)
    for method in ("POST", "PUT", "PATCH", "DELETE"):
        assert c.request(method, API).status_code == 405, method


def test_markup_is_returned_as_json_text(make) -> None:
    doc = {
        "statements": [
            {"id": "x", "title": "<img src=x onerror=1>", "text": "<script>alert(1)</script>"}
        ]
    }
    r = make(os=doc).get(API)
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/json"
    st = r.json()["sections"][0]["statements"][0]
    assert st["text"] == "<script>alert(1)</script>"
    assert st["title"] == "<img src=x onerror=1>"


def test_nothing_about_the_install_leaks(make, tmp_data_dir: Path) -> None:
    """Only what the summary files say, and the fixed field names, reach the body: no host
    name, address, data dir, path, token, key name, model name or version."""
    c = make(os=OS_DOC, lmw=LMW_DOC, edition="enterprise")
    settings = c.app.state.settings  # type: ignore[attr-defined]
    _tid, secret = seed_admin_token(settings.db_path, name="canary-key-name")
    with sqlite3.connect(settings.db_path) as db:
        db.execute(
            "INSERT INTO models(id, served_model_name, hf_repo, hf_revision, gpu_indices, "
            "tensor_parallel_size, dtype, max_model_len, gpu_memory_utilization, "
            "trust_remote_code, extra_args, status, pulled_bytes, pulled_total, last_error, "
            "kv_store) VALUES ('canary-model', 'canary-model', 'canary-org/canary-repo', "
            "'main', '[0]', 1, 'auto', 4096, 0.9, 0, '[]', 'registered', 0, NULL, NULL, 'off')"
        )
    r = c.get(API, headers={"Host": "canary-host.example"})
    assert r.status_code == 200
    raw = r.text
    forbidden = [
        socket.gethostname(),
        "canary-host",
        "127.0.0.1",
        "testserver",
        str(tmp_data_dir),
        str(settings.compliance_summary_path),
        str(settings.compliance_lmw_summary_path),
        "summary.json",
        "/usr/share",
        secret,
        secret[:8],
        "canary-key-name",
        "canary-model",
        "canary-org",
        __version__,
        "enterprise",
        "community",
    ]
    for needle in forbidden:
        assert needle not in raw, needle
    # Every string in the body is a fixed field name, a source tag, or file content.
    allowed = {"os", "lmw"}
    for doc in (OS_DOC, LMW_DOC):
        allowed.add(doc["notice"])
        for s in doc["statements"]:
            allowed |= set(s.values())

    def strings(v: Any) -> Iterator[str]:
        if isinstance(v, str):
            yield v
        elif isinstance(v, dict):
            for x in v.values():
                yield from strings(x)
        elif isinstance(v, list):
            for x in v:
                yield from strings(x)

    assert set(strings(r.json())) <= allowed
    # The response headers carry no version or host either.
    headers = " ".join(f"{k}: {v}" for k, v in r.headers.items())
    assert __version__ not in headers
    assert socket.gethostname() not in headers


def test_a_version_in_the_summary_is_shown(make) -> None:
    # A version is shown when the summary itself carries one, never otherwise.
    doc = {"statements": [{"id": "rel", "title": "Release", "text": "Built from 2026.12.08.3."}]}
    r = make(os=doc).get(API)
    assert "2026.12.08.3" in r.text


def test_the_enterprise_pack_renders_a_summary_this_reader_takes() -> None:
    """The Enterprise pack's render_public output is the file a paid image ships; the
    reader must accept it as is (skipped where ee/ is absent: the community snapshot)."""
    import importlib.util

    build_py = Path(__file__).resolve().parents[3] / "ee" / "compliance" / "build.py"
    if not build_py.is_file():
        pytest.skip("ee/ is absent (community snapshot)")
    spec = importlib.util.spec_from_file_location("ee_compliance_build", build_py)
    assert spec is not None and spec.loader is not None
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    js, _md = build.render_public(json.loads(build.DATA.read_text()))

    from app.compliance.public import Summary, parse_summary

    s = parse_summary(js.encode())
    assert isinstance(s, Summary)
    assert [x.id for x in s.statements] == [x["id"] for x in json.loads(js)["statements"]]


def test_head_answers_like_get(make) -> None:
    assert make(os=OS_DOC).head(API).status_code == 200
    assert make().head(API).status_code == 404
