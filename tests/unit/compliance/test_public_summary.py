"""The public compliance summary reader (app/compliance/public.py, issue #376).

The file is the LM Warden OS ``public/summary.json`` (or the Enterprise pack's twin):
``{"statements": [{"id", "title", "text"}], "notice"}``. Anything that is not exactly that
shape, too big, not UTF-8 or not a regular file is "unavailable", never an exception.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from app.compliance import public

GOOD = {
    "notice": "Vendor-prepared statement, not an assessment.",
    "statements": [
        {"id": "egress", "title": "Outbound connections", "text": "None by default."},
        {"id": "fips", "title": "FIPS 140-3", "text": "Not validated."},
    ],
}


def write(tmp_path: Path, body: object, name: str = "summary.json") -> Path:
    p = tmp_path / name
    p.write_text(body if isinstance(body, str) else json.dumps(body), encoding="utf-8")
    return p


def test_defaults_are_the_shipped_paths() -> None:
    assert public.OS_SUMMARY_PATH == Path(
        "/usr/share/doc/lm-warden-os/compliance/public/summary.json"
    )
    assert public.LMW_SUMMARY_PATH == Path(
        "/usr/share/doc/lm-warden/compliance/public/summary.json"
    )


def test_a_good_file_is_read_in_order(tmp_path: Path) -> None:
    s = public.read_summary(write(tmp_path, GOOD))
    assert isinstance(s, public.Summary)
    assert s.notice == GOOD["notice"]
    assert [(x.id, x.title, x.text) for x in s.statements] == [
        ("egress", "Outbound connections", "None by default."),
        ("fips", "FIPS 140-3", "Not validated."),
    ]


def test_notice_is_optional_and_unknown_keys_are_dropped(tmp_path: Path) -> None:
    body = {"statements": [{"id": "a", "title": "T", "text": "x", "extra": "secret"}], "v": 1}
    s = public.read_summary(write(tmp_path, body))
    assert isinstance(s, public.Summary)
    assert s.notice is None
    assert s.statements[0] == public.Statement("a", "T", "x")


def test_a_missing_file_is_missing(tmp_path: Path) -> None:
    assert public.read_summary(tmp_path / "nope.json") == public.MISSING


@pytest.mark.parametrize(
    "body",
    [
        "{not json",
        "",
        "[]",
        '"text"',
        json.dumps({"notice": "n"}),
        json.dumps({"statements": []}),
        json.dumps({"statements": "x"}),
        json.dumps({"statements": [{"id": "a", "title": "T"}]}),
        json.dumps({"statements": [{"id": "a", "title": "T", "text": 3}]}),
        json.dumps({"statements": [{"id": "a", "title": " ", "text": "x"}]}),
        json.dumps({"statements": [{"id": "A b", "title": "T", "text": "x"}]}),
        json.dumps({"statements": [{"id": "a\n", "title": "T", "text": "x"}]}),
        json.dumps({"statements": [{"id": "a", "title": "T", "text": "x\x00y"}]}),
        json.dumps({"statements": [{"id": "a", "title": "T", "text": "x"}] * 2}),
        json.dumps({"statements": [{"id": "a", "title": "T", "text": "x"}], "notice": 5}),
        json.dumps({"statements": [{"id": "a", "title": "T" * 501, "text": "x"}]}),
        json.dumps({"statements": [{"id": "a", "title": "T", "text": "x" * 20_001}]}),
        json.dumps(
            {"statements": [{"id": f"s{i}", "title": "T", "text": "x"} for i in range(201)]}
        ),
        # NaN is not JSON; Python's parser takes it unless told not to.
        '{"statements": [{"id": "a", "title": "T", "text": "x"}], "notice": NaN}',
    ],
)
def test_a_malformed_file_is_unavailable(tmp_path: Path, body: str) -> None:
    assert public.read_summary(write(tmp_path, body)) == public.UNAVAILABLE


def test_a_non_utf8_file_is_unavailable(tmp_path: Path) -> None:
    p = tmp_path / "summary.json"
    p.write_bytes(json.dumps(GOOD).encode().replace(b"None", b"N\xffone"))
    assert public.read_summary(p) == public.UNAVAILABLE


def test_a_huge_file_is_unavailable_without_reading_it_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pad = " " * (public.MAX_BYTES + 1)
    p = write(tmp_path, json.dumps(GOOD) + pad)
    reads: list[int] = []
    real = os.read

    def counting(fd: int, n: int) -> bytes:
        reads.append(n)
        return real(fd, n)

    monkeypatch.setattr(public.os, "read", counting)
    assert public.read_summary(p) == public.UNAVAILABLE
    assert sum(reads) <= public.MAX_BYTES + 1 + 65536


def test_a_file_at_the_cap_is_read(tmp_path: Path) -> None:
    body = json.dumps(GOOD)
    p = write(tmp_path, body + " " * (public.MAX_BYTES - len(body)))
    assert isinstance(public.read_summary(p), public.Summary)


def test_a_directory_is_unavailable(tmp_path: Path) -> None:
    (tmp_path / "summary.json").mkdir()
    assert public.read_summary(tmp_path / "summary.json") == public.UNAVAILABLE


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no FIFOs here")
def test_a_fifo_is_unavailable_and_does_not_block(tmp_path: Path) -> None:
    p = tmp_path / "summary.json"
    os.mkfifo(p)
    assert public.read_summary(p) == public.UNAVAILABLE


def test_an_unreadable_file_is_unavailable(tmp_path: Path) -> None:
    p = write(tmp_path, GOOD)
    p.chmod(0)
    try:
        if os.access(p, os.R_OK):
            pytest.skip("running as root: the mode does not stop the read")
        assert public.read_summary(p) == public.UNAVAILABLE
    finally:
        p.chmod(0o644)


def test_markup_is_kept_as_text(tmp_path: Path) -> None:
    # Escaping is the renderer's job; the reader neither strips nor rewrites text.
    body = {"statements": [{"id": "a", "title": "<b>T</b>", "text": "<script>x()</script>"}]}
    s = public.read_summary(write(tmp_path, body))
    assert isinstance(s, public.Summary)
    assert s.statements[0].text == "<script>x()</script>"


def test_a_symlink_to_a_good_file_is_read(tmp_path: Path) -> None:
    # The OS may ship the doc path as a link into its own tree.
    target = write(tmp_path, GOOD, "real.json")
    link = tmp_path / "summary.json"
    link.symlink_to(target)
    assert isinstance(public.read_summary(link), public.Summary)
