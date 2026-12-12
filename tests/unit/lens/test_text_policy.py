"""LMW_LENS_POLICY (app/lens/text_policy.py): what Prompt Lens may do with request text.

Unset, empty and ``stored`` are today's behaviour. ``holder-memory:<seconds>`` (1 to 86400) is
memory-only. Anything else is refused, never read as ``stored``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.lens.text_policy import (
    ENV,
    HOLDER_NOTE,
    PARSE_ERROR,
    STORED,
    LensPolicy,
    from_env,
    holder_note,
    parse,
    policy_of,
    window_minutes,
)


def test_unset_empty_and_stored_are_stored() -> None:
    assert parse(None) == parse("") == parse("stored") == STORED
    assert STORED == LensPolicy(memory_only=False, window_s=None, admin_sees_text=True)


def test_holder_memory_900() -> None:
    assert parse("holder-memory:900") == LensPolicy(True, 900.0, False)


@pytest.mark.parametrize(
    ("raw", "window_s"), [("holder-memory:1", 1.0), ("holder-memory:86400", 86400.0)]
)
def test_bounds_parse(raw: str, window_s: float) -> None:
    assert parse(raw) == LensPolicy(True, window_s, False)


@pytest.mark.parametrize(
    "raw",
    [
        "holder-memory:0",
        "holder-memory:86401",
        "holder-memory:",
        "holder-memory:9e2",
        "holder-memory: 900",
        "Stored",
        "memory",
        "holder-memory:900:1",
    ],
)
def test_bounds_refused(raw: str) -> None:
    with pytest.raises(ValueError) as exc:
        parse(raw)
    assert str(exc.value) == PARSE_ERROR.format(raw=raw)


def test_from_env_reads_the_variable() -> None:
    assert from_env({}) == STORED
    assert from_env({ENV: "holder-memory:900"}) == LensPolicy(True, 900.0, False)
    with pytest.raises(ValueError):
        from_env({ENV: "holder-memory:0"})


def test_from_env_defaults_to_os_environ(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV, "holder-memory:60")
    assert from_env() == LensPolicy(True, 60.0, False)
    monkeypatch.delenv(ENV)
    assert from_env() == STORED


def test_policy_of_defaults_to_stored(monkeypatch) -> None:
    monkeypatch.delenv(ENV, raising=False)
    assert policy_of(SimpleNamespace(state=SimpleNamespace())) is STORED
    assert policy_of(SimpleNamespace()) is STORED
    memory = parse("holder-memory:900")
    assert policy_of(SimpleNamespace(state=SimpleNamespace(lens_policy=memory))) is memory


def test_policy_of_falls_back_to_the_process_policy(monkeypatch) -> None:
    """An app without ``state.lens_policy`` (a sub-app, a reset state) never shows an admin
    text the process's policy keeps from them."""
    monkeypatch.setenv(ENV, "holder-memory:900")
    assert policy_of(SimpleNamespace(state=SimpleNamespace())).memory_only
    assert policy_of(SimpleNamespace(state=SimpleNamespace(lens_policy=None))).memory_only
    # The app's own policy still wins when it is set.
    assert policy_of(SimpleNamespace(state=SimpleNamespace(lens_policy=STORED))) is STORED


@pytest.mark.parametrize(
    ("window_s", "text"),
    [(900.0, "15 minutes"), (60.0, "1 minute"), (90.0, "1.5 minutes"), (86400.0, "1440 minutes")],
)
def test_window_minutes(window_s: float, text: str) -> None:
    assert window_minutes(window_s) == text


def test_holder_note_only_under_memory_only() -> None:
    assert holder_note(STORED) is None
    assert holder_note(parse("holder-memory:900")) == HOLDER_NOTE.format(window="15 minutes")
