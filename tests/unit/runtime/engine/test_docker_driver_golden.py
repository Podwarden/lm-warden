"""The Docker driver still sends what the golden request traces say.

``tests/fixtures/docker_driver/`` holds fixed inputs (``cases/``) and the
requests docker-py 7.1.0 sent to a fake daemon, plus the driver's results,
recorded from ``DockerSocketDriver`` (``expected/``). The Rust Docker client in
``lmw`` is held to the same files, so a Python change that moves a request must
regenerate them (``python tests/fixtures/docker_driver/generate.py``) and the
Rust side must follow in the same MR.
"""

from __future__ import annotations

import base64
import binascii
import importlib.util
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

_GENERATE = Path(__file__).resolve().parents[3] / "fixtures" / "docker_driver" / "generate.py"
_spec = importlib.util.spec_from_file_location("docker_driver_generate", _GENERATE)
assert _spec is not None and _spec.loader is not None
generate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(generate)


@pytest.mark.parametrize("name", generate.case_names())
def test_golden_traces_match_python(name: str) -> None:
    expected = (generate.EXPECTED / f"{name}.json").read_text()
    # Compared as values first, so a failure shows the differing request.
    assert json.loads(generate.render(name)) == json.loads(expected)


def test_every_expected_file_has_a_case() -> None:
    assert sorted(p.stem for p in generate.EXPECTED.glob("*.json")) == generate.case_names()


def test_check_mode_passes() -> None:
    assert generate.main(["--check"]) == 0


# ---- no real credentials in the fixtures ----------------------------------
#
# The first golden run once read the host's ~/.docker/config.json and recorded its
# registry token in a fixture. These fail if a fixture again carries credentials other
# than the made-up ones: an X-Registry-Auth that decodes to another user, a docker config
# ``auth`` for another user, or anything shaped like a real token (in the file's text or
# inside a base64 value it holds).

_FIXTURES = _GENERATE.parent
#: The users the cases' made-up docker configs hold; X-Registry-Auth may only be the first.
_HEADER_USERS = {"golden-user"}
_CONFIG_USERS = {"golden-user", "hub-user"}
#: Docker Hub, GitHub and GitLab personal access tokens, Slack tokens.
_TOKEN = re.compile(r"dckr_pat_|ghp_|glpat-|xox[bap]-")


def _fixture_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts)


def _walk(value: Any, key: str = "") -> Iterator[tuple[str, Any]]:
    """Every ``(key, value)`` pair in a JSON value, at any depth."""
    if isinstance(value, dict):
        for k, v in value.items():
            yield k, v
            yield from _walk(v, k)
    elif isinstance(value, list):
        for v in value:
            yield from _walk(v, key)


def _b64(text: str) -> str:
    try:
        return base64.urlsafe_b64decode(text.encode() + b"===").decode(errors="replace")
    except (binascii.Error, ValueError):
        return ""


def credential_problems(root: Path) -> list[str]:
    """What in the fixtures under ``root`` looks like a real credential."""
    problems: list[str] = []
    for path in _fixture_files(root):
        rel = path.relative_to(root)
        text = path.read_text(errors="replace")
        if _TOKEN.search(text):
            problems.append(f"{rel}: token-shaped text")
        if path.suffix != ".json":
            continue
        for key, value in _walk(json.loads(text)):
            if not isinstance(value, str):
                continue
            if key.lower() == "x-registry-auth":
                decoded = _b64(value)
                try:
                    user = json.loads(decoded).get("username")
                except (ValueError, AttributeError):
                    user = None
                if user not in _HEADER_USERS:
                    problems.append(f"{rel}: X-Registry-Auth for {user!r}")
            elif key in ("auth", "identitytoken", "IdentityToken"):
                decoded = _b64(value) if key == "auth" else value
                if key == "auth" and decoded.split(":", 1)[0] not in _CONFIG_USERS:
                    problems.append(f"{rel}: docker config auth for another user")
                if key != "auth":
                    problems.append(f"{rel}: an identity token")
            else:
                continue
            if _TOKEN.search(decoded):
                problems.append(f"{rel}: a token inside {key}")
    return problems


def test_fixtures_hold_no_real_credentials() -> None:
    assert credential_problems(_FIXTURES) == []


@pytest.mark.parametrize(
    ("planted", "want"),
    [
        (
            {
                "headers": {
                    "X-Registry-Auth": base64.urlsafe_b64encode(
                        json.dumps({"username": "someone", "password": "x"}).encode()
                    ).decode()
                }
            },
            "X-Registry-Auth for 'someone'",
        ),
        (
            {
                "headers": {
                    "X-Registry-Auth": base64.urlsafe_b64encode(
                        json.dumps(
                            {"username": "golden-user", "password": "dckr_pat_" + "x" * 20}
                        ).encode()
                    ).decode()
                }
            },
            "a token inside X-Registry-Auth",
        ),
        (
            {"docker_config": {"auths": {"r": {"auth": base64.b64encode(b"me:p").decode()}}}},
            "docker config auth for another user",
        ),
        ({"note": "ghp_" + "a" * 36}, "token-shaped text"),
        ({"note": "glpat-" + "a" * 20}, "token-shaped text"),
        ({"note": "xoxb-" + "1" * 20}, "token-shaped text"),
    ],
)
def test_the_credential_guard_catches(tmp_path: Path, planted: Any, want: str) -> None:
    (tmp_path / "expected").mkdir()
    (tmp_path / "expected" / "x.json").write_text(json.dumps(planted))
    problems = credential_problems(tmp_path)
    assert any(want in p for p in problems), problems
