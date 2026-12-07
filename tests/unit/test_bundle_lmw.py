"""The front door in the macOS bundle (Task 8): scripts/macos/bundle-lmw.sh and
scripts/macos/check-lmw-sqlite.sh.

check-lmw-sqlite.sh is plain bash and runs anywhere: it is driven with stub
``lmw-migrate`` and ``python`` scripts. bundle-lmw.sh is driven with a stub
cargo; its leg that places binaries needs ``otool`` (macOS) and is marked
``macos``. No app code is imported.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
CHECK = REPO / "scripts" / "macos" / "check-lmw-sqlite.sh"
BUNDLE = REPO / "scripts" / "macos" / "bundle-lmw.sh"

# What python-build-standalone 20261003's sqlite3 reported on the M1 (trimmed).
PBS_INFO = [
    "3.53.1",
    "COMPILER=clang-22.1.3",
    "DEFAULT_RECURSIVE_TRIGGERS",
    "ENABLE_MATH_FUNCTIONS",
    "THREADSAFE=1",
]


def _exe(path: Path, body: str) -> Path:
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _stubs(tmp_path: Path, lmw_lines: list[str], py_lines: list[str]) -> tuple[Path, Path]:
    lmw_out = tmp_path / "lmw.txt"
    py_out = tmp_path / "py.txt"
    lmw_out.write_text("\n".join(lmw_lines) + "\n")
    py_out.write_text("\n".join(py_lines) + "\n")
    migrate = _exe(
        tmp_path / "lmw-migrate",
        f'[ "$1" = --sqlite-info ] || exit 9\ncat "{lmw_out}"\n',
    )
    # The guard runs `python -I -c <script>`; the stub checks -I and prints.
    python = _exe(tmp_path / "python", f'[ "$1" = -I ] || exit 9\ncat "{py_out}"\n')
    return migrate, python


def _check(migrate: Path, python: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(CHECK), str(migrate), str(python)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_matching_options_pass_and_both_versions_are_printed(tmp_path: Path) -> None:
    # The versions differ (rusqlite's bundled 3.54.1 vs PBS's 3.53.1): only the
    # behaviour-changing options must match; options outside the set are ignored.
    lmw = [
        "3.54.1",
        "COMPILER=clang-17.0.0",
        "DEFAULT_RECURSIVE_TRIGGERS",
        "ENABLE_FTS5",
        "ENABLE_MATH_FUNCTIONS",
    ]
    res = _check(*_stubs(tmp_path, lmw, PBS_INFO))
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == (
        "check-lmw-sqlite.sh: lmw SQLite 3.54.1, python SQLite 3.53.1, "
        "behaviour options: DEFAULT_RECURSIVE_TRIGGERS ENABLE_MATH_FUNCTIONS"
    )


@pytest.mark.parametrize(
    "lmw",
    [
        # rusqlite's bundled SQLite without LIBSQLITE3_FLAGS: no math functions.
        ["3.54.1", "DEFAULT_RECURSIVE_TRIGGERS"],
        # The macOS system libsqlite3 (3.51.0 on macOS 26.1).
        [
            "3.51.0",
            "DEFAULT_RECURSIVE_TRIGGERS",
            "DQS=3",
            "ENABLE_MATH_FUNCTIONS",
            "ENABLE_UPDATE_DELETE_LIMIT",
        ],
        # The same option with another value is a difference too.
        ["3.53.1", "DEFAULT_RECURSIVE_TRIGGERS", "ENABLE_MATH_FUNCTIONS", "DQS=0"],
    ],
)
def test_a_behaviour_option_difference_fails(tmp_path: Path, lmw: list[str]) -> None:
    res = _check(*_stubs(tmp_path, lmw, PBS_INFO))
    assert res.returncode == 1, res.stdout
    assert "lmw and the Python app run SQL differently" in res.stderr
    assert f"lmw SQLite {lmw[0]}" in res.stderr
    assert "python SQLite 3.53.1: DEFAULT_RECURSIVE_TRIGGERS ENABLE_MATH_FUNCTIONS" in res.stderr


def test_no_behaviour_options_on_either_side_pass(tmp_path: Path) -> None:
    res = _check(*_stubs(tmp_path, ["3.50.0", "THREADSAFE=1"], ["3.50.0", "THREADSAFE=1"]))
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip().endswith("behaviour options: none")


def test_usage_and_failing_sides_exit_2(tmp_path: Path) -> None:
    migrate, python = _stubs(tmp_path, ["3.54.1"], ["3.53.1"])
    for args in ([], [str(migrate)], [str(migrate), str(tmp_path / "missing")]):
        res = subprocess.run(
            ["bash", str(CHECK), *args], capture_output=True, text=True, check=False
        )
        assert res.returncode == 2, (args, res.stderr)
    broken = _exe(tmp_path / "broken", "exit 3\n")
    assert _check(broken, python).returncode == 2
    assert _check(migrate, broken).returncode == 2


def test_the_options_are_the_parity_tests_set() -> None:
    # One set of behaviour-changing options, here and in the Linux parity tests.
    text = CHECK.read_text()
    for name in (
        "DEFAULT_RECURSIVE_TRIGGERS",
        "ENABLE_MATH_FUNCTIONS",
        "ENABLE_UPDATE_DELETE_LIMIT",
        "ALLOW_ROWID_IN_VIEW",
        "DQS",
    ):
        assert name in text
        assert (
            f'"{name}"' in (REPO / "tests" / "contract" / "test_migrations_parity.py").read_text()
        )


def test_the_app_launches_what_bundle_lmw_places() -> None:
    # ShellAppDelegate.bundledLMWPath() is Contents/Resources/bin/lmw: the
    # path bundle-lmw.sh fills and verify-bundle.sh --require-lmw checks.
    swift = (REPO / "macos" / "Sources" / "LMWarden" / "ShellAppDelegate.swift").read_text()
    assert 'bundlePath + "/Contents/Resources/bin/lmw"' in swift
    assert 'bin="$app/Contents/Resources/bin"' in BUNDLE.read_text()
    verify = (REPO / "scripts" / "macos" / "verify-bundle.sh").read_text()
    assert 'f="$contents/Resources/bin/$exe"' in verify


def test_bundle_lmw_usage_exits_2(tmp_path: Path) -> None:
    for args in (
        [],
        [str(tmp_path / "missing.app")],
        [str(tmp_path), "--bogus"],
        [str(tmp_path), "--version"],
    ):
        res = subprocess.run(
            ["bash", str(BUNDLE), *args], capture_output=True, text=True, check=False
        )
        assert res.returncode == 2, (args, res.stderr)
        assert "usage: bundle-lmw.sh" in res.stderr


def test_bundle_lmw_without_cargo_exits_2_naming_where_it_looked(tmp_path: Path) -> None:
    app = tmp_path / "LM Warden.app"
    app.mkdir()
    env = {**os.environ, "CARGO": str(tmp_path / "no-cargo"), "HOME": str(tmp_path)}
    res = subprocess.run(
        ["bash", str(BUNDLE), str(app)], capture_output=True, text=True, check=False, env=env
    )
    assert res.returncode == 2, res.stderr
    assert "no cargo" in res.stderr and "$HOME/.cargo/bin/cargo" in res.stderr


@pytest.mark.macos
@pytest.mark.skipif(shutil.which("otool") is None, reason="otool not on PATH (macOS only)")
def test_bundle_lmw_builds_with_the_bundled_sqlite_and_places_both(tmp_path: Path) -> None:
    app = tmp_path / "LM Warden.app"
    (app / "Contents" / "Resources").mkdir(parents=True)
    record = tmp_path / "cargo.args"
    # A stub cargo: records its argv and the SQLite flags, then "builds" two
    # Mach-Os (copies of /usr/bin/true) where cargo would leave them.
    cargo = _exe(
        tmp_path / "cargo",
        f"""[ "$1" = --version ] && {{ echo "cargo 1.100.1 (stub 2026-11-05)"; exit 0; }}
printf '%s\\n' "$@" > "{record}"
printf 'LIBSQLITE3_FLAGS=%s\\nVW_BUILD_VERSION=%s\\n' "$LIBSQLITE3_FLAGS" "$VW_BUILD_VERSION" >> "{record}"
out="$CARGO_TARGET_DIR/aarch64-apple-darwin/release"
mkdir -p "$out"
cp /usr/bin/true "$out/lmw"
cp /usr/bin/true "$out/lmw-migrate"
""",
    )
    _rustc(tmp_path, "1.100.1")
    env = {**os.environ, "CARGO": str(cargo), "CARGO_TARGET_DIR": str(tmp_path / "target")}
    res = subprocess.run(
        ["bash", str(BUNDLE), str(app), "--version", "v2026.12.06.1"],
        capture_output=True,
        text=True,
        check=False,
        env=env,
        timeout=60,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    args = record.read_text().splitlines()
    assert args[:2] == ["build", "--release"]
    for flag in ("--locked", "--bins"):
        assert flag in args
    assert args[args.index("--target") + 1] == "aarch64-apple-darwin"
    assert args[args.index("--features") + 1] == "bundled-sqlite"
    assert args[args.index("--manifest-path") + 1] == str(REPO / "lmw" / "Cargo.toml")
    assert "LIBSQLITE3_FLAGS=-DSQLITE_ENABLE_MATH_FUNCTIONS" in args
    assert "VW_BUILD_VERSION=v2026.12.06.1" in args
    for exe in ("lmw", "lmw-migrate"):
        placed = app / "Contents" / "Resources" / "bin" / exe
        assert placed.is_file() and os.access(placed, os.X_OK)
    # No interpreter in this bundle yet: the guard is left to smoke-bundle.sh.
    assert "no bundled interpreter yet" in res.stdout


def _rustc(tmp_path: Path, version: str, *, target: bool = True) -> Path:
    """A stub rustc next to the stub cargo: its version, and a sysroot that
    holds the aarch64-apple-darwin standard library unless target=False."""
    sysroot = tmp_path / "sysroot"
    if target:
        (sysroot / "lib" / "rustlib" / "aarch64-apple-darwin" / "lib").mkdir(parents=True)
    else:
        sysroot.mkdir()
    return _exe(
        tmp_path / "rustc",
        f"""[ "$1" = --version ] && {{ echo "rustc {version} (stub 2026-11-25)"; exit 0; }}
[ "$1" = --print ] && [ "$2" = sysroot ] && {{ echo "{sysroot}"; exit 0; }}
exit 9
""",
    )


def _toolchain_run(tmp_path: Path, cargo_version: str, rustc_version: str, *, target: bool = True):
    app = tmp_path / "LM Warden.app"
    app.mkdir()
    built = tmp_path / "built"
    cargo = _exe(
        tmp_path / "cargo",
        f"""[ "$1" = --version ] && {{ echo "cargo {cargo_version} (stub)"; exit 0; }}
touch "{built}"
exit 1
""",
    )
    _rustc(tmp_path, rustc_version, target=target)
    env = {**os.environ, "CARGO": str(cargo), "CARGO_TARGET_DIR": str(tmp_path / "target")}
    env.pop("RUSTC", None)
    res = subprocess.run(
        ["bash", str(BUNDLE), str(app)], capture_output=True, text=True, check=False, env=env
    )
    return res, built.exists()


@pytest.mark.parametrize(
    "cargo_version,rustc_version,target,needle",
    [
        ("1.99.0", "1.100.1", True, "need cargo 1.100.1, found 'cargo 1.99.0 (stub)'"),
        ("1.100.1", "1.101.0", True, "need rustc 1.100.1, found 'rustc 1.101.0 (stub 2026-11-25)'"),
        ("1.100.1", "1.100.1", False, "has no aarch64-apple-darwin standard library"),
    ],
)
def test_bundle_lmw_refuses_the_wrong_toolchain_before_building(
    tmp_path: Path, cargo_version: str, rustc_version: str, target: bool, needle: str
) -> None:
    res, built = _toolchain_run(tmp_path, cargo_version, rustc_version, target=target)
    assert res.returncode == 2, res.stdout + res.stderr
    assert needle in res.stderr
    assert "rustup" in res.stderr  # names what to install
    assert not built, "cargo build ran with the wrong toolchain"


def test_bundle_lmw_pins_the_linux_jobs_toolchain() -> None:
    # One Rust version: the Linux CI image tag and the macOS bundle's check.
    ci_file = REPO / ".gitlab-ci.yml"
    if not ci_file.exists():
        pytest.skip(".gitlab-ci.yml is not in the public tree (publish/exclude.txt)")
    ci = ci_file.read_text()
    m = re.search(r"^RUST_VERSION=(\S+)$", BUNDLE.read_text(), re.M)
    assert m, "bundle-lmw.sh has no RUST_VERSION line"
    assert f"rust:{m.group(1)}-slim-bookworm" in ci
