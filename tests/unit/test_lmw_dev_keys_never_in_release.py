"""The CI development module key must never reach a shipped lmw.

lmw compiles the CI development signing key in only with the `dev-keys` cargo feature
(lmw/src/modules/signing.rs). The community snapshot job byte-checks ONE release build, but
the Dockerfile's lmw-build stage, any crate that depends on lmw and the macOS bundle build lmw
too, and CI never scans those. This is the fast static guard for them: no build recipe, script
or cargo manifest that ships lmw may name the feature. Files are found by glob, so a new
Dockerfile, script or crate is covered without editing this test.
"""

import fnmatch
import os
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FEATURE = "dev-keys"
PRUNE = {".git", "node_modules", "target", ".next", ".venv", "venv", "__pycache__", ".superpowers"}


def _walk(patterns: list[str]) -> list[Path]:
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in PRUNE]
        for name in filenames:
            if any(fnmatch.fnmatch(name, pattern) for pattern in patterns):
                found.append(Path(dirpath) / name)
    return sorted(set(found))


def _recipes() -> list[Path]:
    """Everything that could build or package a shipped lmw, found by glob."""
    paths = _walk(["Dockerfile*", "*.Dockerfile", "*.sh", "config.toml", "config"])
    # config.toml / config only count as cargo configs, under a .cargo directory.
    paths = [
        p
        for p in paths
        if p.suffix == ".sh"
        or p.name.startswith("Dockerfile")
        or p.name.endswith(".Dockerfile")
        or p.parent.name == ".cargo"
    ]
    paths += _walk(["*.yml"]) if (ROOT / ".gitlab").is_dir() else []
    paths = [p for p in paths if p.suffix != ".yml" or ".gitlab" in p.relative_to(ROOT).parts]
    paths += [ROOT / "Makefile"] if (ROOT / "Makefile").is_file() else []
    return sorted(set(paths))


LMW_MANIFEST = ROOT / "lmw/Cargo.toml"


def _cargo_manifests() -> list[Path]:
    """Every crate manifest in the tree, found by a pruned walk."""
    return _walk(["Cargo.toml"])


def test_the_glob_finds_the_known_recipes() -> None:
    names = {str(p.relative_to(ROOT)) for p in _recipes()}
    # Dockerfile and the macOS bundle script exist in the public tree too.
    assert "Dockerfile" in names
    assert "scripts/macos/bundle-lmw.sh" in names


def test_no_shipping_recipe_names_the_dev_keys_feature() -> None:
    offenders = [
        str(p.relative_to(ROOT)) for p in _recipes() if FEATURE in p.read_text(errors="replace")
    ]
    assert offenders == [], f"{FEATURE} must never be in a release build recipe: {offenders}"


def test_no_recipe_or_ci_uses_all_features() -> None:
    # --all-features would switch dev-keys on without naming it.
    files = _recipes()
    ci = ROOT / ".gitlab-ci.yml"
    if ci.is_file():
        files.append(ci)
    offenders = [
        str(p.relative_to(ROOT)) for p in files if "all-features" in p.read_text(errors="replace")
    ]
    assert offenders == [], f"--all-features is forbidden: {offenders}"


def _dependency_features(table: dict) -> list[str]:
    out: list[str] = []
    for spec in table.values():
        if isinstance(spec, dict):
            out += spec.get("features", [])
    return out


def test_lmw_manifest_only_declares_the_feature() -> None:
    manifest = tomllib.loads((ROOT / "lmw/Cargo.toml").read_text())
    features = manifest["features"]
    assert features.get(FEATURE) == [], f"{FEATURE} must be an empty feature of its own"
    for name, members in features.items():
        if name != FEATURE:
            assert FEATURE not in members, f"feature {name} enables {FEATURE}"
    assert FEATURE not in features.get("default", [])
    for section in ("dependencies", "build-dependencies"):
        assert FEATURE not in _dependency_features(manifest.get(section, {}))


def test_the_walk_finds_the_lmw_manifest() -> None:
    assert LMW_MANIFEST in _cargo_manifests()


def test_no_other_cargo_manifest_names_the_feature() -> None:
    # Only lmw/Cargo.toml may name it, and only as its own `dev-keys = []` declaration
    # (pinned above). Any other crate naming it would build a trusting lmw.
    offenders = [
        str(p.relative_to(ROOT))
        for p in _cargo_manifests()
        if p != LMW_MANIFEST and FEATURE in p.read_text(errors="replace")
    ]
    assert offenders == [], f"{FEATURE} must not appear in another crate's manifest: {offenders}"
    lines = [
        line.strip()
        for line in LMW_MANIFEST.read_text().splitlines()
        if FEATURE in line and not line.strip().startswith("#")
    ]
    assert lines == [f"{FEATURE} = []"], f"{FEATURE} lines in lmw/Cargo.toml: {lines}"


def _lmw_dependency_specs(manifest: dict) -> list[dict]:
    """Every table in a manifest that declares lmw as a dependency (also target-specific)."""
    tables: list[dict] = []
    for section in ("dependencies", "build-dependencies", "dev-dependencies"):
        tables.append(manifest.get(section, {}))
    for target in manifest.get("target", {}).values():
        for section in ("dependencies", "build-dependencies", "dev-dependencies"):
            tables.append(target.get(section, {}))
    tables.append(manifest.get("workspace", {}).get("dependencies", {}))
    specs: list[dict] = []
    for table in tables:
        for name, spec in table.items():
            if isinstance(spec, dict) and (name == "lmw" or spec.get("package") == "lmw"):
                specs.append(spec)
    return specs


def test_no_crate_enables_the_feature_on_its_lmw_dependency() -> None:
    offenders = []
    for path in _cargo_manifests():
        if path == LMW_MANIFEST:
            continue
        manifest = tomllib.loads(path.read_text())
        for spec in _lmw_dependency_specs(manifest):
            if FEATURE in spec.get("features", []):
                offenders.append(str(path.relative_to(ROOT)))
        for name, members in manifest.get("features", {}).items():
            if any(m.split("/")[-1].rstrip("?") == FEATURE for m in members):
                offenders.append(f"{path.relative_to(ROOT)} [features.{name}]")
    assert offenders == [], f"a crate enables lmw's {FEATURE}: {offenders}"


def test_the_lmw_dependency_check_catches_an_enabled_feature() -> None:
    # Negative control: the parser sees the feature however the dependency is spelled.
    manifest = tomllib.loads(
        '[dependencies]\nlmw = { path = "../lmw", features = ["dev-keys"] }\n'
        "[target.'cfg(unix)'.dependencies]\n"
        'core = { package = "lmw", path = "../lmw", features = ["dev-keys"] }\n'
    )
    assert [FEATURE in s.get("features", []) for s in _lmw_dependency_specs(manifest)] == [
        True,
        True,
    ]


# .gitlab-ci.yml may name the feature on exactly two lines, each equal to one of these: the
# community snapshot job's positive control, and the lmw:test step that runs the key-id pin.
_ALLOWED_CI = [
    "cargo build --release --locked --bins --features dev-keys",
    "cargo test --locked --features dev-keys --lib modules::signing &&",
]


def test_gitlab_ci_names_the_feature_on_exactly_the_two_allowed_lines() -> None:
    ci = ROOT / ".gitlab-ci.yml"
    if not ci.is_file():
        pytest.skip(".gitlab-ci.yml is not in this tree")
    named = [
        line.strip()
        for line in ci.read_text().splitlines()
        if FEATURE in line and not line.strip().startswith("#")
    ]
    assert sorted(named) == sorted(_ALLOWED_CI), f"{FEATURE} lines in .gitlab-ci.yml: {named}"
