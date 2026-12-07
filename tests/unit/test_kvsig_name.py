"""Guard: the conversation-identity layer is called kvsig, everywhere.

It had a working name before the kvsig package existed. That name is gone from
code, tests, docs, the database and the API. It may appear only where it is
history that cannot change or must be read:

* the merged migrations that created the columns under it (a merged migration
  is never edited; the runner tracks them by file name and content);
* the migration that renames those columns and that table to kvsig;
* the key-file module, which adopts the secret from the old file name so an
  upgraded install keeps its ids and its KV blocks;
* the changelog's released sections (release history is not rewritten).

Anything else is a regression: name it kvsig.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# Spelled apart so this file does not match itself.
OLD_NAME = re.compile("co" + "bs2", re.IGNORECASE)

ALLOWED = {
    "app/db/sql/0052_" + "co" + "bs2_l1.sql",
    "app/db/sql/0053_sessions.sql",
    "app/db/sql/0072_kvsig_names.sql",
    "app/kvsig_layer/keys.py",
}

SCANNED_DIRS = (
    "app",
    "tests",
    "docs",
    "documents",
    "lmw_kv",
    "native",
    "scripts",
    "tools",
    "frontend/src",
    "frontend/tests",
    "frontend/scripts",
    "ee",
    "site",
)
SCANNED_FILES = (
    "README.md",
    "Makefile",
    "Dockerfile",
    "docker-compose.yml",
    ".env.example",
    ".gitlab-ci.yml",
    "requirements.txt",
    "pyproject.toml",
)
SKIP_PARTS = {"node_modules", "__pycache__", ".next", "target", "dist"}
TEXT_SUFFIXES = {
    ".py",
    ".sql",
    ".md",
    ".ts",
    ".tsx",
    ".js",
    ".mjs",
    ".json",
    ".yml",
    ".yaml",
    ".toml",
    ".rs",
    ".sh",
    ".txt",
    ".html",
    ".css",
}


def _files() -> list[Path]:
    out = [REPO_ROOT / f for f in SCANNED_FILES if (REPO_ROOT / f).is_file()]
    for d in SCANNED_DIRS:
        root = REPO_ROOT / d
        if not root.is_dir():
            continue  # ee/ and site/ are absent from the community tree
        for p in root.rglob("*"):
            if p.is_file() and p.suffix in TEXT_SUFFIXES and not SKIP_PARTS & set(p.parts):
                out.append(p)
    return out


def test_old_name_appears_only_in_history():
    hits = []
    for p in _files():
        rel = p.relative_to(REPO_ROOT).as_posix()
        if rel in ALLOWED:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for n, line in enumerate(text.splitlines(), 1):
            if OLD_NAME.search(line):
                hits.append(f"{rel}:{n}: {line.strip()[:120]}")
    assert hits == [], "use the name kvsig:\n" + "\n".join(hits)


def test_changelog_names_it_only_in_released_sections():
    # the public snapshot ships the same file as CHANGELOG.md
    path = next(p for p in (REPO_ROOT / "changelog.md", REPO_ROOT / "CHANGELOG.md") if p.is_file())
    text = path.read_text(encoding="utf-8")
    unreleased = text.split("## [Unreleased]", 1)[1].split("\n## [", 1)[0]
    assert not OLD_NAME.search(unreleased), "the Unreleased section must say kvsig"


def test_allowed_files_exist():
    """An allow-list entry that no longer exists hides nothing and should go."""
    missing = [f for f in ALLOWED if not (REPO_ROOT / f).is_file()]
    assert missing == []
