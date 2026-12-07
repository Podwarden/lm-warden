#!/bin/bash
# check-lmw-sqlite.sh — does lmw migrate with the SQLite the Python app uses? (Task 8)
#
# Usage:
#   scripts/macos/check-lmw-sqlite.sh <lmw-migrate> <python>
#
# lmw runs the migrations, the Python app (run by <python>, normally the
# bundled "LM Warden Server") then reads and writes the same database. Both
# must run SQL the same way: the compile options that change what a migration
# does -- DEFAULT_RECURSIVE_TRIGGERS, ENABLE_MATH_FUNCTIONS,
# ENABLE_UPDATE_DELETE_LIMIT, ALLOW_ROWID_IN_VIEW, DQS, the set of
# tests/contract/test_migrations_parity.py -- must be the same, with the same
# values, in `lmw-migrate --sqlite-info` and in <python>'s
# `sqlite3` `PRAGMA compile_options`. The SQLite versions are printed, not
# compared: lmw compiles its own (bundle-lmw.sh), whose version follows
# rusqlite's, while the interpreter's follows python-build-standalone's, and no
# pair of releases is guaranteed to line up.
#
# Output: one line "check-lmw-sqlite.sh: lmw SQLite <v>, python SQLite <v>,
# behaviour options: <sorted list or none>" and exit 0; on a mismatch both sets
# go to stderr and it exits 1. Exit 2: usage, or either side cannot report.
#
# Bash-3.2-safe (the M1 runner's /bin/bash is 3.2).
set -eu

usage="usage: check-lmw-sqlite.sh <lmw-migrate> <python>"
[ $# -eq 2 ] || { echo "$usage" >&2; exit 2; }
migrate=$1
python=$2
[ -x "$migrate" ] && [ -x "$python" ] || { echo "$usage" >&2; exit 2; }

OPTIONS='^(DEFAULT_RECURSIVE_TRIGGERS|ENABLE_MATH_FUNCTIONS|ENABLE_UPDATE_DELETE_LIMIT|ALLOW_ROWID_IN_VIEW|DQS)(=|$)'

lmw_info=$("$migrate" --sqlite-info) || {
    echo "check-lmw-sqlite.sh: $migrate --sqlite-info failed" >&2
    exit 2
}
# -I: no user site, no PYTHONPATH; the interpreter's own sqlite3 only.
py_info=$("$python" -I -c 'import sqlite3
c = sqlite3.connect(":memory:")
print(sqlite3.sqlite_version)
for (o,) in c.execute("PRAGMA compile_options"):
    print(o)') || {
    echo "check-lmw-sqlite.sh: $python cannot report its sqlite3" >&2
    exit 2
}

lmw_version=$(printf '%s\n' "$lmw_info" | sed -n 1p)
py_version=$(printf '%s\n' "$py_info" | sed -n 1p)
lmw_opts=$(printf '%s\n' "$lmw_info" | sed 1d | grep -E "$OPTIONS" | LC_ALL=C sort || true)
py_opts=$(printf '%s\n' "$py_info" | sed 1d | grep -E "$OPTIONS" | LC_ALL=C sort || true)

if [ "$lmw_opts" != "$py_opts" ]; then
    {
        echo "check-lmw-sqlite.sh: lmw and the Python app run SQL differently"
        echo "  lmw SQLite $lmw_version: $(printf '%s' "$lmw_opts" | tr '\n' ' ')"
        echo "  python SQLite $py_version: $(printf '%s' "$py_opts" | tr '\n' ' ')"
    } >&2
    exit 1
fi
shown=$(printf '%s' "$lmw_opts" | tr '\n' ' ' | sed 's/ $//')
echo "check-lmw-sqlite.sh: lmw SQLite $lmw_version, python SQLite $py_version, behaviour options: ${shown:-none}"
