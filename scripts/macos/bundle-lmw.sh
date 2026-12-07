#!/bin/bash
# bundle-lmw.sh — build the Rust front door and put it in "LM Warden.app" (Task 8).
#
# Usage:
#   scripts/macos/bundle-lmw.sh <app> [--version <v>]
#
# The app launches Contents/Resources/bin/lmw (ShellAppDelegate.bundledLMWPath),
# which runs the migrations, starts the bundled interpreter and serves the
# public port in front of it. This builds, from the checkout's lmw/ package,
# `cargo build --release --locked --target aarch64-apple-darwin --features
# bundled-sqlite` and copies both binaries into Contents/Resources/bin:
#
#   lmw          the front door (what the shell supervises)
#   lmw-migrate  the same migration runner; ships so `lmw-migrate --sqlite-info`
#                can show which SQLite lmw migrates with (check-lmw-sqlite.sh,
#                smoke-bundle.sh)
#
# SQLite: the bundled interpreter is python-build-standalone with its own
# SQLite, not the macOS system one, so lmw compiles its own (rusqlite's
# `bundled-sqlite`) with the compile options that change what a migration does
# set the way PBS sets them (LIBSQLITE3_FLAGS below; the five options are those
# of tests/contract/test_migrations_parity.py). Measured 2026-12-06 on the M1:
# PBS 20261003 (CPython 3.12.15) has SQLite 3.53.1 with DEFAULT_RECURSIVE_TRIGGERS
# and ENABLE_MATH_FUNCTIONS; rusqlite 0.43's bundled SQLite is 3.54.1 with
# DEFAULT_RECURSIVE_TRIGGERS and, only with the flag, ENABLE_MATH_FUNCTIONS; the
# system /usr/lib/libsqlite3.dylib (macOS 26.1) is 3.51.0 and adds
# ENABLE_UPDATE_DELETE_LIMIT and DQS=3, so it is not used. When the bundle
# already holds the interpreter (bundle-python.sh ran first) the guard
# check-lmw-sqlite.sh runs here against it and the build fails on a mismatch.
#
# Cargo: $CARGO when set, else `cargo` on PATH, else $HOME/.cargo/bin/cargo
# (rustup's default; a GitLab shell runner's PATH may not have it). rustc is the
# one next to that cargo (else on PATH). Both must be RUST_VERSION below, the
# toolchain the Linux jobs pin (rust:<RUST_VERSION>-slim-bookworm), and its
# sysroot must hold the aarch64-apple-darwin standard library; otherwise the
# script exits 2 naming what to install (`rustup toolchain install
# <RUST_VERSION> --target aarch64-apple-darwin`). The build
# directory is $CARGO_TARGET_DIR when set, else lmw/target (gitignored, so
# repeated builds are incremental). --version <v> is baked into `lmw --version`
# (VW_BUILD_VERSION), as the Docker image does.
#
# It does NOT sign: sign-bundle.sh signs both (hardened runtime, no
# entitlements) and verify-bundle.sh --require-lmw checks them.
#
# Exit codes: 0 ok, 1 build or guard failed, 2 usage / <app> missing / no cargo
# or the wrong toolchain or target.
#
# Bash-3.2-safe (the M1 runner's /bin/bash is 3.2).
set -eu

TARGET=aarch64-apple-darwin
# The pinned toolchain: the same as the Linux jobs' rust:<version>-slim-bookworm.
RUST_VERSION=1.100.1
# The SQLite compile options lmw's bundled copy needs to match PBS's sqlite3
# (see the header); everything else is libsqlite3-sys's default build.
SQLITE_FLAGS="-DSQLITE_ENABLE_MATH_FUNCTIONS"

usage="usage: bundle-lmw.sh <app> [--version <v>]"
app=""
version=""
while [ $# -gt 0 ]; do
    case "$1" in
        --version)
            [ $# -ge 2 ] && [ -n "$2" ] || { echo "$usage" >&2; exit 2; }
            version=$2
            shift 2
            ;;
        -*) echo "$usage" >&2; exit 2 ;;
        *)
            [ -z "$app" ] || { echo "$usage" >&2; exit 2; }
            app=$1
            shift
            ;;
    esac
done
if [ -z "$app" ] || [ ! -d "$app" ]; then
    echo "$usage" >&2
    exit 2
fi

script_dir=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$script_dir/../.." && pwd)
manifest="$repo/lmw/Cargo.toml"
[ -f "$manifest" ] || { echo "bundle-lmw.sh: no lmw/Cargo.toml in $repo" >&2; exit 2; }

cargo=${CARGO:-}
if [ -z "$cargo" ]; then
    cargo=$(command -v cargo 2>/dev/null || true)
fi
if [ -z "$cargo" ] && [ -x "$HOME/.cargo/bin/cargo" ]; then
    cargo="$HOME/.cargo/bin/cargo"
fi
if [ -z "$cargo" ] || [ ! -x "$cargo" ]; then
    echo "bundle-lmw.sh: no cargo (not \$CARGO, not on PATH, not \$HOME/.cargo/bin/cargo);" \
        "install Rust with rustup (target $TARGET) on this Mac" >&2
    exit 2
fi
# A rustup proxy picks the pinned toolchain itself when it is installed, so a
# runner can keep another default (rustup toolchain install $RUST_VERSION).
if [ -z "${RUSTUP_TOOLCHAIN:-}" ] && [ -x "$(dirname "$cargo")/rustup" ] \
    && "$(dirname "$cargo")/rustup" run "$RUST_VERSION" true >/dev/null 2>&1; then
    export RUSTUP_TOOLCHAIN="$RUST_VERSION"
fi
rustc=${RUSTC:-}
if [ -z "$rustc" ]; then
    if [ -x "$(dirname "$cargo")/rustc" ]; then
        rustc="$(dirname "$cargo")/rustc"
    else
        rustc=$(command -v rustc 2>/dev/null || true)
    fi
fi
install_hint="install it with: rustup toolchain install $RUST_VERSION --target $TARGET (and make it the default, or set CARGO and RUSTC)"
have_cargo=$("$cargo" --version 2>/dev/null || true)
case "$have_cargo" in
    "cargo $RUST_VERSION "*|"cargo $RUST_VERSION") ;;
    *)
        echo "bundle-lmw.sh: need cargo $RUST_VERSION, found '${have_cargo:-nothing}' ($cargo); $install_hint" >&2
        exit 2
        ;;
esac
have_rustc=""
[ -n "$rustc" ] && [ -x "$rustc" ] && have_rustc=$("$rustc" --version 2>/dev/null || true)
case "$have_rustc" in
    "rustc $RUST_VERSION "*|"rustc $RUST_VERSION") ;;
    *)
        echo "bundle-lmw.sh: need rustc $RUST_VERSION, found '${have_rustc:-nothing}' (${rustc:-no rustc}); $install_hint" >&2
        exit 2
        ;;
esac
sysroot=$("$rustc" --print sysroot 2>/dev/null || true)
if [ -z "$sysroot" ] || [ ! -d "$sysroot/lib/rustlib/$TARGET/lib" ]; then
    echo "bundle-lmw.sh: rustc $RUST_VERSION has no $TARGET standard library (sysroot ${sysroot:-unknown});" \
        "install it with: rustup target add $TARGET --toolchain $RUST_VERSION" >&2
    exit 2
fi
export RUSTC="$rustc"
target_dir=${CARGO_TARGET_DIR:-$repo/lmw/target}

echo "bundle-lmw.sh: $have_cargo, $have_rustc, target $TARGET, bundled SQLite ($SQLITE_FLAGS)"
if [ -n "$version" ]; then
    export VW_BUILD_VERSION="$version"
else
    unset VW_BUILD_VERSION
fi
LIBSQLITE3_FLAGS="$SQLITE_FLAGS" CARGO_TARGET_DIR="$target_dir" \
    "$cargo" build --release --locked --manifest-path "$manifest" \
    --target "$TARGET" --features bundled-sqlite --bins || {
    echo "bundle-lmw.sh: cargo build failed" >&2
    exit 1
}

out="$target_dir/$TARGET/release"
bin="$app/Contents/Resources/bin"
mkdir -p "$bin"
for exe in lmw lmw-migrate; do
    [ -f "$out/$exe" ] || { echo "bundle-lmw.sh: cargo left no $out/$exe" >&2; exit 1; }
    rm -f "$bin/$exe"
    cp "$out/$exe" "$bin/$exe"
    chmod 755 "$bin/$exe"
done
# The binaries must need nothing but the OS: SQLite is compiled in.
if otool -L "$bin/lmw" "$bin/lmw-migrate" | grep -v ':$' | grep -v '^[[:space:]]*/usr/lib/' \
    | grep -v '^[[:space:]]*/System/Library/' | grep -q .; then
    otool -L "$bin/lmw" "$bin/lmw-migrate" >&2
    echo "bundle-lmw.sh: lmw links a library outside the OS" >&2
    exit 1
fi
if otool -L "$bin/lmw" | grep -q 'libsqlite3'; then
    echo "bundle-lmw.sh: lmw links a dynamic libsqlite3; want the bundled SQLite" >&2
    exit 1
fi
echo "bundle-lmw.sh: $("$bin/lmw" --version)"

server="$app/Contents/Resources/python/bin/LM Warden Server"
if [ -x "$server" ]; then
    "$script_dir/check-lmw-sqlite.sh" "$bin/lmw-migrate" "$server" || exit 1
else
    echo "bundle-lmw.sh: no bundled interpreter yet; the SQLite guard runs in smoke-bundle.sh"
fi
echo "bundle-lmw.sh: placed Contents/Resources/bin/lmw and lmw-migrate"
