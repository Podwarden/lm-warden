#!/bin/bash
# bundle-modules.sh — put the engine module manifests in "LM Warden.app".
#
# Usage:
#   scripts/macos/bundle-modules.sh <app> <module>...
#
# Copies only the named module directories into <app>/Contents/Resources/modules, the path
# ServerLaunchSpec hands lmw as VW_MODULES_BUNDLED_DIR. `make macos-bundle-python` names
# llamacpp and mlx: the engines the app ships. vLLM is not one of them.
#
# Also copies modules/bundled/revoked.toml (the revocation list) next to them.
#
# Like bundle-webui.sh it runs before sign-bundle.sh, whose bundle signature seals Resources/.
#
# Exit codes: 0 ok, 1 a module is missing or unsafe, 2 usage.

set -euo pipefail

usage="usage: bundle-modules.sh <app> <module>..."
[ "$#" -ge 2 ] || { echo "$usage" >&2; exit 2; }

app="$1"
shift
[ -d "$app/Contents/Resources" ] || { echo "bundle-modules.sh: no $app/Contents/Resources" >&2; exit 2; }

repo="$(cd "$(dirname "$0")/../.." && pwd)"
dest="$app/Contents/Resources/modules"

# Fresh each run, so a module dropped from the list does not linger in the bundle.
rm -rf "$dest"
mkdir -p "$dest"

for name in "$@"; do
    case "$name" in
        *[!a-z0-9-]* | -* | "") echo "bundle-modules.sh: bad module name '$name'" >&2; exit 2 ;;
    esac
    src="$repo/modules/bundled/$name"
    [ -f "$src/engine.toml" ] || { echo "bundle-modules.sh: no module '$name' (no engine.toml in $src)" >&2; exit 1; }
    if [ -n "$(find "$src" -type l)" ]; then
        echo "bundle-modules.sh: $src holds a symlink; a link in the signed bundle could point outside it" >&2
        exit 1
    fi
    mkdir -p "$dest/$name"
    cp -R "$src/." "$dest/$name/"
    xattr -cr "$dest/$name" 2>/dev/null || true
    [ -f "$dest/$name/engine.toml" ] || { echo "bundle-modules.sh: copy of '$name' failed" >&2; exit 1; }
    echo "bundle-modules.sh: $name <- ${src#"$repo"/}"
done

# The revocation list sits beside the module dirs, not inside one.
list="$repo/modules/bundled/revoked.toml"
[ -f "$list" ] && [ ! -L "$list" ] || { echo "bundle-modules.sh: no regular file $list" >&2; exit 1; }
cp "$list" "$dest/revoked.toml"
xattr -c "$dest/revoked.toml" 2>/dev/null || true
echo "bundle-modules.sh: revoked.toml <- ${list#"$repo"/}"
