#!/usr/bin/env python3
"""Copy the openai.chat conformance vectors of a kvsig checkout into the test tree.

    python tools/sync_kvsig_vectors.py /path/to/kvsig/vectors/v1

The files are copied byte for byte (never edited here); each one's SHA-256 is
checked against the checkout's manifest first, and the manifest is copied with
them so ``tests/unit/kvsig_layer/test_vectors_pinned.py`` can re-check the tree
and refuse a hand edit. Re-run it when the pinned kvsig version in
requirements.txt moves to one with a newer vector revision.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

DIALECT = "openai.chat"  # LM Warden hashes the translated chat body
DEST = Path(__file__).resolve().parent.parent / "tests" / "unit" / "kvsig_layer" / "vectors" / "v1"


def main(src_arg: str) -> int:
    src = Path(src_arg)
    manifest = json.loads((src / "manifest.json").read_text())
    entries = [e for e in manifest["files"] if e["dialect"] == DIALECT]
    for e in entries:
        got = hashlib.sha256((src / e["path"]).read_bytes()).hexdigest()
        if got != e["sha256"]:
            print(f"{e['path']}: sha256 differs from the manifest", file=sys.stderr)
            return 1
    shutil.rmtree(DEST / DIALECT, ignore_errors=True)
    (DEST / DIALECT).mkdir(parents=True)
    for e in entries:
        shutil.copyfile(src / e["path"], DEST / e["path"])
    kept = {**manifest, "files": entries, "count": len(entries)}
    (DEST / "manifest.json").write_text(json.dumps(kept, indent=2, sort_keys=False) + "\n")
    print(f"copied {len(entries)} {DIALECT} vectors (revision {manifest['revision']})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]) if len(sys.argv) == 2 else print(__doc__) or 2)
