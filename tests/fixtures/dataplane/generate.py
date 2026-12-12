#!/usr/bin/env python3
"""Records (or checks) the /v1 data-plane goldens against today's Python behind lmw.

Each case directory here holds its inputs (``request.json``, ``engine.jsonl``) and the files
recorded from them (tests/contract/v1/goldens.py says which). A case is played by the same
function the contract tests use (``tests/contract/v1/harness.py: play_case``) and written through
the same normaliser (``tests/contract/v1/normalise.py``), so a golden this script writes is
exactly what the tests compare against.

It also writes ``_tokenizer/``: a WordLevel tokenizer (whitespace pre-tokenizer) whose
vocabulary is every token of the case texts plus ``[UNK]``, which the fake model ``contract-v1``
carries in its snapshot, so the proxy's tokenizer fallback counts something real and fixed.

Usage (through make, which supplies the lmw binaries and the LMW_* variables):

    make dataplane-goldens                                   # record every case
    make dataplane-goldens GEN_ARGS="--case chat_stream_basic"
    make dataplane-goldens GEN_ARGS="--check"                # exit 1 and print the diffs
    make dataplane-goldens GEN_ARGS="--twice --check"        # also: two fresh recordings agree

``--twice`` records every case twice, on two fresh sets of servers, and fails on any difference
between the two: the fix for one is a rule in normalise.py, never an edit to a golden.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tests.contract.v1 import goldens  # noqa: E402
from tests.contract.v1.harness import (  # noqa: E402
    TOKENIZER_DIR,
    TempfileDirs,
    extra_models,
    open_server,
    play_case,
)
from tests.contract.v1.normalise import normalise  # noqa: E402

UNK = "[UNK]"
TOKENIZER_CONFIG = {"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": UNK}


# --- the tokenizer -----------------------------------------------------------------------------


def _strings(obj: Any) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for k in sorted(obj) for s in _strings(obj[k])]
    if isinstance(obj, list):
        return [s for x in obj for s in _strings(x)]
    return []


def _script_strings(script: str) -> list[str]:
    """The strings inside the SSE/JSON bodies an engine script writes."""
    out: list[str] = []
    for line in script.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        obj = json.loads(line)
        text = obj.get("write")
        if not isinstance(text, str):
            continue
        for part in text.split("\n"):
            payload = part[len("data: ") :] if part.startswith("data: ") else part
            try:
                out += _strings(json.loads(payload))
            except ValueError:
                pass
    return out


def case_texts(names: list[str]) -> list[str]:
    texts: list[str] = []
    for name in names:
        case = goldens.load_case(name)
        for step in case.steps:
            texts += _strings(step.get("body", {}))
            if "body_raw" in step:
                texts.append(str(step["body_raw"]))
        texts += _script_strings(case.script)
    return texts


def tokenizer_files(texts: list[str]) -> dict[str, bytes]:
    from tokenizers import Tokenizer, models, pre_tokenizers

    pre = pre_tokenizers.Whitespace()
    words = sorted({w for t in texts for w, _ in pre.pre_tokenize_str(t)} - {UNK})
    vocab = {UNK: 0, **{w: i for i, w in enumerate(words, 1)}}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token=UNK))
    tok.pre_tokenizer = pre
    data = json.loads(tok.to_str())
    return {
        "tokenizer.json": (
            json.dumps(data, sort_keys=True, indent=1, ensure_ascii=False) + "\n"
        ).encode(),
        "tokenizer_config.json": (
            json.dumps(TOKENIZER_CONFIG, sort_keys=True, indent=1) + "\n"
        ).encode(),
    }


def _tokenizer_diffs(files: dict[str, bytes]) -> list[str]:
    out = []
    for fname, data in sorted(files.items()):
        path = TOKENIZER_DIR / fname
        if not path.exists():
            out.append(f"_tokenizer: golden missing: {fname}")
        elif path.read_bytes() != data:
            out.append(f"_tokenizer: {fname} differs from the case texts' vocabulary")
    return out


def _write_tokenizer(files: dict[str, bytes]) -> None:
    TOKENIZER_DIR.mkdir(exist_ok=True)
    for fname, data in files.items():
        (TOKENIZER_DIR / fname).write_bytes(data)


# --- recording ---------------------------------------------------------------------------------


def record(names: list[str], root: Path) -> dict[str, dict[str, bytes]]:
    """Every case in ``names``, recorded on fresh servers (one per server kind, in turn)."""
    tmp = TempfileDirs(root)
    out: dict[str, dict[str, bytes]] = {}
    by_server: dict[str, list[str]] = {}
    for name in names:
        by_server.setdefault(goldens.load_case(name).server, []).append(name)
    for server in sorted(by_server):
        with open_server(tmp, server) as dp:
            # The cases that need no extra model first; then the rest, with the extra models
            # loaded once (as the contract tests' module fixture does).
            plain = [n for n in by_server[server] if not goldens.load_case(n).models]
            extra = [n for n in by_server[server] if goldens.load_case(n).models]
            for name in plain:
                print(f"recording {name} ({server})", flush=True)
                out[name] = normalise(play_case(dp, name), goldens.load_case(name))
            needed = tuple(sorted({m for n in extra for m in goldens.load_case(n).models}))
            with extra_models(dp, needed):
                for name in extra:
                    print(f"recording {name} ({server}, with {needed})", flush=True)
                    out[name] = normalise(play_case(dp, name), goldens.load_case(name))
    return out


def _run_diffs(a: dict[str, bytes], b: dict[str, bytes], name: str) -> list[str]:
    out = []
    for fname in sorted(set(a) | set(b)):
        if a.get(fname) != b.get(fname):
            out.append(
                f"{name}/{fname}: differs between two recordings; add a rule in normalise.py\n"
                f"--- first\n{(a.get(fname) or b'').decode('utf-8', 'backslashreplace')}\n"
                f"--- second\n{(b.get(fname) or b'').decode('utf-8', 'backslashreplace')}"
            )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--check", action="store_true", help="compare, write nothing; exit 1 on a diff")
    ap.add_argument("--case", action="append", default=[], help="only this case (repeatable)")
    ap.add_argument("--twice", action="store_true", help="record twice and fail on any difference")
    args = ap.parse_args(argv)

    if os.environ.get("LMW_CONTRACT_TARGET") != "lmw" or not os.environ.get("LMW_BIN"):
        print("needs LMW_CONTRACT_TARGET=lmw and LMW_BIN: run it through make dataplane-goldens")
        return 2
    every = goldens.case_names()
    unknown = sorted(set(args.case) - set(every))
    if unknown:
        print(f"unknown case(s): {unknown}; known: {every}")
        return 2
    names = sorted(args.case) or every

    diffs: list[str] = []
    tok = tokenizer_files(case_texts(every))
    if args.check:
        diffs += _tokenizer_diffs(tok)
    else:
        _write_tokenizer(tok)

    root = Path(tempfile.mkdtemp(prefix="dataplane-goldens-"))
    try:
        runs = [record(names, root / str(i)) for i in range(2 if args.twice else 1)]
    finally:
        shutil.rmtree(root, ignore_errors=True)
    if args.twice:
        for name in names:
            diffs += _run_diffs(runs[0][name], runs[1][name], name)
    for name in names:
        if args.check:
            diffs += goldens.compare(name, runs[0][name])
        elif not diffs:
            goldens.write(name, runs[0][name])
    for d in diffs:
        print(d)
    if diffs:
        print(
            f"{len(diffs)} problem(s); nothing written"
            if not args.check
            else f"{len(diffs)} diff(s)"
        )
        return 1
    print(f"{len(names)} case(s) {'match' if args.check else 'written'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
