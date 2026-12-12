"""Which tokenizer counts a model's tokens, and how to load it without the network.

The engine's real tokenizer is chosen by its launch args: vLLM takes ``--tokenizer`` (a
repo id or a directory) and ``--tokenizer-revision``, and the last value given wins.
The row's ``tokenizer_repo`` is passed to the engine first and ``extra_args`` is appended
after it, so a ``--tokenizer`` in ``extra_args`` beats ``tokenizer_repo``. Only that one
source is ever tried locally; a miss is the caller's business, never another candidate.

``resolve_source`` is pure. ``load_local`` is blocking and reads only the local cache
(``local_files_only=True``): it must never reach the network, since it serves the request
path. ``trust_remote_code=False`` stays hard-coded (#264).

``load_local`` reads only inside ``VW_HF_CACHE_DIR``, whatever an admin put in
``extra_args``. A ``--tokenizer`` path must resolve (symlinks and ``..`` followed) under
the cache's real path. Any other ``--tokenizer`` must be an ``owner/name`` repo id
(``HF_REPO_PATTERN``, with no ``..`` and no part starting with ``.``) that does not also
name something relative to the warden's working directory, which transformers would load
instead of the cache. Every revision follows the row's ``hf_revision`` rule
(``HfRevision``: a branch, tag or commit, never a path), so a ``--tokenizer-revision``
cannot make huggingface_hub read ``refs/../../x``. A refused source is
``TokenizerNotLocal``, so the model is counted by the engine instead.
"""

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from app.models.model_id_flags import TOKENIZER_FLAGS, last_long_flag_value

_COMMIT_LEN = 40


class TokenizerNotLocal(Exception):
    """The tokenizer is not available locally; the message is a one-line reason."""


@dataclass(frozen=True)
class TokenizerSource:
    kind: Literal["path", "repo"]
    ref: str
    revision: str | None
    origin: Literal["extra_args", "tokenizer_repo", "hf_repo"]

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.ref}@{self.revision or ''}"


def _is_commit(rev: str | None) -> bool:
    return (
        isinstance(rev, str)
        and len(rev) == _COMMIT_LEN
        and all(c in "0123456789abcdef" for c in rev)
    )


def resolve_source(model: Any, descriptor: Mapping[str, Any] | None) -> TokenizerSource:
    """The one source the engine counts with. Pure: no I/O.

    Reads ``tokenizer_repo``/``extra_args``/``hf_revision``/``hf_commit``/``backend`` from
    ``descriptor`` when given, else from ``model``; ``hf_repo`` comes from ``model``.
    """

    def field(name: str) -> Any:
        if descriptor is not None:
            return descriptor.get(name)
        return getattr(model, name, None)

    backend = field("backend") or getattr(model, "backend", None) or "vllm"
    hf_repo: str = model.hf_repo
    tokenizer_repo = field("tokenizer_repo") or None
    extra = [str(a) for a in (field("extra_args") or [])]
    flags = TOKENIZER_FLAGS.get(backend)
    flag_tok: str | None = None
    flag_rev: str | None = None
    if flags is not None:
        (tok_full, tok_floor), (rev_full, rev_floor) = flags
        flag_tok = last_long_flag_value(backend, extra, tok_full, tok_floor) or None
        flag_rev = last_long_flag_value(backend, extra, rev_full, rev_floor) or None

    if flag_tok is not None:
        if flag_tok.startswith("/"):
            return TokenizerSource("path", flag_tok, flag_rev, "extra_args")
        return TokenizerSource("repo", flag_tok, flag_rev or "main", "extra_args")

    # Same rule as kv_store.resolve_kv_revisions: the model's own repo takes the model's
    # commit; another repo takes the row's branch if it is one, else main.
    row_rev = field("hf_revision") or "main"
    if tokenizer_repo and tokenizer_repo != hf_repo:
        rev = flag_rev or (row_rev if not _is_commit(row_rev) else "main")
        return TokenizerSource("repo", tokenizer_repo, rev, "tokenizer_repo")
    rev = flag_rev or field("hf_commit") or row_rev
    origin: Literal["tokenizer_repo", "hf_repo"] = "tokenizer_repo" if tokenizer_repo else "hf_repo"
    return TokenizerSource("repo", tokenizer_repo or hf_repo, rev, origin)


def _warm(tok: Any) -> Any:
    # #279: transformers' set_truncation_and_padding mutates the Rust tokenizer
    # on the first encode(s) when tokenizer.json presets padding/truncation.
    # Do that once, single-threaded, so off-loop encodes can't race on it.
    try:
        tok.encode("warmup")
    except Exception:  # noqa: BLE001 -- warm-up is best effort
        pass
    return tok


def _refusal(source: TokenizerSource, hf_cache_dir: Path) -> str | None:
    """Why ``source`` must not be read, or ``None``. The confinement described above."""
    from pydantic import TypeAdapter, ValidationError

    from app.models.schemas import HF_REPO_PATTERN, HfRevision

    if source.revision is not None:
        try:
            TypeAdapter(HfRevision).validate_python(source.revision)
        except ValidationError:
            return "tokenizer revision is not a branch, tag or commit"
    if source.kind == "path":
        try:
            inside = Path(source.ref).resolve().is_relative_to(hf_cache_dir.resolve())
        except (OSError, RuntimeError, ValueError):
            inside = False
        if not (Path(source.ref).is_absolute() and inside):
            return f"tokenizer path {source.ref} is outside the model cache"
        return None
    ref = source.ref
    owner, _, name = ref.partition("/")
    if (
        not re.fullmatch(HF_REPO_PATTERN, ref)
        or ".." in ref
        or owner.startswith(".")
        or name.startswith(".")
    ):
        return f"tokenizer {ref} is neither a path in the model cache nor an owner/name repo id"
    if os.path.lexists(ref):
        # transformers loads an existing directory named like the repo id from the
        # working directory instead of the cache.
        return f"tokenizer {ref} names a directory relative to the working directory"
    return None


def load_local(source: TokenizerSource, hf_cache_dir: Path) -> Any:
    """Load ``source`` from disk only. Blocking. Raises ``TokenizerNotLocal`` on a miss
    or when the source is refused (see the module docstring)."""
    from transformers import AutoTokenizer

    refused = _refusal(source, hf_cache_dir)
    if refused is not None:
        raise TokenizerNotLocal(refused)

    if source.kind == "path":
        try:
            tok = AutoTokenizer.from_pretrained(
                source.ref, local_files_only=True, trust_remote_code=False
            )
        except Exception as exc:  # noqa: BLE001
            raise TokenizerNotLocal(
                f"tokenizer path {source.ref} cannot be loaded here: {_why(exc)}"
            ) from exc
        return _warm(tok)

    last: Exception | None = None
    for cache in (hf_cache_dir, hf_cache_dir / "hub"):
        try:
            tok = AutoTokenizer.from_pretrained(
                source.ref,
                revision=source.revision,
                cache_dir=cache,
                local_files_only=True,
                trust_remote_code=False,
            )
        except Exception as exc:  # noqa: BLE001
            last = exc
            continue
        return _warm(tok)
    raise TokenizerNotLocal(
        f"tokenizer {source.ref}@{source.revision or 'main'} is not in the local cache: "
        f"{_why(last)}"
    )


def _why(exc: BaseException | None) -> str:
    text = " ".join(str(exc or "").split())
    return (text[:160] or type(exc).__name__) if exc is not None else "unknown"
