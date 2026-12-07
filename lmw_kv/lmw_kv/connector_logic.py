"""The vLLM connector's logic, free of vLLM and torch so it is unit-testable anywhere.

``lmw_kv.connector`` is a thin adapter: it turns vLLM objects into the plain values
used here (token ids, ``kv_transfer_params``, per-group block id lists with ``None``
for vLLM's null block) and does the GPU copies this module asks for.

Store layout chosen by the adapter (the daemon only sees namespaces, keys, groups):

- **Keys.** One key chain per request, over the prompt's whole blocks, derived as in
  ``PROTOCOL.md`` with the *model* namespace id (every KV-cache group listed).
- **One store namespace per (KV-cache group, TP rank).** Its id commits to the whole
  model namespace plus that group and rank, and its single group holds that rank's
  bytes of that group for one block. vLLM's hybrid manager gives every group the same
  page size, so these namespaces share the daemon's slot size without waste.
- **Attention groups** are saved for every whole prompt block (a prefix chain).
  **State groups** (GDN / Mamba) are saved only where vLLM materialised a state: the
  last block of a step that ended exactly on a block boundary. A state block is
  stored under the same key as the attention block it ends, so it is sparse.
- **A match** is the longest stored attention prefix shortened to the deepest block
  that also has every state group's snapshot (probed one key at a time, capped).
- **Attribution** (protocol minor 1). Every store namespace is registered with the
  config's ``owner``, one ``model`` tag for the whole model, its group's role and its TP
  rank. Saves carry the request's ``lmw_tenant`` and the scope tag of its ``lmw_scope``;
  loads and hits carry the tenant. No ``pos`` is sent: a block's key is already the same
  in every group and rank, so the daemon's default (``pos = key``) groups a position.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import sys
import threading
import time
from array import array
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Protocol, TypeGuard

from lmw_kv import calib
from lmw_kv.calib import TieredCounts  # noqa: F401  (the client's lookup_many reply)
from lmw_kv.keys import Namespace, namespace_id, root_key
from lmw_kv.scopes import TENANT_BYTES, scope_tag, session_tag

log = logging.getLogger("lmw_kv.connector")


class Outcomes:
    """Match and load outcomes of this process, counted per request (cheap increments)
    and logged at INFO at most once a minute, as the deltas of that minute plus the
    totals, and only when that minute had an outcome other than ``match_ok`` or ``load_ok``. The scheduler process counts the ``match_*`` ones, the worker the ``load_*``
    ones; there is no channel from the connector to the daemon's stats, so the engine log
    is where they are read. ``logger`` is replaced by the connector with vLLM's own."""

    PERIOD_S = 60.0
    #: Outcomes that alone never make a line: the minute went as it should.
    QUIET = frozenset({"match_ok", "load_ok"})

    def __init__(self) -> None:
        self.counts: dict[str, int] = {}
        self.logger: logging.Logger = log
        self._shown: dict[str, int] = {}
        self._at = time.monotonic()
        self._lock = threading.Lock()

    def note(self, name: str) -> None:
        with self._lock:
            self.counts[name] = self.counts.get(name, 0) + 1
        self.maybe_log()

    def maybe_log(self, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            if now - self._at < self.PERIOD_S:
                return False
            self._at = now
            delta = {k: v - self._shown.get(k, 0) for k, v in self.counts.items()}
            delta = {k: v for k, v in delta.items() if v}
            self._shown = dict(self.counts)
            total = dict(self.counts)
        # A minute of only ``match_ok`` and ``load_ok`` has nothing to report.
        if any(k not in self.QUIET for k in delta):
            self.logger.info("KV outcomes, last minute %s, total %s", delta, total)
            return True
        return False


OUTCOMES = Outcomes()

KEY_ENV = "LMW_KV_KEY_FILE"
DEFAULT_MIN_TOKENS = 2048
TIERS = ("ram", "ram+nvme", "nvme")
LAYOUT_VERSION = 1
STATE_PROBES = 16  # single-key state lookups per match, at most
#: The daemon minor with binary frames and the batch calls (``begin_saves``,
#: ``commit_saves``, ``lookup_many``): the connector needs it.
BATCH_MIN_MINOR = 5
#: The daemon minor that knows staging namespaces (``nvme``, disk only).
STAGING_MIN_MINOR = 2
#: A load window that gets no slot is retried this often, this far apart (spec 4.3).
LOAD_EMPTY_RETRIES = 8
LOAD_RETRY_S = 0.025
#: After those fast retries a window that still gets no slot polls this often. On d5 (24 GiB
#: pool, 3 requests in flight, a 55k prompt needs ~5k slots on each of 4 ranks) the windows
#: of concurrent loads and saves can hold the whole pool for seconds, and the old budget of
#: 0.2 s failed the load ("incomplete") while the blocks were still stored and the slots
#: about to free. Waiting is only worth it up to about the cost of recomputing.
LOAD_SLOW_RETRY_S = 0.1
#: Cap on what a window waits for slots (the sum of its sleeps) before the load fails. The
#: scheduler sets each load's own budget from the cost model (``slot_wait_budget``): waiting
#: is worth only what loading still saves over recomputing.
LOAD_SLOT_WAIT_S = 8.0
LOAD_RETRY_BUDGET_S = LOAD_SLOT_WAIT_S
#: The daemon's limit on a ``begin_load`` tag, in UTF-8 bytes (a longer one is a bad request).
LOAD_TAG_MAX_BYTES = 255

# ---- configuration ------------------------------------------------------------


@dataclass(frozen=True)
class ConnectorConfig:
    socket: str
    tiers: str
    min_tokens: int
    #: The commits LM Warden resolved the model and tokenizer revisions to (40 hex), or
    #: None. Without them the connector stays off: a branch name such as ``main`` moves.
    revision: str | None = None
    tokenizer_revision: str | None = None
    #: Who holds the store namespaces (LM Warden's model row id); ``""`` is the legacy owner.
    owner: str = ""


def parse_config(extra: Mapping[str, Any] | None) -> ConnectorConfig | None:
    """``kv_connector_extra_config`` -> config, or None (the connector stays off)."""
    if not isinstance(extra, Mapping):
        return None
    sock, tiers, mt = extra.get("socket"), extra.get("tiers"), extra.get("min_tokens")
    if not isinstance(sock, str) or not sock or tiers not in TIERS:
        return None
    if mt is None:
        mt = DEFAULT_MIN_TOKENS
    if isinstance(mt, bool):
        return None
    try:
        min_tokens = int(mt)
    except (TypeError, ValueError):
        return None
    if min_tokens < 0:
        return None
    owner = extra.get("owner", "")
    if not isinstance(owner, str):
        return None
    rev, tok = extra.get("revision"), extra.get("tokenizer_revision")
    return ConnectorConfig(
        sock,
        str(tiers),
        min_tokens,
        rev if isinstance(rev, str) else None,
        tok if isinstance(tok, str) else None,
        owner,
    )


def is_commit(rev: object) -> bool:
    """A full 40-hex commit sha (lower case, as the HF cache writes it)."""
    return isinstance(rev, str) and len(rev) == 40 and all(c in "0123456789abcdef" for c in rev)


def namespace_revisions(
    cfg: ConnectorConfig, engine_revision: object, engine_tokenizer_revision: object
) -> tuple[str, str]:
    """The (model, tokenizer) commits the namespace is keyed by; ValueError keeps the tier off.

    They come from LM Warden, which resolves the row's revision to the commit in the HF
    cache that the engine loads. Never a branch name: ``main`` moves, and a re-pull would
    then serve KV computed with older weights. A commit the engine was started with must
    agree with the resolved one.
    """
    rev, tok = cfg.revision, cfg.tokenizer_revision
    if not is_commit(rev):
        raise ValueError("the model revision is not resolved to a commit")
    if not is_commit(tok):
        raise ValueError("the tokenizer revision is not resolved to a commit")
    assert rev is not None and tok is not None
    if is_commit(engine_revision) and engine_revision != rev:
        raise ValueError(f"engine revision {engine_revision} != resolved commit {rev}")
    if is_commit(engine_tokenizer_revision) and engine_tokenizer_revision != tok:
        raise ValueError(
            f"engine tokenizer revision {engine_tokenizer_revision} != resolved commit {tok}"
        )
    return rev, tok


def uses_nvme(tiers: str) -> bool:
    """``ram+nvme`` and ``nvme`` write blocks to NVMe and load them back; ``ram`` never does."""
    return tiers in ("ram+nvme", "nvme")


def uses_staging(tiers: str) -> bool:
    """``nvme`` (disk only): RAM holds a block only while it moves to or from the disk."""
    return tiers == "nvme"


def store_speaks(hello: Mapping[str, Any]) -> bool:
    """Does this daemon take the connector's calls? The connector saves a whole step in
    one binary frame (protocol minor 5); with an older daemon it stays off (fail open)."""
    minor = hello.get("minor", 0)
    return isinstance(minor, int) and not isinstance(minor, bool) and minor >= BATCH_MIN_MINOR


def store_supports(tiers: str, hello: Mapping[str, Any]) -> bool:
    """Can this daemon serve ``tiers``? Disk only needs staging namespaces (minor 2)."""
    if not uses_staging(tiers):
        return True
    minor = hello.get("minor", 0)
    return isinstance(minor, int) and not isinstance(minor, bool) and minor >= STAGING_MIN_MINOR


def load_tag(value: str) -> str:
    """``value`` as a ``begin_load`` tag: itself when the daemon takes it, else its
    SHA-256 hex (64 characters, the same for the same value, so a request still counts
    once). A string that is not valid UTF-8 is hashed too."""
    try:
        if len(value.encode("utf-8")) <= LOAD_TAG_MAX_BYTES:
            return value
    except UnicodeEncodeError:  # a lone surrogate
        pass
    return hashlib.sha256(value.encode("utf-8", "surrogatepass")).hexdigest()


def window_blocks(pool_bytes: int, block_bytes: int, ranks: int) -> int:
    """Blocks one load window pins: half the pool's slots, shared by every rank (spec 4.3)."""
    return max(1, (pool_bytes // block_bytes) // (2 * max(1, ranks)))


def read_secret(path: str | None) -> bytes | None:
    """The 32-byte key from a ``v1:<64 hex>`` file, or None if missing or malformed."""
    if not path:
        return None
    try:
        with open(path, encoding="utf-8") as f:
            first = f.readline().strip()
    except (OSError, UnicodeDecodeError):
        return None
    version, sep, hexkey = first.partition(":")
    if version != "v1" or not sep or len(hexkey) != 64:
        return None
    try:
        return bytes.fromhex(hexkey)
    except ValueError:
        return None


def parse_scope(value: Any) -> bytes | None:
    """``lmw_scope`` (hex) -> salt bytes; ``b""`` when absent; None when malformed."""
    if value is None or value == "":
        return b""
    if not isinstance(value, str):
        return None
    try:
        salt = bytes.fromhex(value)
    except ValueError:
        return None
    return salt if len(salt) <= 255 else None


_HEX = frozenset("0123456789abcdefABCDEF")


def parse_tenant(value: Any) -> bytes | None:
    """``lmw_tenant`` (hex) -> the 16-byte tenant tag; ``b""`` when absent or empty (shared,
    unattributed); None when malformed (the request is not cached)."""
    if value is None or value == "":
        return b""
    if not isinstance(value, str) or len(value) != 2 * TENANT_BYTES or not _HEX.issuperset(value):
        return None
    return bytes.fromhex(value)


def fold_cache_salt(scope: bytes, cache_salt: Any) -> bytes | None:
    """The block-key salt for a request: its scope, with vLLM's ``cache_salt`` folded in.

    No ``cache_salt`` (None or empty) leaves the scope as it is, so the keys do not
    change. Otherwise the salt is a SHA-256 over the scope and the cache salt: two
    cache salts on one prefix never share a block. None (never cached) when the cache
    salt is not a string.
    """
    if cache_salt is None or cache_salt == "":
        return scope
    if not isinstance(cache_salt, str):
        return None
    return hashlib.sha256(
        b"lmw-cache-salt\x00" + bytes([len(scope)]) + scope + cache_salt.encode("utf-8")
    ).digest()


@dataclass(frozen=True, init=False, repr=False)
class BlockScope:
    """A request's block-key salt and the scope tag of its raw scope, made together.

    The only constructor takes the raw ``lmw_scope`` bytes, so a save under an isolation
    scope cannot be expressed without that scope's tag (the daemon cannot tell: a folded
    client ``cache_salt`` is legitimately untagged). The raw scope itself is not kept.
    ValueError when the cache salt cannot be folded (not a string, not UTF-8).
    """

    salt: bytes  # sent as ``begin_save`` ``scope``; the block keys derive from it
    tag: bytes  # ``scopes.scope_tag(raw)``: empty for a sharing request

    def __init__(self, raw: bytes, cache_salt: Any = None) -> None:
        salt = fold_cache_salt(raw, cache_salt)
        if salt is None:
            raise ValueError("cache_salt is not a string")
        object.__setattr__(self, "salt", salt)
        object.__setattr__(self, "tag", scope_tag(raw))

    def __repr__(self) -> str:  # the salt and the tag are secrets of the key holder
        return f"BlockScope(isolated={bool(self.tag)})"


# ---- namespaces ---------------------------------------------------------------


@dataclass(frozen=True)
class GroupDesc:
    """One vLLM KV-cache group, as far as identity goes."""

    gid: int
    kind: str  # the spec class name, e.g. FullAttentionSpec, MambaSpec
    n_layers: int
    page_bytes: int  # the spec's page_size_bytes (identity only)
    is_state: bool  # Mamba / GDN state: saved sparsely
    eagle: bool = False
    window: bool = False  # sliding-window group: slots outside the window are null on load
    window_tokens: int = (
        0  # >0: only the blocks covering the last N tokens are kept (saved at a prompt's end)
    )
    #: a ring buffer (vLLM's ``CircularBufferManager``) whose capacity divides the block
    #: size, e.g. Qwen4's QSA indexer holding its open compression group: at every block
    #: boundary it holds nothing a restored prefix needs, so it is never matched, saved or
    #: loaded
    ring: bool = False

    @property
    def name(self) -> str:
        return f"g{self.gid}.{self.kind}"


#: The state-layer copy layout, part of a hybrid model's namespace: bumping it retires every
#: state block saved by an earlier layout (see ``state_page_geometry``).
STATE_LAYOUT = 2


def state_page_geometry(
    block_stride_bytes: int, part_bytes: Sequence[int], page_bytes: int
) -> tuple[int, int]:
    """(bytes between consecutive blocks, bytes to copy per block) of one state layer.

    ``part_bytes`` are the bytes per block of each tensor vLLM hands the layer (conv and
    ssm on upstream vLLM, one packed tensor on others). One tensor: its own block stride
    and its own bytes, never the (possibly padded) page, which on a block-major layout
    would reach into the next layer's data. Several tensors: the page they share, as
    upstream lays them out back to back inside it.
    """
    if block_stride_bytes <= 0 or page_bytes <= 0 or not part_bytes:
        raise ValueError("bad state layer geometry")
    if len(part_bytes) == 1:
        size = min(int(part_bytes[0]), page_bytes)
        if size > block_stride_bytes:
            raise ValueError("a state block is larger than the distance between blocks")
        return block_stride_bytes, size
    return max(block_stride_bytes, page_bytes), page_bytes


def role_of(group: GroupDesc) -> str:
    """The ``register_ns`` role of a group: ``mtp``, ``gdn_state`` or ``attention``."""
    if group.eagle:
        return "mtp"
    if group.is_state:
        return "gdn_state"
    return "attention"


def model_namespace(
    *,
    model_repo: str,
    revision: str,
    tokenizer: str,
    kv_dtype: str,
    block_size: int,
    groups: Sequence[GroupDesc],
    tp: int,
    pp: int,
    engine_family: str,
    layout_extra: str = "",
) -> Namespace:
    """The namespace every key of this engine derives from."""
    if block_size <= 0:
        raise ValueError(f"bad block size {block_size}")
    gs = sorted(groups, key=lambda g: g.gid)
    layout = "|".join(
        f"{g.name}:x{g.n_layers}:p{g.page_bytes}" + (":eagle" if g.eagle else "") for g in gs
    )
    if layout_extra:
        layout += ";" + layout_extra
    return Namespace(
        model_repo=model_repo,
        revision_sha=revision,
        tokenizer_sha=tokenizer,
        kv_dtype=kv_dtype,
        block_size=block_size,
        attention_layout=layout,
        kv_groups=tuple(g.name for g in gs),
        tp=tp,
        pp=pp,
        engine_family=engine_family,
        layout_version=LAYOUT_VERSION,
    )


def store_group_name(group: GroupDesc, rank: int) -> str:
    return f"{group.name}@tp{rank}"


def store_namespace(model_ns: Namespace, group: GroupDesc, rank: int) -> Namespace:
    """Where one rank's bytes of one group live: the model namespace narrowed to them."""
    return replace(model_ns, kv_groups=(store_group_name(group, rank),))


# ---- keys and matching --------------------------------------------------------


def block_keys_for(
    secret: bytes, salt: bytes, ns_id: bytes, token_ids: Iterable[int], block_size: int
) -> list[bytes]:
    """Chained keys of the whole blocks of ``token_ids`` (``keys.block_key``, batched)."""
    toks = array("I", token_ids)
    if toks.itemsize != 4:  # pragma: no cover - no mainstream platform
        raise RuntimeError("array('I') is not 32-bit here")
    if sys.byteorder != "little":  # pragma: no cover
        toks.byteswap()
    n = len(toks) // block_size
    raw = toks.tobytes()
    step = 4 * block_size
    prefix = b"blk\x00" + bytes([len(salt)]) + salt + ns_id
    parent = root_key(secret, salt, ns_id)
    keys = []
    for i in range(n):
        parent = hmac.digest(secret, prefix + parent + raw[i * step : (i + 1) * step], "sha256")
        keys.append(parent)
    return keys


def matched_beyond_gpu(num_computed_tokens: int, ext_blocks: int, block_size: int) -> int:
    """Tokens the store adds beyond what the GPU prefix cache already has."""
    return max(0, ext_blocks * block_size - num_computed_tokens)


def max_load_blocks(num_prompt_tokens: int, block_size: int) -> int:
    """Whole blocks loadable: vLLM must still compute at least the last prompt token."""
    return max(0, num_prompt_tokens - 1) // block_size


def save_admitted(num_prompt_tokens: int, min_tokens: int) -> bool:
    return num_prompt_tokens >= min_tokens


def in_bounds(offset: object, nbytes: int, limit: int) -> TypeGuard[int]:
    """A slot offset from the daemon is usable only if it lies wholly inside the mapping."""
    return (
        isinstance(offset, int)
        and not isinstance(offset, bool)
        and offset >= 0
        and offset + nbytes <= limit
    )


def window_positions(g: GroupDesc, end_block: int, bs: int) -> range:
    """Block positions a windowed group needs for a prefix of ``end_block`` blocks."""
    first = max(0, (end_block * bs - g.window_tokens) // bs)
    return range(min(first, end_block), end_block)


def chunk_blocks_for(chunk_tokens: int, bs: int) -> int:
    """Blocks in a chunk of ``chunk_tokens`` tokens: rounded up to whole blocks; 0 when off."""
    if chunk_tokens <= 0:
        return 0
    return max(1, -(-chunk_tokens // max(bs, 1)))


def _env_tokens(name: str) -> int:
    try:
        return max(0, int(os.environ.get(name) or 0))
    except ValueError:
        log.warning("%s is not a whole number; ignored", name)
        return 0


def matched_blocks(
    lookup: Callable[[bytes, list[bytes]], int],
    attn_ns: Sequence[bytes],
    state_ns: Sequence[bytes],
    keys: Sequence[bytes],
    probes: int = STATE_PROBES,
    windows: Sequence[tuple[bytes, GroupDesc]] = (),
    bs: int = 1,
    lookup_many: LookupMany | None = None,
    info: dict[str, Any] | None = None,
    chunk_blocks: int = 0,
) -> int:
    """Leading blocks loadable: stored in every attention group, and with every state
    group's snapshot at the last one. Any failure is a miss (0).

    ``info`` (batched path only), when given, is filled with what the daemon said of the
    tiers (minor 6): ``ram_lead`` (leading blocks in RAM, at most the answer), ``nvme``
    (NVMe-only blocks in the prefix) and ``lines`` (the daemon's cost model); keys are
    absent when the daemon is older (the tiers are unknown).

    With ``lookup_many`` (the daemon's batched lookup) the whole answer takes three calls
    at most, whatever the number of groups: one for the attention groups, one for every
    probe of the state and window groups, and, when none of those found an anchor, one
    more for the ``DEEP_PROBES`` positions below them. With ``chunk_blocks`` (per-chunk window
    storage on, batched path only) one more call looks at the chunk boundaries below those."""
    try:
        if lookup_many is not None:
            return _matched_batched(
                lookup_many, attn_ns, state_ns, keys, probes, windows, bs, info, chunk_blocks
            )
        n = len(keys)
        for ns in attn_ns:
            if n == 0:
                return 0
            n = min(n, int(lookup(ns, list(keys[:n]))))
        if info is not None:
            info["attn_n"] = n
        if n <= 0 or not (state_ns or windows):
            return max(n, 0)
        for i in range(n - 1, max(n - 1 - probes, -1), -1):
            if not all(int(lookup(ns, [keys[i]])) >= 1 for ns in state_ns):
                continue
            ok = True
            for ns, g in windows:
                pos = window_positions(g, i + 1, bs)
                if int(lookup(ns, [keys[j] for j in pos])) < len(pos):
                    ok = False
                    break
            if ok:
                return i + 1
        return 0
    except Exception as exc:  # fail open
        log.debug("lookup failed, treating as a miss: %s", exc)
        return 0


#: ``Client.lookup_many``: the stored-prefix length of each (namespace id, keys) query. The
#: list is a ``TieredCounts`` when the daemon speaks minor 6.
LookupMany = Callable[[Sequence[tuple[bytes, Sequence[bytes]]]], "list[int] | None"]


def _note_tiers(info: dict[str, Any], counts: Sequence[int], n: int) -> None:
    """Fold the attention groups' tier reports into ``info`` for a prefix of ``n`` blocks."""
    lines = getattr(counts, "lines", None)
    if lines:
        info["lines"] = lines
    tiers = getattr(counts, "tiers", None)
    if not tiers or len(tiers) != len(counts):
        return
    try:
        lead = min(int(t[0]) for t in tiers)
        at = next(i for i, c in enumerate(counts) if c == n)  # a group whose walk ended at n
        info["ram_lead"] = max(0, min(lead, n))
        info["nvme"] = max(0, min(int(tiers[at][2]), n))
    except (StopIteration, IndexError, TypeError, ValueError):
        info.pop("ram_lead", None)


def _matched_batched(
    lookup_many: LookupMany,
    attn_ns: Sequence[bytes],
    state_ns: Sequence[bytes],
    keys: Sequence[bytes],
    probes: int,
    windows: Sequence[tuple[bytes, GroupDesc]],
    bs: int,
    info: dict[str, Any] | None = None,
    chunk_blocks: int = 0,
) -> int:
    """``matched_blocks`` in at most three daemon calls (four with ``chunk_blocks``). The same answer as the call-per-group walk:
    the shortest stored prefix over the attention groups, then the last block at or
    before it (within ``probes``) where every state and window group is whole."""
    n = len(keys)
    if n == 0:
        return 0
    if attn_ns:
        key_list = list(keys)  # one list object: sent once for every group
        counts = lookup_many([(ns, key_list) for ns in attn_ns])
        if counts is None:
            return 0
        n = min(n, *counts)
        if info is not None:
            info["attn_n"] = n  # before the state and window anchors are probed
            _note_tiers(info, counts, n)
    if n <= 0 or not (state_ns or windows):
        return max(n, 0)
    top = n
    found = _anchor_at(
        lookup_many, state_ns, windows, keys, bs, range(n - 1, max(n - 1 - probes, -1), -1)
    )
    if found == 0:
        # No anchor in the last ``probes`` blocks: the deepest whole one
        # below them, in one more call of at most DEEP_PROBES positions, not nothing.
        lo = max(top - probes - DEEP_PROBES, -1)
        found = _anchor_at(
            lookup_many, state_ns, windows, keys, bs, range(top - 1 - probes, lo, -1)
        )
    if found == 0 and chunk_blocks > 0 and windows:
        # Windows stored per chunk sit only at chunk boundaries (block counts that are
        # multiples of ``chunk_blocks``): look at those below the consecutive probes.
        top_m = max(top - probes - DEEP_PROBES, 0) // chunk_blocks
        if top_m > 0:
            first = top_m * chunk_blocks - 1
            stop = max(first - DEEP_PROBES * chunk_blocks, -1)
            found = _anchor_at(
                lookup_many, state_ns, windows, keys, bs, range(first, stop, -chunk_blocks)
            )
    return found


#: ``matched_blocks``: how many more positions below the ``probes`` are searched for an
#: anchor (state or window snapshot) when none is near the end.
DEEP_PROBES = 240


def _anchor_at(
    lookup_many: LookupMany,
    state_ns: Sequence[bytes],
    windows: Sequence[tuple[bytes, GroupDesc]],
    keys: Sequence[bytes],
    bs: int,
    ends: range,
) -> int:
    """The highest ``i + 1`` for ``i`` in ``ends`` (highest first) where every state and
    window group is whole at block ``i``; 0 if none (one daemon call)."""
    if len(ends) == 0:
        return 0
    queries: list[tuple[bytes, Sequence[bytes]]] = []
    for i in ends:
        queries += [(ns, [keys[i]]) for ns in state_ns]
        queries += [(ns, [keys[j] for j in window_positions(g, i + 1, bs)]) for ns, g in windows]
    got = lookup_many(queries)
    if got is None:
        return 0
    per = len(state_ns) + len(windows)
    for at, i in enumerate(ends):
        row = zip(queries[at * per : (at + 1) * per], got[at * per : (at + 1) * per], strict=True)
        if all(found >= len(q[1]) for q, found in row):
            return i + 1
    return 0


# ---- load or recompute ---------------------------------------------------------


POLICY_ENV = "LMW_KV_LOAD_POLICY"
MIN_LOAD_ENV = "LMW_KV_MIN_LOAD_TOKENS"
#: ``LMW_KV_PREFETCH=0`` turns the lookup-time promotion of NVMe blocks off.
PREFETCH_ENV = "LMW_KV_PREFETCH"
#: Most attention blocks one request asks the daemon to promote (the rest load from NVMe).
PREFETCH_MAX_BLOCKS = 512
#: After a failed ``prefetch`` call (an older daemon, a busy one) none is sent for this long.
PREFETCH_PAUSE_S = 30.0
POLICIES = ("always", "calibrated")
#: ``LMW_KV_WINDOW_CHUNK_TOKENS=N`` (N > 0): store each sliding-window group's trailing window at
#: every N-token boundary of a prompt, not only at the prompt's end, so a later prompt that shares
#: only the first part of it can resume there. Off (0) by default: it stores the window groups'
#: bytes for (nearly) every token. Rounded up to a whole number of blocks.
WINDOW_CHUNK_ENV = "LMW_KV_WINDOW_CHUNK_TOKENS"
#: The chunk size the shadow counters assume when the feature is off (what LMCache uses).
SHADOW_CHUNK_ENV = "LMW_KV_SHADOW_CHUNK_TOKENS"
DEFAULT_SHADOW_CHUNK_TOKENS = 256
#: ``_note_session``: at most this many keys of a chain are noted, one every this many blocks
#: back from the end, so a prefix cut short by an eviction can still be found.
SESSION_TIPS = 8
SESSION_TIP_STEP = 32
#: The shadow counters are sent to the daemon at most this often (seconds).
SHADOW_FLUSH_S = 5.0


def slot_wait_budget(
    lines: Mapping[str, calib.Line],
    ram_tokens: int,
    nvme_tokens: int,
    cap: float = LOAD_SLOT_WAIT_S,
) -> float:
    """Seconds a load may wait for slots: recompute(prefix) - load(prefix) by the cost model,
    at least 0, at most ``cap``. Past that, recomputing is faster than waiting and then
    loading, so the load gives up (the request recomputes)."""
    tokens = ram_tokens + nvme_tokens
    if tokens <= 0:
        return 0.0
    load = (lines["ram"].cost(ram_tokens) if ram_tokens else 0.0) + (
        lines["nvme"].cost(nvme_tokens) if nvme_tokens else 0.0
    )
    return min(max(lines["compute"].cost(tokens) - load, 0.0), cap)


#: While a tier's load line is still the default (fewer than ``calib.MIN_SAMPLES`` real
#: samples) a load is skipped only when it is smaller than this many tokens.
UNFITTED_MIN_LOAD_TOKENS = 1000


@dataclass(frozen=True)
class LoadDecision:
    """What to do with the ``n`` stored blocks past the GPU's own: load up to ``blocks``
    (absolute block count; ``blocks`` at or below the GPU's means load nothing)."""

    blocks: int
    loaded_ram: int = 0  # tokens
    loaded_nvme: int = 0
    skipped_ram: int = 0
    skipped_nvme: int = 0
    why: str = ""
    partial: bool = False  # loads a shorter prefix than the store holds

    @property
    def skipped(self) -> int:
        return self.skipped_ram + self.skipped_nvme


def decide_load(
    lines: Mapping[str, calib.Line],
    bs: int,
    computed_tokens: int,
    n: int,
    ram_lead: int | None,
    nvme_blocks: int | None,
    floor: int = 0,
) -> LoadDecision:
    """Load the part of the stored prefix that loading wins, recompute the rest.

    Blocks ``[computed_tokens // bs, n)`` are the candidates; the first ``ram_lead``
    blocks of the prefix are in RAM, the rest (``nvme_blocks`` of them NVMe-only, the
    others RAM) are behind the first NVMe block. Loading costs ``a + b*tokens`` per tier
    used; recomputing costs ``d*tokens`` more than the GPU computes anyway (the
    intercept, and at least the last token, is paid either way). Three options: nothing,
    the RAM head, everything; the one that saves the most seconds wins, and a load of
    fewer than ``floor`` tokens is not worth its call. A tier whose load line is not yet fitted from real samples is always taken
    unless the load is under ``UNFITTED_MIN_LOAD_TOKENS``. Unknown tiers (an older daemon):
    load everything, as before.
    """
    start = computed_tokens // bs
    if n <= start:
        return LoadDecision(start, why="nothing past the GPU prefix")
    total = (n - start) * bs
    if ram_lead is None:
        return LoadDecision(n, total, 0, why="tiers unknown: load all")
    ram, nv, d = lines["ram"], lines["nvme"], lines["compute"].b
    head_b = max(0, min(ram_lead, n) - start)
    tail_b = (n - start) - head_b
    nvme_b = min(max(nvme_blocks if nvme_blocks is not None else tail_b, 0), tail_b)
    head, tail_nvme, tail_ram = head_b * bs, nvme_b * bs, (tail_b - nvme_b) * bs

    def tier_s(line: calib.Line, tokens: int) -> float:
        if not tokens:
            return 0.0
        if not line.fitted and tokens >= UNFITTED_MIN_LOAD_TOKENS:
            return 0.0  # no real samples yet: load-favouring (a default is not evidence)
        return line.cost(tokens)

    def load_s(ram_t: int, nvme_t: int) -> float:
        return tier_s(ram, ram_t) + tier_s(nv, nvme_t)

    options: list[tuple[float, int, int, int]] = []  # benefit s, blocks, ram tokens, nvme tokens
    if head >= max(floor, 1) and tail_b > 0:
        options.append((d * head - load_s(head, 0), start + head_b, head, 0))
    if total >= max(floor, 1):
        ram_t = head + tail_ram
        options.append((d * total - load_s(ram_t, tail_nvme), n, ram_t, tail_nvme))
    best = max(options, default=None)
    if best is None or best[0] <= 0:
        why = f"recompute cheaper: RAM {head} + NVMe {tail_nvme} + RAM-tail {tail_ram} tokens"
        if total < floor:
            why = f"under the {floor}-token floor"
        return LoadDecision(start, 0, 0, head + tail_ram, tail_nvme, why)
    _, blocks, ram_t, nvme_t = best
    if blocks >= n:
        return LoadDecision(n, ram_t, nvme_t, why="load all")
    why = f"loaded RAM {ram_t}, skipped NVMe {tail_nvme}: recompute cheaper"
    return LoadDecision(blocks, ram_t, 0, tail_ram, tail_nvme, why, True)


# ---- what crosses from the scheduler to the workers ---------------------------


@dataclass
class LoadEntry:
    gid: int
    keys: list[bytes]
    block_ids: list[int]
    state: bool = False  # a GDN / Mamba snapshot, not prefix tokens


@dataclass
class LoadJob:
    req_id: str
    tag: str
    tokens: int
    entries: list[LoadEntry]
    doomed: bool = False  # a block it must fill is missing: fail it, never half-load
    tenant: bytes = field(default=b"", repr=False)  # takes over the loaded blocks' charge
    #: most seconds a window waits for slots (``slot_wait_budget``) before the job fails
    slot_wait_s: float = LOAD_SLOT_WAIT_S


@dataclass
class SaveEntry:
    key: bytes
    parent: bytes
    block_scope: BlockScope
    gid: int
    block_id: int
    tenant: bytes = field(default=b"", repr=False)  # pays for the block
    #: The block's index in its prefix chain (the daemon's parent check); None for a
    #: state block, whose parent belongs to the attention chain.
    depth: int | None = None
    #: A per-chunk window snapshot that is not the prompt's end anchor: the store keeps it in
    #: spare RAM only and drops it first (protocol minor 12).
    spec: bool = False

    @property
    def scope(self) -> bytes:
        return self.block_scope.salt

    @property
    def scope_tag(self) -> bytes:
        return self.block_scope.tag


@dataclass
class StepPlan:
    loads: list[LoadJob] = field(default_factory=list)
    saves: list[SaveEntry] = field(default_factory=list)


# ---- scheduler side -----------------------------------------------------------


def _batched(lookup: Any) -> LookupMany | None:
    """The ``lookup_many`` of the client whose bound ``lookup`` this is, if it has one."""
    many = getattr(getattr(lookup, "__self__", None), "lookup_many", None)
    return many if callable(many) else None


class _LookupClient(Protocol):
    def lookup(self, ns_id: bytes, keys: list[bytes]) -> int: ...


#: What the scheduler counts for the daemon's ``stats.shadow`` (``Store.record_shadow``).
_SHADOW_KEYS = ("lookups", "lookups_missed", "matched_tokens", "hypothetical_tokens")


@dataclass
class _Req:
    keys: list[bytes]
    root: bytes
    scope: BlockScope
    tag: str
    prompt_len: int
    tenant: bytes = field(default=b"", repr=False)
    saved_upto: int = 0  # blocks [0, saved_upto) are stored or already sent to save
    #: per window group: positions below this are already offered for saving (per-chunk windows)
    win_saved: dict[int, int] = field(default_factory=dict)
    #: ``lmw_warm`` of the request, the api's lookup ref of its session: when set, the store is
    #: told where this session's prefix ends when the request finishes (``_note_session``)
    session: str = ""
    warm: bool = False
    matched: int = 0  # blocks the last match found
    computed: int = 0  # GPU-computed tokens at the last match
    #: state-group positions already sent to save from vLLM's boundary-state hand-off
    states_saved: set[tuple[int, int]] = field(default_factory=set)

    @property
    def salt(self) -> bytes:
        return self.scope.salt

    @property
    def scope_tag(self) -> bytes:
        return self.scope.tag


BlockLists = Sequence[Sequence[int | None]]  # per group, per block position; None = null
#: vLLM's exact Mamba / GDN boundary-state hand-off for one step, where the engine has it
#: (``SchedulerOutput.kv_connector_block_state.boundary_state_offloads``): request id ->
#: (KV-cache group id, block id, boundary in tokens). Such engines keep states sparsely and
#: relocate them inside the block table, so a state cannot be read by position there.
BoundaryStates = Mapping[str, Sequence[tuple[int, int, int]]]


#: Bound on the refused-request set, should ``finished`` never come for some.
_MAX_REFUSED = 65536
#: A request vLLM asks about again (it waits for GPU blocks) reuses its last lookup for this
#: long instead of asking the daemon again: every scheduler step would otherwise repeat the
#: probes and the prefetch request, and under load that flood slows the daemon's real loads.
RESOLVE_REUSE_S = 2.0
#: Every this many decisions that skip a fitted tier's NVMe tokens as "recompute cheaper",
#: one loads them anyway, so the NVMe line keeps getting samples: a line made slow by a
#: busy minute would otherwise never be measured again and loads from NVMe would stay off.
EXPLORE_EVERY = 8


class SchedulerLogic:
    """Scheduler-side decisions. Only ``lookup`` touches the daemon (short deadline)."""

    def __init__(
        self,
        client: _LookupClient,
        secret: bytes,
        cfg: ConnectorConfig,
        model_ns_id: bytes,
        groups: Sequence[GroupDesc],
        store_ns_ids: Mapping[int, bytes],
        block_size: int,
        probes: int = STATE_PROBES,
        async_lookup: Callable[[bytes, list[bytes]], int] | None = None,
        async_max_s: float = 1.0,
        policy: str | None = None,
        min_load_tokens: int | None = None,
        prefetch: bool | None = None,
        window_chunk_tokens: int | None = None,
        shadow_chunk_tokens: int | None = None,
    ) -> None:
        """``window_chunk_tokens`` (default ``LMW_KV_WINDOW_CHUNK_TOKENS``, else 0 = off): store
        each window group's trailing window at every chunk boundary of a prompt, so a prefix
        can be resumed part-way through (see ``_plan_saves``). ``shadow_chunk_tokens``
        (default ``LMW_KV_SHADOW_CHUNK_TOKENS``, else 256): the chunk the always-on shadow
        counters assume (``_note_shadow``); the feature's own chunk when it is on.
        ``prefetch``: after a lookup that found NVMe-only blocks, ask the daemon to
        promote them into RAM in the background (``Client.prefetch``, minor 7), so the load
        finds them there or a request that was not loaded leaves them for the next one;
        default on unless ``LMW_KV_PREFETCH=0``. ``policy``: ``calibrated`` (default) loads only what the daemon's cost model says
        beats recomputing it, ``always`` loads the whole stored prefix (the behaviour before
        minor 6); default ``LMW_KV_LOAD_POLICY``. ``min_load_tokens``: never load fewer
        tokens than this (default ``LMW_KV_MIN_LOAD_TOKENS``, else 0: the model's own
        break-even is the floor).

        ``async_lookup``: a lookup with a generous deadline, run on a background thread.
        ``match`` then answers ``None`` ("ask again") until it is done, so a daemon busy
        with saves never stalls the engine's scheduler and a slow lookup is not a miss.
        Without it, lookups run inline under the client's short deadline."""
        self._client = client
        pol = (policy if policy is not None else os.environ.get(POLICY_ENV, "")).strip().lower()
        if pol and pol not in POLICIES:
            log.warning("%s=%r is not one of %s; using calibrated", POLICY_ENV, pol, POLICIES)
        self._policy = pol if pol in POLICIES else "calibrated"
        try:
            self._floor = max(
                0,
                int(
                    min_load_tokens
                    if min_load_tokens is not None
                    else os.environ.get(MIN_LOAD_ENV) or 0
                ),
            )
        except ValueError:
            self._floor = 0
        self._prefetch = (
            os.environ.get(PREFETCH_ENV, "1").strip() != "0" if prefetch is None else prefetch
        ) and callable(getattr(client, "prefetch", None))
        self._prefetch_pause_until = 0.0
        self._chunk_blocks = chunk_blocks_for(
            window_chunk_tokens
            if window_chunk_tokens is not None
            else _env_tokens(WINDOW_CHUNK_ENV),
            block_size,
        )
        shadow_tokens = (
            shadow_chunk_tokens
            if shadow_chunk_tokens is not None
            else (_env_tokens(SHADOW_CHUNK_ENV) or DEFAULT_SHADOW_CHUNK_TOKENS)
        )
        self._shadow_blocks = self._chunk_blocks or chunk_blocks_for(shadow_tokens, block_size)
        self._shadow: dict[str, int] = dict.fromkeys(_SHADOW_KEYS, 0)
        self._shadow_lock = threading.Lock()
        self._shadow_at = time.monotonic()
        self._shadow_pause_until = 0.0
        self._session_pause_until = 0.0
        self._store_ns_ids = dict(store_ns_ids)
        self._budget: dict[str, float] = {}  # req id -> its load's slot-wait budget
        # req id -> (computed tokens, stored blocks, blocks to load, when) of its last lookup
        self._resolved: dict[str, tuple[int, int, int, float]] = {}
        self._prefetched: set[str] = set()  # requests whose prefetch was asked for
        self._nvme_skips = 0  # decisions that skipped fitted NVMe tokens (``EXPLORE_EVERY``)
        self._decided: set[str] = set()  # requests whose decision the daemon was told of
        self._async_lookup = async_lookup
        self._async_max_s = async_max_s
        self._pending: dict[str, tuple[Future[tuple[int, int]], float]] = {}
        self._pool: Any = None
        if async_lookup is not None:
            from concurrent.futures import ThreadPoolExecutor

            self._pool = ThreadPoolExecutor(2, thread_name_prefix="lmw-kv-lookup")
        self._secret = secret
        self._cfg = cfg
        self._ns_id = model_ns_id
        # ring groups hold nothing at a block boundary: the store never touches them
        self._groups = [g for g in groups if not g.ring]
        self._attn_ns = [
            store_ns_ids[g.gid] for g in self._groups if not g.is_state and g.window_tokens <= 0
        ]
        self._win = [
            (store_ns_ids[g.gid], g) for g in self._groups if not g.is_state and g.window_tokens > 0
        ]
        self._state_ns = [store_ns_ids[g.gid] for g in self._groups if g.is_state]
        self._bs = block_size
        self._probes = probes
        self._reqs: dict[str, _Req] = {}
        self._load_tried: set[str] = set()  # one external load attempt per request (R19)
        self._pending_loads: list[LoadJob] = []
        self._tenant_warned = False
        # Requests refused at admission (malformed params or cache_salt): vLLM may ask
        # again while one waits; it is refused once and warned about once.
        self._refused: set[str] = set()

    def match(
        self,
        req_id: str,
        token_ids: Sequence[int],
        params: Mapping[str, Any] | None,
        num_computed_tokens: int,
        cache_salt: Any = None,
    ) -> tuple[int | None, bool]:
        """``get_num_new_matched_tokens``: (tokens to load, load async); ``(None, False)``
        while an async lookup is still running (vLLM asks again on a later step).

        ``cache_salt`` is the request's vLLM ``cache_salt``; it isolates the RAM and
        NVMe tiers the way it isolates vLLM's own prefix cache.
        """
        if req_id in self._load_tried or req_id in self._refused:
            # A failed load comes back here with num_computed_tokens = 0 (recompute);
            # matching again would retry a deterministic failure forever.
            return 0, False
        try:
            req = self._reqs.get(req_id) or self._admit(req_id, token_ids, params, cache_salt)
            if req is None:
                return 0, False
            max_b = min(max_load_blocks(req.prompt_len, self._bs), len(req.keys))
            if max_b * self._bs <= num_computed_tokens:
                return 0, False
            args = (
                self._attn_ns,
                self._state_ns,
                req.keys[:max_b],
                self._probes,
                self._win,
                self._bs,
            )
            last = self._resolved.get(req_id)
            fresh = True
            if (
                last is not None
                and last[0] == num_computed_tokens
                and time.monotonic() - last[3] < RESOLVE_REUSE_S
            ):
                n, load = last[1], last[2]
                fresh = False
            elif self._pool is None:
                n, load = self._resolve(
                    req_id,
                    args,
                    num_computed_tokens,
                    self._client.lookup,
                    _batched(self._client.lookup),
                )
            else:
                pend = self._pending.get(req_id)
                if pend is None:
                    fut = self._pool.submit(
                        self._resolve,
                        req_id,
                        args,
                        num_computed_tokens,
                        self._async_lookup,
                        _batched(self._async_lookup),
                    )
                    self._pending[req_id] = (fut, time.monotonic())
                    return None, False
                fut, started = pend
                if not fut.done():
                    if time.monotonic() - started < self._async_max_s:
                        return None, False
                    log.warning(
                        "KV lookup for %s took over %.1f s; computing it", req_id, self._async_max_s
                    )
                    n = load = 0
                else:
                    n, load = fut.result()
                del self._pending[req_id]
            if fresh:
                if len(self._resolved) >= _MAX_REFUSED:
                    self._resolved.clear()
                self._resolved[req_id] = (num_computed_tokens, n, load, time.monotonic())
            req.matched, req.computed = load, num_computed_tokens
            req.saved_upto = max(req.saved_upto, n)  # all of it is stored, loaded or not
            ext = matched_beyond_gpu(num_computed_tokens, load, self._bs)
            return ext, ext > 0
        except Exception as exc:  # fail open
            log.warning("KV lookup failed, continuing without it: %s", exc)
            return 0, False

    def _resolve(
        self,
        req_id: str,
        args: tuple[
            Sequence[bytes],
            Sequence[bytes],
            Sequence[bytes],
            int,
            Sequence[tuple[bytes, GroupDesc]],
            int,
        ],
        computed: int,
        lookup: Callable[[bytes, list[bytes]], int],
        lookup_many: LookupMany | None,
    ) -> tuple[int, int]:
        """(blocks stored, blocks to load): the stored prefix, then what is worth loading.
        Runs on the lookup thread when there is one."""
        info: dict[str, Any] = {}
        n = matched_blocks(
            lookup, *args, lookup_many=lookup_many, info=info, chunk_blocks=self._chunk_blocks
        )
        self._note_match(req_id, n, info.get("attn_n"))
        self._note_shadow(n, info.get("attn_n"), computed)
        if n <= 0 or self._policy == "always":
            if n > 0:
                self._start_prefetch(req_id, args, n, info)
            return n, n
        try:
            lines = info.get("lines") or calib.default_lines()
            dec = decide_load(
                lines, self._bs, computed, n, info.get("ram_lead"), info.get("nvme"), self._floor
            )
            if dec.skipped_nvme > 0 and lines["nvme"].fitted:
                self._nvme_skips += 1
                if self._nvme_skips % EXPLORE_EVERY == 0:
                    # measure NVMe again: decide as if its line had no samples yet
                    unfit = {**lines, "nvme": replace(lines["nvme"], fitted=False)}
                    probe = decide_load(
                        unfit, self._bs, computed, n, info.get("ram_lead"), info.get("nvme"),
                        self._floor,
                    )  # fmt: skip
                    if probe.loaded_nvme > 0:
                        dec = replace(probe, why=probe.why + " (exploring: NVMe re-measured)")
                        log.info("KV load of %s: %s", req_id, dec.why)
            load = dec.blocks
            if dec.partial and load > computed // self._bs and (self._state_ns or self._win):
                # a hybrid model's load must end where every state group is whole
                keys = args[2][:load]
                load = matched_blocks(
                    lookup,
                    args[0],
                    args[1],
                    keys,
                    self._probes,
                    self._win,
                    self._bs,
                    lookup_many=lookup_many,
                    chunk_blocks=self._chunk_blocks,
                )
                if load * self._bs <= computed:
                    dec = replace(
                        dec,
                        loaded_ram=0,
                        skipped_ram=dec.skipped_ram + dec.loaded_ram,
                        why=dec.why + " (no state snapshot in the RAM head)",
                    )
                    load = computed // self._bs
            self._report(req_id, dec)
            self._start_prefetch(req_id, args, n, info)
            tokens = max(load * self._bs - computed, 0)
            ram_t = min(dec.loaded_ram, tokens)
            if len(self._budget) >= _MAX_REFUSED:
                self._budget.clear()
            self._budget[req_id] = slot_wait_budget(lines, ram_t, tokens - ram_t)
            return n, load
        except Exception as exc:  # fail open: load it all, as before
            log.warning("KV load decision failed, loading everything: %s", exc)
            return n, n

    def _start_prefetch(
        self, req_id: str, args: tuple[Any, ...], n: int, info: Mapping[str, Any]
    ) -> None:
        """Ask the daemon to promote the NVMe part of the stored prefix into RAM, on a thread
        (the scheduler never waits for it). Both when the load will take it (the reads then
        overlap with scheduling and block allocation) and when recomputing was cheaper (the
        next request for it finds RAM). Fail open: any problem only means no prefetch."""
        if not self._prefetch or (info.get("nvme") or 0) <= 0:
            return
        now = time.monotonic()
        if now < self._prefetch_pause_until:
            return
        req = self._reqs.get(req_id)
        if req is None or req_id in self._prefetched:
            return  # asked once: the daemon is already promoting it
        if len(self._prefetched) >= _MAX_REFUSED:
            self._prefetched.clear()
        self._prefetched.add(req_id)
        lead = int(info.get("ram_lead") or 0)
        keys = req.keys
        queries: list[tuple[bytes, list[bytes]]] = [
            (ns, keys[lead : min(n, lead + PREFETCH_MAX_BLOCKS)]) for ns in self._attn_ns
        ]
        queries += [(ns, [keys[n - 1]]) for ns in self._state_ns]
        queries += [
            (ns, [keys[j] for j in window_positions(g, n, self._bs)]) for ns, g in self._win
        ]
        queries = [(ns, ks) for ns, ks in queries if ks]
        if not queries:
            return
        threading.Thread(
            target=self._send_prefetch,
            args=(queries, req.tenant),
            name="lmw-kv-prefetch-ask",
            daemon=True,
        ).start()

    def _send_prefetch(self, queries: list[tuple[bytes, list[bytes]]], tenant: bytes) -> None:
        try:
            for ns, ks in queries:
                if self._client.prefetch(ns, ks, tenant=tenant) is None:  # type: ignore[attr-defined]
                    self._prefetch_pause_until = time.monotonic() + PREFETCH_PAUSE_S
                    return
        except Exception as exc:  # fail open
            log.debug("prefetch failed: %r", exc)

    def _note_match(self, req_id: str, n: int, attn_n: int | None) -> None:
        """Count the outcome of one lookup: found, none stored at all, or stored in the
        attention groups but no anchor (state or window snapshot) found, which is the
        whole prefix lost to a missing snapshot. A zero for a request this scheduler has
        already offered saves for (``saved_upto`` > 0) is a zero in the middle of a session."""
        note = OUTCOMES.note
        if n > 0:
            note("match_ok")
        elif attn_n is not None and attn_n > 0:
            note("match_n_pos_anchor_zero")
        else:
            req = self._reqs.get(req_id)
            note(
                "match_n_zero_midsession"
                if req is not None and req.saved_upto > 0
                else "match_n_zero"
            )

    def _note_shadow(self, n: int, attn_n: int | None, computed: int) -> None:
        """The shadow measurement (always on, a few additions per lookup): for a model with
        sliding-window groups, how many prompt tokens past the GPU's own would have matched had
        the window groups been stored at every chunk boundary.

        ``n`` is what matches now (blocks; the window anchors gate it). ``attn_n`` is how far
        the full-attention groups match on their own, which is what per-chunk window storage
        would allow, rounded down to a chunk boundary (a block count that is a multiple of
        the chunk), and never less than ``n``. Both are counted as tokens beyond the GPU's own
        prefix (``computed``). Only the window anchors are assumed to be missing: with state
        groups (GDN, Mamba) the figure is an upper bound, since a state snapshot gates the
        match too. A cheap estimate from one lookup, not a replay: it does not know what the
        saves would have cost, or whether the load would have been worth its time."""
        if not self._win or attn_n is None:
            return
        cb = self._shadow_blocks
        hyp = max(n, (attn_n // cb) * cb)
        bs = self._bs
        got = max(n * bs - computed, 0)
        would = max(hyp * bs - computed, 0)
        with self._shadow_lock:
            sh = self._shadow
            sh["lookups"] += 1
            sh["lookups_missed"] += 1 if would > got else 0
            sh["matched_tokens"] += got
            sh["hypothetical_tokens"] += would
        self._flush_shadow()

    def _flush_shadow(self, force: bool = False) -> None:
        """Send the shadow counts to the daemon (``Client.record_shadow``, minor 8), at most
        every ``SHADOW_FLUSH_S``, on a thread: the scheduler never waits for it. Fail open: a
        daemon without the op is not asked again for ``PREFETCH_PAUSE_S`` and the counts
        accumulated meanwhile are dropped."""
        send = getattr(self._client, "record_shadow", None)
        now = time.monotonic()
        if not callable(send) or now < self._shadow_pause_until:
            return
        with self._shadow_lock:
            if not force and now - self._shadow_at < SHADOW_FLUSH_S:
                return
            if not self._shadow["lookups"]:
                return
            self._shadow_at = now
            batch, self._shadow = self._shadow, dict.fromkeys(_SHADOW_KEYS, 0)
        threading.Thread(
            target=self._send_shadow,
            args=(send, batch),
            name="lmw-kv-shadow",
            daemon=True,
        ).start()

    def _send_shadow(self, send: Callable[..., Any], batch: dict[str, int]) -> None:
        try:
            r = send(
                batch["lookups"],
                batch["lookups_missed"],
                batch["matched_tokens"],
                batch["hypothetical_tokens"],
                self._shadow_blocks * self._bs,
                self._chunk_blocks > 0,
            )
            if r is None:
                self._shadow_pause_until = time.monotonic() + PREFETCH_PAUSE_S
        except Exception as exc:  # fail open
            log.debug("shadow counters not sent: %r", exc)

    def _report(self, req_id: str, dec: LoadDecision) -> None:
        """Tell the daemon of a decision that skipped something (once per request)."""
        if dec.skipped <= 0 or req_id in self._decided:
            return
        if len(self._decided) >= _MAX_REFUSED:
            self._decided.clear()
        self._decided.add(req_id)
        log.info("KV load of %s: %s", req_id, dec.why)
        rec = getattr(self._client, "record_decision", None)
        if callable(rec):
            try:
                own = {"owner": self._cfg.owner} if self._cfg.owner else {}  # its model's line
                rec(
                    dec.loaded_ram,
                    dec.loaded_nvme,
                    dec.skipped_ram,
                    dec.skipped_nvme,
                    dec.why,
                    **own,
                )
            except Exception as exc:  # a counter
                log.debug("record_decision failed: %r", exc)

    def _admit(
        self,
        req_id: str,
        token_ids: Sequence[int],
        params: Mapping[str, Any] | None,
        cache_salt: Any = None,
    ) -> _Req | None:
        p = params if isinstance(params, Mapping) else {}
        if not save_admitted(len(token_ids), self._cfg.min_tokens):
            return None
        scope = parse_scope(p.get("lmw_scope"))
        if scope is None:
            self._refuse(req_id)
            log.warning("request %s: malformed lmw_scope; not cached", req_id)
            return None
        tenant = parse_tenant(p.get("lmw_tenant"))
        if tenant is None:
            self._refuse(req_id)
            if not self._tenant_warned:  # once, and never the value
                self._tenant_warned = True
                log.warning("request %s: malformed lmw_tenant; not cached", req_id)
            return None
        try:
            bscope = BlockScope(scope, cache_salt)
        except ValueError:  # never cached, never an untagged isolated save
            self._refuse(req_id)  # once per request, and never the value
            log.warning("request %s: malformed cache_salt; not cached", req_id)
            return None
        tag = p.get("lmw_req")
        req = _Req(
            keys=block_keys_for(self._secret, bscope.salt, self._ns_id, token_ids, self._bs),
            root=root_key(self._secret, bscope.salt, self._ns_id),
            scope=bscope,
            tag=load_tag(tag if isinstance(tag, str) and tag else req_id),
            prompt_len=len(token_ids),
            tenant=tenant,
        )
        # ``lmw_warm`` is the api's lookup ref of the session (what ``/api/kv/live`` shows as
        # the session): the one id the api can name again later. Absent: not noted.
        ref = p.get("lmw_warm")
        req.session = ref if isinstance(ref, str) and 0 < len(ref) <= 256 else ""
        req.warm = bool(req.session)
        self._reqs[req_id] = req
        return req

    def _refuse(self, req_id: str) -> None:
        if len(self._refused) >= _MAX_REFUSED:  # finished() normally drains it
            self._refused.clear()
        self._refused.add(req_id)

    def after_alloc(self, req_id: str, blocks: BlockLists, num_external_tokens: int) -> None:
        """``update_state_after_alloc``: plan the load into the blocks vLLM allocated."""
        if num_external_tokens <= 0:
            return
        self._load_tried.add(req_id)
        req = self._reqs.get(req_id)
        doomed = req is None
        start = (req.computed if req else 0) // self._bs
        end = ((req.computed if req else 0) + num_external_tokens) // self._bs
        if req is not None and (end > req.matched or end > len(req.keys) or end <= start):
            doomed = True
        entries: list[LoadEntry] = []
        for g in self._groups:
            gb = blocks[g.gid] if g.gid < len(blocks) else []
            if g.is_state:
                positions = [end - 1]
            elif g.window_tokens > 0:
                positions = [p for p in window_positions(g, end, self._bs) if p >= start]
            else:
                positions = list(range(start, end))
            e = LoadEntry(g.gid, [], [], g.is_state)
            for bi in positions:
                bid = gb[bi] if 0 <= bi < len(gb) else None
                if bid is None:
                    if g.window:  # outside the window: vLLM keeps no block there
                        continue
                    doomed = True
                    continue
                if req is None or bi >= len(req.keys):
                    doomed = True
                    continue
                e.keys.append(req.keys[bi])
                e.block_ids.append(bid)
            if e.block_ids:
                entries.append(e)
        # A job that fails is reported as a failed request (vLLM recomputes it all),
        # whatever blocks it lists; an empty job can only fail.
        doomed = doomed or not entries
        tag = req.tag if req else load_tag(req_id)
        tenant = req.tenant if req else b""
        wait = self._budget.pop(req_id, LOAD_SLOT_WAIT_S)
        self._pending_loads.append(
            LoadJob(req_id, tag, num_external_tokens, entries, doomed, tenant, wait)
        )
        if req is not None:
            req.saved_upto = max(req.saved_upto, end)

    def build(
        self,
        scheduled: Iterable[tuple[str, int, int]],
        get_blocks: Callable[[str], BlockLists | None],
        boundary_states: BoundaryStates | None = None,
    ) -> StepPlan:
        """``build_connector_meta``: this step's loads and saves.

        ``scheduled`` is (request id, computed tokens before the step, tokens scheduled).
        ``boundary_states`` is vLLM's boundary-state hand-off when the engine has one (even
        empty): state groups are then saved only from it, never read by position.
        """
        plan = StepPlan(self._pending_loads, [])
        self._pending_loads = []
        exact = boundary_states is not None
        for rid, nct, nsched in scheduled:
            try:
                self._plan_saves(plan, rid, nct, nsched, get_blocks, exact_states=exact)
            except Exception as exc:  # fail open: drop this request's saves
                log.warning("KV save planning failed for %s: %s", rid, exc)
        # a handed-off state holds its committed bytes until the end of the step that offers
        # it, so it is saved in that step
        for rid, offers in (boundary_states or {}).items():
            try:
                self._plan_state_handoffs(plan, rid, offers)
            except Exception as exc:  # fail open: drop this request's state saves
                log.warning("KV state hand-off failed for %s: %s", rid, exc)
        return plan

    def _plan_state_handoffs(
        self, plan: StepPlan, rid: str, offers: Sequence[tuple[int, int, int]]
    ) -> None:
        """Save the state snapshots vLLM handed over for ``rid``: each one under the key of
        the prompt block its boundary ends, from the exact block vLLM named, once per
        position. Boundaries off a block edge or past the prompt's whole blocks are skipped
        (the store is keyed by whole prompt blocks), as are non-state groups."""
        req = self._reqs.get(rid)
        if req is None or not req.keys:
            return
        state_gids = {g.gid for g in self._groups if g.is_state}
        planned = []
        for gid, block_id, boundary in offers:
            gid, block_id, boundary = int(gid), int(block_id), int(boundary)
            if gid not in state_gids or boundary <= 0 or boundary % self._bs:
                continue
            bi = boundary // self._bs - 1
            if bi >= len(req.keys) or (gid, bi) in req.states_saved:
                continue
            parent = req.keys[bi - 1] if bi > 0 else req.root
            planned.append(
                (gid, bi, SaveEntry(req.keys[bi], parent, req.scope, gid, block_id, req.tenant))
            )
        for gid, bi, entry in planned:  # only once every offer parsed
            req.states_saved.add((gid, bi))
            plan.saves.append(entry)

    def _plan_saves(
        self,
        plan: StepPlan,
        rid: str,
        nct: int,
        nsched: int,
        get_blocks: Callable[[str], BlockLists | None],
        *,
        exact_states: bool = False,
    ) -> None:
        req = self._reqs.get(rid)
        if req is None or not req.keys:
            return
        end_tok = min(nct + nsched, req.prompt_len)  # prompt blocks only
        full = min(end_tok // self._bs, len(req.keys))
        done = req.saved_upto
        if full <= done:
            return
        blocks = get_blocks(rid)
        if blocks is None:
            return
        state_at = full - 1 if end_tok % self._bs == 0 else None  # materialised this step
        for g in self._groups:
            gb = blocks[g.gid] if g.gid < len(blocks) else []
            end_set: set[int] = set()
            if g.is_state:
                # with vLLM's exact hand-off the state is saved from it (_plan_state_handoffs)
                positions = [state_at] if state_at is not None and not exact_states else []
            elif g.window_tokens > 0:
                # the window at the prompt's end; with per-chunk windows also at every chunk
                # boundary this step crossed
                positions = (
                    list(window_positions(g, full, self._bs)) if end_tok >= req.prompt_len else []
                )
                end_set = set(positions)
                if self._chunk_blocks:
                    positions = self._chunk_window_positions(req, g, gb, done, full, positions)
            else:
                positions = list(range(done, full))
            for bi in positions:
                bid = gb[bi] if bi < len(gb) else None
                if bid is None:
                    continue
                parent = req.keys[bi - 1] if bi > 0 else req.root
                plan.saves.append(
                    SaveEntry(
                        req.keys[bi],
                        parent,
                        req.scope,
                        g.gid,
                        bid,
                        req.tenant,
                        None if (g.is_state or g.window_tokens > 0) else bi,
                        spec=bool(self._chunk_blocks)
                        and g.window_tokens > 0
                        and not g.is_state
                        and bi not in end_set,
                    )
                )
        req.saved_upto = full

    def _note_session(self, req: _Req) -> None:
        """Tell the daemon where this request's session prefix ends, so it can be kept warm later
        (only a request the api marked ``lmw_warm``, which it does when that feature is on).
        A few keys of the chain, the deepest last (the deepest may still be on its way into the
        store, or be evicted): on a thread, fail open, and not again for ``PREFETCH_PAUSE_S``
        after a daemon that does not know the op."""
        note = getattr(self._client, "note_session", None)
        n = min(req.saved_upto, len(req.keys))
        if not callable(note) or n <= 0 or time.monotonic() < self._session_pause_until:
            return
        tips = [req.keys[i] for i in range(n - 1, -1, -SESSION_TIP_STEP)][:SESSION_TIPS][::-1]
        ns = (self._attn_ns or [next(iter(self._store_ns_ids.values()))])[0]
        threading.Thread(
            target=self._send_session,
            args=(note, session_tag(req.tenant, req.session), req.tenant, ns, tips),
            name="lmw-kv-session",
            daemon=True,
        ).start()

    def _send_session(self, note: Callable[..., Any], *args: Any) -> None:
        try:
            if note(*args) is None:
                self._session_pause_until = time.monotonic() + PREFETCH_PAUSE_S
        except Exception as exc:  # fail open
            log.debug("session not noted: %r", exc)

    def _chunk_window_positions(
        self,
        req: _Req,
        g: GroupDesc,
        gb: Sequence[int | None],
        done: int,
        full: int,
        end_positions: list[int],
    ) -> list[int]:
        """Positions of window group ``g`` to save this step with per-chunk windows: the
        trailing window of every chunk boundary ``b`` in ``(done, full]`` (``b`` a multiple of
        the chunk's blocks), plus ``end_positions`` (the prompt-end anchor). A boundary whose
        window has a block vLLM no longer holds (null) is skipped whole: half a window never
        matches. A position already offered by an earlier boundary (windows overlap when the
        chunk is shorter than the window) is not offered again."""
        cb = self._chunk_blocks
        want: set[int] = set(end_positions)
        for b in range((done // cb + 1) * cb, full + 1, cb):
            pos = window_positions(g, b, self._bs)
            if all(0 <= j < len(gb) and gb[j] is not None for j in pos):
                want.update(pos)
        low = req.win_saved.get(g.gid, 0)
        # the end anchor must stay whole even when part of it was offered before
        out = sorted(j for j in want if j >= low or j in end_positions)
        if want:
            req.win_saved[g.gid] = max(low, max(want) + 1)
        return out

    def finished(self, req_id: str) -> None:
        """``request_finished``: forget the request. Blocks are never held for us: vLLM
        itself keeps a request's blocks while it waits for a load (``WAITING_FOR_REMOTE_KVS``)
        and frees them when the load is reported in ``finished_recving``."""
        done = self._reqs.pop(req_id, None)
        if done is not None and done.warm and done.session:
            self._note_session(done)
        self._load_tried.discard(req_id)
        self._refused.discard(req_id)
        self._pending.pop(req_id, None)
        self._decided.discard(req_id)
        self._budget.pop(req_id, None)
        self._resolved.pop(req_id, None)
        self._prefetched.discard(req_id)


# ---- worker side --------------------------------------------------------------


class LoadTracker:
    """Loads in flight and finished; thread-safe.

    ``poll`` gives (finished_recving, failed_recving). Every load is reported exactly
    once in ``finished_recving``, failed or not, aborted or not (never as sending); a
    failed one is also in ``failed_recving``, so vLLM recomputes the whole request.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._inflight: set[str] = set()
        self._recving: set[str] = set()
        self._failed: set[str] = set()

    def start(self, req_id: str) -> None:
        with self._lock:
            self._inflight.add(req_id)

    def finish(self, req_id: str, ok: bool) -> None:
        with self._lock:
            self._inflight.discard(req_id)
            self._recving.add(req_id)
            if not ok:
                self._failed.add(req_id)

    def poll(self) -> tuple[set[str], set[str]]:
        with self._lock:
            recving, failed = self._recving, self._failed
            self._recving, self._failed = set(), set()
        return recving, failed


class _JobQueue(Protocol):
    def get(self) -> LoadJob | None: ...


def submit_load(
    tracker: LoadTracker,
    job: LoadJob,
    ready: bool,
    loader_alive: bool,
    put: Callable[[LoadJob], None],
) -> bool:
    """``start_load_kv`` for one job: hand it to the loader thread, or fail it at once.

    A worker that is off or a loader thread that is not alive fails the load (vLLM
    recomputes the request) instead of leaving the request waiting for a load nobody
    will do. True when the job was queued.
    """
    tracker.start(job.req_id)
    if ready and loader_alive:
        try:
            put(job)
            return True
        except Exception as exc:  # fail open
            log.warning("LM Warden KV: cannot queue the load for %s: %r", job.req_id, exc)
    tracker.finish(job.req_id, False)
    return False


def serve_loads(
    jobs: _JobQueue,
    tracker: LoadTracker,
    setup: Callable[[], Any],
    run: Callable[[LoadJob, Any], list[int] | None],
    record: Callable[[LoadJob, list[int], float], None],
    on_setup_failed: Callable[[BaseException], None],
    record_failed: Callable[[LoadJob, float], None] | None = None,
) -> None:
    """The loader thread's body; returns on a ``None`` job.

    ``setup()`` makes the thread's context (the CUDA device and stream). If it raises,
    ``on_setup_failed`` turns the worker off and every job is failed, so no request
    waits forever. ``run(job, ctx)`` does one load: per-entry NVMe block counts, or
    None for a failure (raising counts as one). ``record`` gets a good load's hits
    before the load is reported finished (the api reads them once the turn ends).
    Every job is reported to ``tracker`` exactly once, whatever raises.
    """
    ctx: Any = None
    ok_setup = True
    try:
        ctx = setup()
    except Exception as exc:
        ok_setup = False
        log.warning("LM Warden KV loader thread cannot start: %r", exc)
        try:
            on_setup_failed(exc)
        except Exception:  # pragma: no cover - defensive
            pass
    while True:
        job = jobs.get()
        if job is None:
            return
        t0 = time.perf_counter()
        nvme: list[int] | None = None
        try:
            if ok_setup:
                try:
                    nvme = run(job, ctx)
                except Exception as exc:  # fail open
                    log.warning("LM Warden KV load failed for %s: %r", job.req_id, exc)
                    nvme = None
            if nvme is not None:
                try:
                    record(job, nvme, time.perf_counter() - t0)
                except Exception as exc:  # the hit count is an optimisation
                    log.debug("LM Warden KV: record_hits failed: %r", exc)
            OUTCOMES.note("load_ok" if nvme is not None else "load_failed")
            if nvme is None and record_failed is not None:
                try:  # the turn's tiers are then "none loaded", not unknown
                    record_failed(job, time.perf_counter() - t0)
                except Exception as exc:
                    log.debug("LM Warden KV: record_hits (failed load) failed: %r", exc)
        finally:
            tracker.finish(job.req_id, nvme is not None)


class _WorkerClient(Protocol):
    def begin_load(
        self, ns_id: bytes, keys: list[bytes], *, tenant: bytes = b"", tag: str = ""
    ) -> tuple[int, list[dict[str, int]], int] | None: ...

    def end_load(self, handle: int, *, used: bool | None = None) -> bool | None: ...

    def lookup(self, ns_id: bytes, keys: list[bytes]) -> int | None: ...

    def begin_save(
        self,
        ns_id: bytes,
        key: bytes,
        parent: bytes,
        scope: bytes = b"",
        *,
        tenant: bytes = b"",
        scope_tag: bytes = b"",
        depth: int | None = None,
    ) -> dict[str, int] | None: ...

    def commit_save(self, ns_id: bytes, key: bytes) -> bool | None: ...

    def abort_save(self, ns_id: bytes, key: bytes) -> bool | None: ...


Copy = Callable[[int, int, int], None]  # (group id, GPU block id, byte offset in the RAM file)
#: Runs a call on the loader's prefetch thread (its own daemon connection) and returns
#: its future: the next window's ``begin_load`` overlaps this window's copy.
Prefetch = Callable[[Callable[[], Any]], "Future[Any]"]


def run_load_job(
    client: _WorkerClient,
    job: LoadJob,
    ns_ids: Mapping[int, bytes],
    names: Mapping[int, str],
    sizes: Mapping[int, int],
    limit: int,
    copy: Copy,
    sync: Callable[[], None],
    same_file: Callable[[], bool],
    *,
    window: int,
    sleep: Callable[[float], None] = time.sleep,
    prefetch: Prefetch | None = None,
) -> list[int] | None:
    """Load each entry in windows of at most ``window`` blocks (spec 4.3).

    Per window: pin, check every offset, copy RAM -> GPU, wait, check the RAM file,
    release the pins with ``used``. A shorter reply is progress; an empty one is
    checked once with ``lookup`` (a block that is gone fails the job at once), else retried
    ``LOAD_EMPTY_RETRIES`` times ``LOAD_RETRY_S`` apart, then every ``LOAD_SLOW_RETRY_S``, for at
    most ``job.slot_wait_s`` in all (the cost model's recompute-minus-load, at most
    ``LOAD_SLOT_WAIT_S``). Returns, per entry,
    how many of its blocks the daemon read from NVMe (summed over its windows); None
    (the request is reported failed, vLLM recomputes it) when the job is doomed or
    empty, the daemon fails, a window stays empty, an offset is out of range, or the
    RAM file was replaced meanwhile. Each window is checked before it is copied; a
    failure fails the whole request. Every failure logs one warning naming the
    request, so the recompute is visible.

    With ``prefetch`` the windows are half as large and the next one's
    ``begin_load`` (the daemon's NVMe reads) runs on the prefetch thread while this one
    is copied to the GPU, so at most ``window`` blocks are pinned at once, as before. Each
    window is still checked before it is copied, the windows are used in order, and the
    prefetched window is released unused whenever the pipeline stops: a failure fails the
    job; a short or empty reply goes on one window at a time from where it ended.
    """
    try:
        nvme = _load(
            client, job, ns_ids, names, sizes, limit, copy, sync, same_file, window, sleep,
            prefetch,
        )  # fmt: skip
        why = "incomplete"
    except Exception as exc:  # fail open
        nvme, why = None, repr(exc)
    if nvme is None:
        log.warning("LM Warden KV load failed for %s (%s); vLLM recomputes it", job.req_id, why)
    return nvme


def _load(
    client: _WorkerClient,
    job: LoadJob,
    ns_ids: Mapping[int, bytes],
    names: Mapping[int, str],
    sizes: Mapping[int, int],
    limit: int,
    copy: Copy,
    sync: Callable[[], None],
    same_file: Callable[[], bool],
    window: int,
    sleep: Callable[[float], None],
    prefetch: Prefetch | None = None,
) -> list[int] | None:
    if job.doomed or not job.entries:
        return None
    w = max(1, window)
    nvme = [0] * len(job.entries)
    first, at = 0, 0  # where the one-window-at-a-time loop starts
    if prefetch is not None and w >= 2:
        where = _load_pipelined(
            client, job, ns_ids, names, sizes, limit, copy, sync, same_file, w // 2, prefetch,
            nvme,
        )  # fmt: skip
        if where is None:
            return None
        first, at = where
    for ei in range(first, len(job.entries)):
        e = job.entries[ei]
        total, i, empties, waited = nvme[ei], (at if ei == first else 0), 0, 0.0
        while i < len(e.keys):
            got = _load_window(
                client, job, ns_ids[e.gid], e, i, w, names, sizes, limit, copy, sync, same_file
            )
            if got is None:
                return None
            n, from_nvme = got
            if n == 0:
                if empties == 0 and not _still_stored(client, ns_ids[e.gid], e.keys[i]):
                    return None  # the block is gone, not slow: recompute at once
                empties += 1
                pause = LOAD_RETRY_S if empties <= LOAD_EMPTY_RETRIES else LOAD_SLOW_RETRY_S
                if waited + pause > job.slot_wait_s:
                    OUTCOMES.note("load_failed_timeout")  # waited its whole slot budget
                    return None
                waited += pause
                sleep(pause)  # another rank's or request's window frees soon
                continue
            empties, waited = 0, 0.0
            total += from_nvme
            i += n
        nvme[ei] = total
    return nvme


def _load_pipelined(
    client: _WorkerClient,
    job: LoadJob,
    ns_ids: Mapping[int, bytes],
    names: Mapping[int, str],
    sizes: Mapping[int, int],
    limit: int,
    copy: Copy,
    sync: Callable[[], None],
    same_file: Callable[[], bool],
    half: int,
    prefetch: Prefetch,
    nvme: list[int],
) -> tuple[int, int] | None:
    """Every window of ``half`` blocks, the next one's ``begin_load`` running while this
    one copies. Adds each entry's NVMe blocks to ``nvme``. Returns where the serial loop
    goes on (entry, key index), ``(len(entries), 0)`` when all is loaded, or None (fail
    the job). The prefetched window is always released unused when it is not copied."""
    windows = [(ei, s) for ei, e in enumerate(job.entries) for s in range(0, len(e.keys), half)]
    if not windows:
        return len(job.entries), 0

    def begin(ei: int, start: int) -> Callable[[], Any]:
        e = job.entries[ei]
        keys = e.keys[start : start + half]
        return lambda: client.begin_load(ns_ids[e.gid], keys, tenant=job.tenant, tag=job.tag)

    end = _ender(client, prefetch)  # a handle ends on the connection that began it
    nxt: Future[Any] | None = prefetch(begin(*windows[0]))
    try:
        for k, (ei, start) in enumerate(windows):
            assert nxt is not None
            cur, nxt = nxt, None
            got = _reply(cur)
            if got is not None and k + 1 < len(windows):
                try:
                    nxt = prefetch(begin(*windows[k + 1]))
                except BaseException:
                    _end_quietly(end, got[0])  # this window is not copied: release it
                    raise
            e = job.entries[ei]
            asked = len(e.keys[start : start + half])
            used = _use_window(
                client, got, e, start, asked, names, sizes, limit, copy, sync, same_file, end
            )
            if used is None:
                return None
            n, from_nvme = used
            nvme[ei] += from_nvme
            if n < asked:  # short or empty: one window at a time from here (spec 4.3)
                return ei, start + n
        return len(job.entries), 0
    finally:
        if nxt is not None:
            _release_unused(end, nxt)


def _reply(fut: Future[Any]) -> tuple[int, list[dict[str, int]], int] | None:
    """A prefetched ``begin_load`` reply; an exception is a daemon failure (None)."""
    try:
        got = fut.result()
    except Exception as exc:  # fail open
        log.debug("LM Warden KV: a prefetched begin_load raised: %r", exc)
        return None
    return got if isinstance(got, tuple) else None


def _ender(client: _WorkerClient, prefetch: Prefetch) -> Callable[..., Any]:
    """``end_load`` run on the prefetch thread, where every pipelined window began.

    The client keeps one connection per thread and the daemon tracks a handle on the
    connection that began it, freeing it when that connection drops. Ending it there
    keeps that bookkeeping exact. If the prefetch thread is gone, the call goes out from
    here: the store still frees the pins, and the closed connection holds nothing."""

    def end(handle: int, **kw: Any) -> Any:
        try:
            fut = prefetch(lambda: client.end_load(handle, **kw))
        except Exception:  # the executor is shut down
            return client.end_load(handle, **kw)
        return fut.result()

    return end


def _end_quietly(end: Callable[..., Any], handle: int) -> None:
    try:
        end(handle)
    except Exception as exc:  # fail open: the daemon frees it when the connection ends
        log.debug("LM Warden KV: releasing a prefetched window failed: %r", exc)


def _release_unused(end: Callable[..., Any], fut: Future[Any]) -> None:
    """End a prefetched window that is not copied (nothing read its slots)."""
    got = _reply(fut)
    if got is not None:
        _end_quietly(end, got[0])


def _still_stored(client: _WorkerClient, ns_id: bytes, key: bytes) -> bool:
    """After an empty window: is its first block still in the store? The protocol cannot
    tell "no free slot" from "block gone"; one lookup does. Any doubt is a miss."""
    try:
        return bool(client.lookup(ns_id, [key]))
    except Exception:
        return False


def _load_window(
    client: _WorkerClient,
    job: LoadJob,
    ns_id: bytes,
    e: LoadEntry,
    start: int,
    window: int,
    names: Mapping[int, str],
    sizes: Mapping[int, int],
    limit: int,
    copy: Copy,
    sync: Callable[[], None],
    same_file: Callable[[], bool],
) -> tuple[int, int] | None:
    """One window of an entry: (blocks loaded, of them from NVMe), or None (fail the job).

    The pins are released whatever happens; ``used`` only once the window's copy,
    sync and RAM file check all succeeded.
    """
    keys = e.keys[start : start + window]
    got = client.begin_load(ns_id, keys, tenant=job.tenant, tag=job.tag)
    return _use_window(client, got, e, start, len(keys), names, sizes, limit, copy, sync, same_file)


def _use_window(
    client: _WorkerClient,
    got: tuple[int, list[dict[str, int]], int] | None,
    e: LoadEntry,
    start: int,
    asked: int,
    names: Mapping[int, str],
    sizes: Mapping[int, int],
    limit: int,
    copy: Copy,
    sync: Callable[[], None],
    same_file: Callable[[], bool],
    end: Callable[..., Any] | None = None,
) -> tuple[int, int] | None:
    """Check, copy and release one ``begin_load`` reply for ``asked`` keys from ``start``.

    ``end`` releases the handle (``client.end_load`` unless given)."""
    if got is None:
        return None
    end_load = client.end_load if end is None else end
    handle, slots, from_nvme = got
    used = False
    try:
        n = min(len(slots), asked)
        todo: list[tuple[int, int]] = []
        for slot, bid in zip(slots[:n], e.block_ids[start : start + n], strict=True):
            off = slot.get(names[e.gid]) if isinstance(slot, dict) else None
            if not in_bounds(off, sizes[e.gid], limit):
                return None
            todo.append((bid, off))
        if n == 0:
            return 0, 0
        for bid, off in todo:
            copy(e.gid, bid, off)
        sync()
        if not same_file():
            return None
        used = True
        return n, min(max(from_nvme, 0), n)
    finally:
        if used:
            end_load(handle, used=True)
        else:
            try:
                sync()  # never release a pin while a copy may still read it
            except Exception:
                pass
            end_load(handle)


class SetupError(Exception):
    """The worker cannot attach to the daemon; the connector turns itself off."""


def attach_store(
    client: Any,
    namespaces: Sequence[tuple[int, Namespace, Mapping[str, int]]],
    map_ram: Callable[[], None],
    same_file: Callable[[], bool],
    nvme: bool = True,
    staging: bool = False,
    *,
    owner: str,
    model: bytes,
    rank: int,
    groups: Sequence[GroupDesc],
    payload: str = "",
    raw: Mapping[int, int] | None = None,
) -> dict[int, bytes]:
    """Register the worker's store namespaces and map the daemon's RAM file, in that order.

    The daemon creates its RAM file at start, before it answers; the first
    ``register_ns`` sets the slot size. Registering again after the mapping
    (``register_ns`` is idempotent) covers a daemon that restarted in between: it has
    the file we mapped but not our namespaces. ``nvme`` is registered with every
    namespace (``uses_nvme`` of the tiers), and so are ``staging`` (``uses_staging``),
    ``owner``, ``model`` (the model tag), the group's ``role_of`` and the TP ``rank``.
    Returns group id -> store namespace id.
    """
    roles = {g.gid: role_of(g) for g in groups}
    who = (owner, model, rank, roles)
    _register_all(client, namespaces, nvme, staging, who, payload, raw)
    map_ram()
    ids = _register_all(client, namespaces, nvme, staging, who, payload, raw)
    if not same_file():
        raise SetupError("the daemon restarted during setup")
    return ids


def _register_all(
    client: Any,
    namespaces: Sequence[tuple[int, Namespace, Mapping[str, int]]],
    nvme: bool,
    staging: bool,
    who: tuple[str, bytes, int, Mapping[int, str]],
    payload: str = "",
    raw: Mapping[int, int] | None = None,
) -> dict[int, bytes]:
    owner, model, rank, roles = who
    ids: dict[int, bytes] = {}
    for gid, ns, groups in namespaces:
        want = namespace_id(ns)
        role = roles.get(gid)
        if role is None:
            raise SetupError(f"group {gid} is not a known KV-cache group")
        got = client.register_ns(
            ns,
            dict(groups),
            nvme=nvme,
            owner=owner,
            model=model,
            role=role,
            rank=rank,
            staging=staging,
            **({"payload": payload} if payload else {}),
            **({"raw_bytes": {next(iter(groups)): raw[gid]}} if payload and raw else {}),
        )
        if got != want:
            raise SetupError(f"register_ns for group {gid} failed or disagreed")
        ids[gid] = want
    return ids


class UseGate:
    """Lets worker threads use the mapped RAM file, and lets one thread wait them out.

    A thread wraps each use of the mapping in ``with gate.use() as ok:`` and touches it
    only when ``ok``. ``drain`` closes the gate and waits until no thread is inside, so the
    mapping can be replaced without a copy still reading the old pages (an unmapped page
    under a running ``cudaMemcpyAsync`` is a crash, not a miss). ``reopen`` lets threads in
    again."""

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._active = 0
        self._open = True

    @contextmanager
    def use(self) -> Iterator[bool]:
        with self._cv:
            ok = self._open
            if ok:
                self._active += 1
        try:
            yield ok
        finally:
            if ok:
                with self._cv:
                    self._active -= 1
                    self._cv.notify_all()

    def drain(self, timeout_s: float) -> bool:
        """Close the gate and wait up to ``timeout_s`` for the users to leave; on a timeout the
        gate is opened again and False comes back."""
        with self._cv:
            self._open = False
            if self._cv.wait_for(lambda: self._active == 0, timeout_s):
                return True
            self._open = True
            return False

    def reopen(self) -> None:
        with self._cv:
            self._open = True


def reattach_step(
    gate: UseGate,
    release: Callable[[], None],
    attach: Callable[[], None],
    *,
    drain_s: float = 5.0,
) -> bool:
    """One try at attaching again, in the order that cannot deadlock with the daemon.

    The old mapping goes first, every time: wait for the copies that use it (``gate``), then
    ``release`` it (unpin, unmap). A restarted daemon may be waiting for the room that old
    pool holds in ``/dev/shm`` (a deleted file still counts while anyone maps it), so
    nothing is attached to, or waited for, before it is let go. Only then ``attach``
    (hello, which must show a pool, register, map, register). False: try again later (a
    copy is still running, or the daemon has no pool yet); the gate is open again either
    way, and the loads and saves meanwhile are misses and skips (the caller's ``ready`` is
    off)."""
    if not gate.drain(drain_s):
        return False
    try:
        release()
        attach()
        return True
    except Exception as exc:  # noqa: BLE001 -- the next try may work
        log.debug("LM Warden KV attach failed: %r", exc)
        try:
            release()
        except Exception:  # noqa: BLE001
            pass
        return False
    finally:
        gate.reopen()


class Ticker:
    """Calls ``fn()`` every ``period_s`` on a daemon thread until ``close()``; never dies of
    an exception in ``fn``. The connector's liveness watch: a worker with no traffic
    still notices that the daemon's RAM file went away or changed."""

    def __init__(self, fn: Callable[[], None], period_s: float, name: str = "lmw-kv-watch") -> None:
        self._fn = fn
        self._period = period_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=5)

    def _run(self) -> None:
        while not self._stop.wait(self._period):
            try:
                self._fn()
            except Exception as exc:  # noqa: BLE001
                log.debug("LM Warden KV watch failed: %r", exc)


class Reattacher:
    """Retries ``attempt()`` with back-off after ``lost()``, on a thread of its own.

    ``attempt`` returns True once the worker is attached again (or no longer needs to be),
    False or raises to be tried later. The delay doubles from ``first_s`` to ``max_s``; one
    thread runs at a time, and a ``lost()`` that arrives while it runs is not missed."""

    def __init__(
        self,
        attempt: Callable[[], bool],
        *,
        first_s: float = 1.0,
        max_s: float = 30.0,
        name: str = "lmw-kv-reattach",
    ) -> None:
        self._attempt = attempt
        self._first_s, self._max_s, self._name = first_s, max_s, name
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._pending = False
        self._closed = threading.Event()
        self.attempts = 0

    def lost(self) -> None:
        with self._lock:
            if self._closed.is_set():
                return
            self._pending = True
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(target=self._run, name=self._name, daemon=True)
            self._thread.start()

    def running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def close(self) -> None:
        self._closed.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=5)

    def _run(self) -> None:
        delay = self._first_s
        while not self._closed.is_set():
            with self._lock:
                self._pending = False
            if self._closed.wait(delay):
                return
            self.attempts += 1
            try:
                ok = bool(self._attempt())
            except Exception as exc:  # noqa: BLE001 -- never let the thread die
                log.debug("LM Warden KV: reattach attempt failed: %r", exc)
                ok = False
            if ok:
                with self._lock:
                    if not self._pending:
                        self._thread = None
                        return
                delay = self._first_s  # lost again while we were attaching
                continue
            delay = min(delay * 2, self._max_s)


def hit_split(job: LoadJob, nvme: Sequence[int], block_size: int) -> tuple[int, int]:
    """(ram_tokens, nvme_tokens) of a finished load, for ``record_hits``.

    Tokens are counted once per prefix block, not once per group: a block counts as
    NVMe if a prefix (attention) group read it from NVMe; the most NVMe blocks of any
    attention entry are taken. With no attention entry (a state-only model) the whole
    load counts as NVMe if its snapshot came from NVMe.
    """
    prefix = [n for e, n in zip(job.entries, nvme, strict=False) if not e.state]
    if prefix:
        nvme_tokens = min(job.tokens, max(prefix) * block_size)
    else:
        nvme_tokens = job.tokens if any(nvme) else 0
    return job.tokens - nvme_tokens, nvme_tokens


def record_failed_load(
    client: Any, job: LoadJob, elapsed: float, rank: int, owner: str = ""
) -> None:
    """Rank 0 records that a load failed: no tokens from either tier and the time it wasted.

    The request then reads "nothing loaded" (served = what the engine cached itself), not
    "unknown", and the cost model learns nothing from it (a load with no tokens is no sample).
    """
    if rank == 0:
        client.record_hits(job.tag, 0, 0, elapsed, tenant=job.tenant, **_owner_kw(owner))


def record_load_hits(
    client: Any,
    job: LoadJob,
    nvme: Sequence[int],
    elapsed: float,
    block_size: int,
    rank: int,
    owner: str = "",
) -> None:
    """Rank 0 records a good load's hits for its turn, attributed to the job's tenant."""
    if rank != 0:
        return
    ram_tokens, nvme_tokens = hit_split(job, nvme, block_size)
    client.record_hits(
        job.tag, ram_tokens, nvme_tokens, elapsed, tenant=job.tenant, **_owner_kw(owner)
    )


def _owner_kw(owner: str) -> dict[str, str]:
    """``owner=`` for a calibration call (minor 13) only when there is one: the load then
    teaches that model's cost line, not the shared one."""
    return {"owner": owner} if owner else {}


def run_saves(
    client: _WorkerClient,
    saves: Sequence[SaveEntry],
    ns_ids: Mapping[int, bytes],
    names: Mapping[int, str],
    sizes: Mapping[int, int],
    limit: int,
    copy: Copy,
    sync: Callable[[], None],
    same_file: Callable[[], bool],
) -> int:
    """Begin the step's saves, copy GPU -> RAM, wait, then commit; returns blocks committed.

    One ``begin_saves`` and one ``commit_saves`` for the whole step (a client without
    them, such as a test double, is called block by block). A block already stored (or
    with no slot, or whose parent is missing) is skipped; an out-of-range offset is
    aborted; a failed copy or a replaced RAM file aborts everything begun.
    """
    if not callable(getattr(client, "begin_saves", None)):
        return _run_saves_each(client, saves, ns_ids, names, sizes, limit, copy, sync, same_file)
    if not saves:
        return 0
    pending: list[tuple[bytes, bytes]] = []
    refused: list[tuple[bytes, bytes]] = []
    try:
        blocks = [
            {
                "ns": ns_ids[s.gid], "key": s.key, "parent": s.parent, "scope": s.scope,
                "tenant": s.tenant, "scope_tag": s.scope_tag, "depth": s.depth,
                **({"spec": True} if s.spec else {}),
            }
            for s in saves
        ]  # fmt: skip
        got = client.begin_saves(blocks)  # type: ignore[attr-defined]
        if got is None:  # the call failed: the daemon holds nothing of this step
            OUTCOMES.note("save_failed")
            return 0
        for s, offs in zip(saves, got, strict=True):
            if offs is None:
                continue
            off = offs.get(names[s.gid]) if isinstance(offs, dict) else None
            if not in_bounds(off, sizes[s.gid], limit):
                refused.append((ns_ids[s.gid], s.key))
                continue
            pending.append((ns_ids[s.gid], s.key))
            copy(s.gid, s.block_id, off)
        sync()
        if not same_file():
            raise RuntimeError("the daemon's RAM file was replaced")
    except Exception as exc:  # fail open
        log.warning("KV save failed, dropped: %s", exc)
        OUTCOMES.note("save_failed")
        if pending or refused:
            client.abort_saves(pending + refused)  # type: ignore[attr-defined]
        return 0
    if refused:
        client.abort_saves(refused)  # type: ignore[attr-defined]
    if not pending:
        return 0
    return len(pending) if client.commit_saves(pending) else 0  # type: ignore[attr-defined]


# ---- direct saves: GPU -> the daemon's slot, with no staging buffer in between ---------


class SaveCancelled(Exception):
    """A direct save was given up (the next step needed its GPU blocks); nothing is stored."""


class DirectSave:
    """One step's saves, written from the GPU straight into the slots ``begin_saves`` hands out.

    The staged path copies GPU -> a pinned staging buffer on the step's critical path, and
    then the save thread copies that buffer into each slot. Here the engine only records an
    event after the forward pass and hands the step to the save thread, which asks the
    daemon for the slots and then enqueues the GPU -> slot copies itself. That makes the
    copies' enqueueing asynchronous to the step, so the next step must not start its kernels
    (which may reuse a block the copies still read) before they are enqueued:
    ``DirectSaves.settle`` is that barrier."""

    def __init__(self, saves: list[SaveEntry], fwd: Any) -> None:
        self.saves = saves
        self.fwd = fwd  # the step's "forward done" event, waited on by the save stream
        self.lock = threading.Lock()  # held while a copy is enqueued, and by ``cancel``
        self.cancelled = False
        self.copied = 0
        self.fwd_waited = False
        self.done: Any = None  # an event after the last copy enqueued
        self.enqueued = threading.Event()  # set once nothing more will be enqueued


class DirectSaves:
    """The direct-save jobs in flight, and the barrier the next step waits on."""

    def __init__(self, wait_s: float = 5.0) -> None:
        self._lock = threading.Lock()
        self._open: list[DirectSave] = []
        self._last_done: Any = None
        self._wait_s = wait_s
        self.cancelled_jobs = 0

    def submit(self, job: DirectSave) -> None:
        with self._lock:
            self._open.append(job)

    def finish(self, job: DirectSave) -> None:
        """The job will enqueue nothing more (it ran, failed or was cancelled)."""
        with self._lock:
            if job in self._open:
                self._open.remove(job)
            if job.done is not None:
                self._last_done = job.done
        job.enqueued.set()

    def settle(self, record: Callable[[], Any]) -> Any:
        """Before a step's kernels: wait (up to ``wait_s``) for every job to have enqueued its
        copies, and cancel the ones that did not make it (their copies are refused from then on,
        and the save is aborted); returns the event the step's stream must wait on, covering every
        copy enqueued so far, or None. ``record()`` makes such an event on the save stream. A
        cancelled save is only a future cache miss; a step that overwrote a block still being
        read would be wrong output."""
        with self._lock:
            jobs = list(self._open)
        end = time.monotonic() + self._wait_s
        late = [j for j in jobs if not j.enqueued.wait(max(0.0, end - time.monotonic()))]
        ev: Any = None
        for j in late:
            with j.lock:  # no copy is being enqueued; none will be after this
                j.cancelled = True
                if j.copied:
                    ev = record()
            self.cancelled_jobs += 1
        with self._lock:
            return ev if ev is not None else self._last_done


def run_direct_save(
    client: _WorkerClient,
    job: DirectSave,
    ns_ids: Mapping[int, bytes],
    names: Mapping[int, str],
    sizes: Mapping[int, int],
    limit: int,
    copy_one: Callable[[DirectSave, int, Any, int], None],
    flush: Callable[[DirectSave], None],
    record: Callable[[], Any],
    wait_done: Callable[[Any], None],
    same_file: Callable[[], bool],
) -> int:
    """``run_saves`` for a ``DirectSave``: begin the step's saves, enqueue each block's GPU -> slot
    copy (``copy_one``, called with the job lock held; ``flush`` issues what it queued), wait for
    them (``wait_done`` on the event ``record`` makes), then commit. The same failure behaviour:
    a failed or cancelled copy, or a replaced RAM file, aborts every slot begun. Returns blocks
    committed. The caller calls ``DirectSaves.finish`` afterwards, whatever happened here."""

    def copy(gid: int, block_id: Any, off: int) -> None:
        with job.lock:
            if job.cancelled:
                raise SaveCancelled("the step moved on")
            copy_one(job, gid, block_id, off)
            job.copied += 1

    def sync() -> None:
        with job.lock:
            if job.cancelled:
                raise SaveCancelled("the step moved on")
            flush(job)
            job.done = record()
        wait_done(job.done)  # outside the lock: the next step may cancel meanwhile

    n = run_saves(client, job.saves, ns_ids, names, sizes, limit, copy, sync, same_file)
    # A job that began no slot (all stored) has copied nothing: nothing for a step to wait for.
    return n


def _run_saves_each(
    client: _WorkerClient,
    saves: Sequence[SaveEntry],
    ns_ids: Mapping[int, bytes],
    names: Mapping[int, str],
    sizes: Mapping[int, int],
    limit: int,
    copy: Copy,
    sync: Callable[[], None],
    same_file: Callable[[], bool],
) -> int:
    """``run_saves`` with one ``begin_save`` and one ``commit_save`` per block."""
    pending: list[tuple[bytes, bytes]] = []
    try:
        for s in saves:
            ns = ns_ids[s.gid]
            offs = client.begin_save(
                ns,
                s.key,
                s.parent,
                s.scope,
                tenant=s.tenant,
                scope_tag=s.scope_tag,
                depth=s.depth,
            )
            if offs is None:
                continue
            off = offs.get(names[s.gid]) if isinstance(offs, dict) else None
            if not in_bounds(off, sizes[s.gid], limit):
                client.abort_save(ns, s.key)
                continue
            pending.append((ns, s.key))
            copy(s.gid, s.block_id, off)
        sync()
        if not same_file():
            raise RuntimeError("the daemon's RAM file was replaced")
    except Exception as exc:  # fail open
        log.warning("KV save failed, dropped: %s", exc)
        for ns, key in pending:
            client.abort_save(ns, key)
        return 0
    return sum(1 for ns, key in pending if client.commit_save(ns, key))
