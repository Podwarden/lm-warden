# LM Warden KV store protocol, version 1, minor 13

The KV store daemon (`python -m lmw_kv.daemon`) keeps KV-cache blocks in a RAM tier
(a shared-memory file) and an encrypted NVMe tier. Any inference engine can talk to
it. The protocol knows only **namespaces**, **block keys**, **groups** and **byte
slots**; it has no notion of any engine, request or process role.

## Versions

`hello` returns `protocol` (the major version, 1) and, from minor 1 on, `minor`. A
daemon of minor 0 sends no `minor`; read that as 0. Inside protocol 1 every change is
backward compatible:

- Every field added in a minor is optional and has a stated default. A request without
  it means exactly what it meant before.
- **The daemon ignores fields it does not know.** An adapter written for a later minor
  still works against this daemon, and its extra fields change nothing.
- An op a daemon does not know is answered `unknown_op`. An adapter that needs a minor 1
  op checks `minor >= 1` first, or treats `unknown_op` like any failed call (fail open).

Minor 5 adds **binary request frames** (see "Binary frames") with four ops, `lookup_many`,
`begin_saves`, `commit_saves` and `abort_saves`: all the saves of one engine step in one
call, and all the lookups of one request in one call, with keys as raw bytes instead of hex
in JSON. Every JSON op of the earlier minors still works, on the same connection. An
adapter that wants the frames checks `minor >= 5` first and **never sends a frame to a
daemon that did not announce it**: an older daemon reads lines, and would read a frame as
several lines of garbage. The reference client asks `hello` on each new connection before
its first frame and answers "failed" (no cache) when the daemon is older. LM Warden's vLLM
connector needs the frames: with an older daemon it logs once and stays off. An older
adapter needs nothing: it keeps speaking JSON lines to a minor 5 daemon.

Minor 6 adds the **load-or-recompute cost model**: `lookup_many` replies also carry the
tier of each stored prefix (`tiers`) and the daemon's learned cost model (`cost`), and two
ops feed and report it, `calib_sample` and `record_decision`. Loading a prefix from RAM or
NVMe is not always faster than recomputing it on the GPU; the connector uses the reply to
load only what wins. Backward compatible both ways: an older daemon sends neither field
(tier unknown: the connector loads the whole stored prefix, as before), and an older
connector ignores them.

Minor 7 adds the op `prefetch`: promote blocks from NVMe into RAM before a load asks for
them. An adapter that wants it checks `minor >= 7`, or treats `unknown_op` like any failed
call (fail open; a request is then loaded from NVMe when it needs the blocks, as before).

Minor 8 adds the op `record_shadow` and `stats.shadow`: the connector's measurement of how
many prompt tokens would have matched had sliding-window groups been stored at every chunk
boundary. Optional like `prefetch`: an older daemon answers `unknown_op` and the connector
stops sending it for 30 s at a time.

Minor 9 adds the op `pin` and `stats.pins`: keep a conversation's stored blocks where they are
for a while ("keep this conversation warm"), and the `set_policy` keys `pin_max_pct` and
`pin_max_ttl_s`. Optional like `prefetch`.

Minor 12 adds the `begin_saves` flag 8, a **speculative** block (`spec` in `begin_save`): the
engine's per-chunk window snapshots, which only help if a later prompt shares part of this one. The
daemon gives such a block a slot only from spare RAM (it evicts nothing for it and keeps the share a
prefetch keeps free), never writes it to NVMe, drops it before any other block when room is needed
and does not count that as a loss, except one a lookup matched in the last 30 s: the
scheduler matched a request on it and its load is a step away, and dropping it would fail
that load (a hybrid model then recomputes the whole request). A non-speculative save of the same key promotes it to an ordinary
block, written to NVMe as usual. `stats.speculative` counts `saved`, `refused`, `dropped`,
`promoted`, `loaded` (pinned by a load: the snapshot was used), `kept_matched` (times a
matched one was passed over for that reason) and the `ram_blocks` held now. A daemon below minor 12 ignores the flag and stores the
block as any other, which is what it did before.

Minor 13 keeps one load-or-recompute cost model per model instead of one per daemon. `calib_sample`,
`record_decision` and `record_hits` take an optional `owner` (the model id the engine registered its
namespaces under); the `cost` on a `lookup_many` reply is the model of the first query's namespace.
A call that names no owner goes to the one model the daemon serves when exactly one is registered,
else to the shared model (minor 6's, still persisted as `calib.json`; each model's is
`calib-<owner>.json` beside it). `stats.calibration` is the served model's (or the shared one), with
`owner` and every model's under `by_owner`. A daemon below minor 13 ignores `owner`.

Minor 11 adds `raw_bytes` on `register_ns` for slot-frame namespaces (a map group to the bytes the group
would take uncompressed, informational) and `stats.compress.ram_pack`. An engine may register such a
namespace with groups *smaller* than its raw blocks (RAM packing): the daemon just sees smaller slots.

Minor 10 adds **slot-frame namespaces** and `compress` in `hello`. `register_ns` may carry
`payload: "slot-frame-v1"`: the engine compresses a group on its GPU before it reaches host
memory, so each group's slot (whose registered size is 16 bytes larger than the raw group)
starts with a 16 byte header (`lmw_kv/slotframe.py`: magic, codec, transform, raw length,
stored length, codec word) followed by the stored bytes. The daemon never decodes: it trims
the unused tail when it writes the group to NVMe, runs none of its own codec on it, and
accepts a promoted record shorter than the group when its header accounts for it. A daemon
below minor 10 rejects nothing: it ignores `payload` and stores whole slots, which is correct
but not smaller. `hello` also reports `compress`, the daemon's compression setting as asked
(`zstd`, `nvcomp`; absent when `off`), which is how an engine learns to compress on its side.
`stats.compress.engine_side` counts the groups seen this way.

Minor 3 adds the op `reclaim_nvme` (and the reply fields `freed` and `nvme_used`). An
adapter that needs it checks `minor >= 3`, or treats `unknown_op` like any failed call.

Minor 4 adds the field `deadline_s` to `reclaim_nvme`. A minor 3 daemon ignores it and may
keep deleting for up to its own 60 s after the caller left, so an adapter that cannot wait
that long sends no live (`dead_only` false) reclaim to a daemon below minor 4 and treats the
outcome of any reclaim it sent to one as unknown.

Minor 2 adds: `depth` on `begin_save` (the parent check) and `parent_refused` in
`stats`; `staging` on `register_ns` (staging namespaces), with `staging` in `stats` and
in each `by_namespace` row; `tag` on `begin_load`, `used` on `end_load`, the reuse
counters in `stats` (`reuse`, a `reuse` map in each `by_tenant` row, and
`by_model[*].reuse`) and the op `top_reused`; `pool_error` in `hello` and `stats`, and
`nvme_error`, `nvme_cap_effective_bytes` and `nvme_cap_note` in `stats` (the pool and
disk guards). Later minor 2 fields are listed here as they land. An adapter that needs
a minor 2 feature checks `minor >= 2`, or treats `unknown_op` like any failed call.

Minor 1 adds: `owner`, `model`, `role` and `rank` on `register_ns`; `tenant`,
`scope_tag` and `pos` on `begin_save`; `tenant` on `begin_load` and `record_hits`; the
ops `release_owner`, `retire_scopes` and `set_policy`; and the accounting maps in
`stats`.

## Transport

- A Unix stream socket, mode `0600`, path given by `--socket`. Put it on a
  host-local filesystem next to the RAM file (LM Warden uses `/dev/shm/lmw-kv.sock`),
  never on a volume another host or container also mounts: an engine must only ever
  reach the daemon whose RAM file it maps.
- The NVMe directory has one writer. The daemon holds an exclusive `flock` on
  `<nvme dir>/.lock` while it runs; a second daemon started on the same directory
  logs one warning and runs RAM-only. It tries the lock again every 30 seconds and
  turns NVMe on when it gets it.
- One JSON object per line, UTF-8, terminated by `\n`, in each direction. A line is
  at most 8 MiB (the daemon closes the connection on a longer one).
- From minor 5 a request may instead be a binary frame (see "Binary frames"); its reply
  is a JSON line like any other.
- A connection is a strictly ordered conversation: send a request, read its reply.
  The daemon answers the requests of one connection in order and may serve many
  connections at once. Do not pipeline more than you can match by `id`.
- Request: `{"op": "<op>", "id": <int>, ...fields}`. Reply: `{"id": <same>, "ok": true, ...fields}`
  or `{"id": <same>, "ok": false, "error": "<code>: <message>"}`. `id` is chosen by
  the client and echoed back; if the request was not valid JSON, `id` is `null`.
- A bad request never closes the connection.
- Byte values (namespace ids, block keys, scopes) are lower-case hex strings.
  Block keys, parent keys and namespace ids are exactly 32 bytes (64 hex chars); a
  scope is 0 to 255 bytes. Tenants, scope tags and models are exactly 16 bytes (32 hex
  chars), or empty: a missing field, `null` and `""` all mean empty. A position key is
  32 bytes, or empty. A value of the wrong length is `bad_request`.

Error codes: `bad_request` (missing or malformed field, rejected namespace or group
sizes), `unknown_op`, `internal` (the daemon failed; logged on its side).

## Memory model

`hello` returns `ram_path`, the shared-memory file that holds block data. The engine
maps it (read/write) itself. Offsets returned by `begin_save` and `begin_load` are
**byte offsets into that file**, one per group, each page-aligned. The daemon never
copies block data over the socket.

One size, one inode per daemon. The file keeps one size for the life of the daemon,
so a mapping stays valid. `ram_bytes` can be smaller than what was configured
(clamped to free shared memory) and is zero when there is no RAM tier. A daemon
that starts unlinks any file left at `ram_path` before it sizes and creates its
own, so each daemon run has a new inode. It never resizes or reuses a file that an
engine from an earlier run may still map. An engine checks, after every transfer,
that `ram_path` is still the inode it mapped (compare device and inode numbers). If
it is not, the daemon restarted: the engine treats that transfer as failed and stops
using the store, then attaches again on its own: it retries (back-off from 1 s to 30 s)
`hello`, `register_ns`, map and pin the new file, `register_ns` again, and resumes once
all of it worked. Meanwhile every lookup, load and save is a miss or a skip, never an
error. It waits for copies that still use the old mapping before it unmaps it.

## Concepts

- **Namespace**: everything that makes blocks interchangeable between engines: model
  repo and revision, tokenizer, KV dtype, block size, attention layout, KV groups,
  tensor/pipeline parallel size, `engine_family`, `layout_version`. Its id is
  `SHA-256("ns\0" + canonical JSON)` computed by the daemon; blocks of different
  namespaces never see each other.
- **Block key**: 32 bytes chained over the parent key, so a key commits to the whole
  prefix. See "Key derivation" below; the daemon never derives keys, adapters do.
- **Group**: one KV-cache group (for example full attention, or linear attention
  state). A block stores one payload per group; the sizes are fixed per namespace.
- **Scope**: opaque bytes stored with a block (for example a tenant or cache salt).
  The daemon stores it; it does not interpret it.
- **Tag**: an opaque string chosen by the client (for example an engine's request id)
  that ties `record_hits` and `pop_hits` together.
- **Owner** (minor 1): a string of at most 255 bytes naming who holds a namespace (for
  LM Warden, one loaded model row). A namespace keeps every owner that registered it.
  The empty owner `""` is the legacy owner of minor 0 adapters.
- **Model** (minor 1): 16 bytes that group the namespaces of one model (for example one
  per KV group and parallel rank). Accounting and fair shares work per model. Empty
  means the first 16 bytes of the namespace id: each namespace is its own model.
- **Tenant** (minor 1): 16 opaque bytes naming who pays for a block, for accounting and
  fair shares only. It is never part of a block key and never decides a hit. A block is
  charged to the tenant that saved it, then to the last tenant that loaded it ("last
  user pays"). Empty is the unattributed tenant.
- **Scope tag** (minor 1): 16 bytes, the public handle of a block's isolation scope,
  empty for a block anyone may share. The daemon only compares tags, so a client can
  retire a scope by its tag without ever sending the scope (see `retire_scopes`).
  "Tenants and isolation scopes" below gives LM Warden's encoding.
  An adapter must send `scope_tag` for every block saved under an isolation scope. The
  daemon cannot tell an isolated block from a sharing one, so an untagged block can be
  neither retired nor refused.
- **Position key** (minor 1): blocks of one prompt position across groups and ranks
  share `pos`, which defaults to `key`; the daemon evicts them together. An adapter
  that stores one prompt position in several namespaces (one per KV group or rank)
  sends the same `pos` for each, for example the key of that position computed with a
  namespace common to all groups and ranks. A state block then never leaves before its
  attention block.

## Key derivation

An adapter computes block keys itself (the daemon only stores them). Everything below
is exact; `lmw_kv/keys.py` is the reference implementation and the known-answer test
at the end lets you check yours. All hashes are SHA-256, HMAC is HMAC-SHA-256.

**Namespace id** (`ns`, 32 bytes; `register_ns` returns the same value, compute it to
check). Take the namespace object with the 11 fields of `register_ns`, serialise it as
JSON with keys sorted, separators `,` and `:` (no spaces), non-ASCII escaped as
`\uXXXX` (the default of Python's `json.dumps`), `kv_groups` as a list in order,
integers without a fraction. Then `ns = SHA256(b"ns\x00" + that_json_utf8)`.
`block_size` is **tokens per block**.

**Secret and salt.** The secret is 32 bytes. LM Warden's engine adapters read it from
the file named by the environment variable `LMW_KV_KEY_FILE`: text, first line
`v1:<64 hex chars>` followed by a newline (the LM Warden network key file). Missing or
malformed means no caching. The salt is 0 to 255 bytes of opaque data (for example a
tenant or cache salt; empty if the engine has none). Different salts give disjoint
keys. Encode a salt as `salt_field = bytes([len(salt)]) + salt`.

LM Warden's vLLM adapter builds the salt from the request's `lmw_scope` (hex, empty
by default) and vLLM's `cache_salt`. With no `cache_salt` (missing or empty) the salt
is the scope bytes. With one, the salt is
`SHA256(b"lmw-cache-salt\x00" + bytes([len(scope)]) + scope + utf8(cache_salt))`, so
two cache salts on one prefix never share a block.

**Root key** (the `parent` of the first block):
`root = HMAC(secret, b"root\x00" + salt_field + ns)`.

**Block key**:
`key = HMAC(secret, b"blk\x00" + salt_field + ns + parent + tokens)` where `parent`
is the previous block's key (32 bytes, the root key for block 0) and `tokens` is the
block's token ids, each as an unsigned 32-bit little-endian integer, concatenated.

**Which tokens.** Cut the prompt's token ids into consecutive blocks of exactly
`block_size` tokens starting at token 0. Only whole blocks have keys; a partial
trailing block is never stored or looked up. Block `i` covers tokens
`[i*block_size, (i+1)*block_size)` and chains on block `i-1`'s key.

**Lookup order.** Pass `keys` to `lookup` and `begin_load` ordered from the first
block (`i = 0`) onward; the reply counts or loads the longest stored **prefix**, and
stops at the first missing block. Multiply the count by `block_size` for tokens.

Known answer (namespace JSON above with `model_repo` `org/model`, `revision_sha` `r1`,
`tokenizer_sha` `tok`, `kv_dtype` `fp8`, `block_size` 16, `attention_layout` `hnd`,
`kv_groups` `["full","gdn"]`, `tp` 1, `pp` 1, `engine_family` `test`, `layout_version` 1;
secret = bytes 0 to 31; salt empty; block 0 = token ids 0..15, block 1 = 16..31):

```
ns:     1040228e1c4af1f3270767fb15964b9f3e83c48b22525ea45659c674c90221d4
secret: 000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f
root:   ffd19c51b3df702ea5c0e1d49ccbb1514127ed54fc13d77b3e1a631c680435e8
block0: d51d2dfcc1c7d9cfe31a2c1d11a05b24bf749635fad595ebf4247b0939b8ebfa
block1: 1598d74a71e78da4932e9d20b94f2395f03a22cba058ed7be646d9684a2771df
```

## Tenants and isolation scopes

LM Warden names each API key to the cache with values derived from the network key
(the 32-byte secret above, called `nk` here). The daemon never derives them; it only
stores and compares them. `lmw_kv/scopes.py` is the reference implementation. All
hashes are SHA-256, HMAC is HMAC-SHA-256 keyed with `nk`. `utf8(x)` is the UTF-8 bytes
of a string, `u8(n)` one byte, `u32le(n)` an unsigned 32-bit little-endian integer.
A network key that is not 32 bytes, or a negative epoch, is an error.

- `kv_tenant_id` is a key's stable cache identity. Traffic with no API key uses the
  tenant id `internal`, which is always sharing.
- **Tenant tag** (16 bytes), for accounting only, never part of a block key:
  `tenant = HMAC(nk, b"lmw-tenant\x00v1\x00" + utf8(kv_tenant_id))[:16]`.
- **Isolation scope** (32 bytes) of an isolated key at epoch `epoch` (an integer, 0 or
  more, written in decimal ASCII):
  `scope = HMAC(nk, b"lmw-scope\x00v1\x00" + utf8(kv_tenant_id) + b"\x00" + ascii(epoch))`.
  A sharing key's scope is empty. The scope is the `lmw_scope` of "Key derivation"
  (sent as hex).
- **Scope tag** (16 bytes), the public handle of a scope:
  `scope_tag = SHA256(b"lmw-scope-tag\x00" + scope)[:16]`, and empty for an empty scope.
- **GPU cache salt**, the engine `cache_salt` LM Warden sends: with `cs =
  utf8(client_salt)` (the client's salt, maybe empty),
  `"lmw1:" + hex(HMAC(nk, b"lmw-gpu\x00" + u8(len(scope)) + scope + u32le(len(cs)) + cs))`,
  hex in lower case. The scope length byte keeps the sharing form (empty scope) and the
  isolated form apart.
- **Model tag** (16 bytes), names a model for per-model accounting:
  `model_tag = SHA256(b"lmw-model\x00" + utf8(owner) + b"\x00" + utf8(revision))[:16]`.

Known answer (`nk` = bytes 0 to 31, `kv_tenant_id` `t1`, epoch 0; the GPU salt of that
scope with client salt `abc`; the sharing GPU salt of client salt `lmw1:x`; the model
tag of owner `m1`, revision `851bf6e8`):

```
tenant:       cc1426b65e852de2c716fa6e209b70e5
scope:        16077d3e8febec67e6006b804025ebe8bd8dc505c7187edfd737362d9e06f3ce
scope_tag:    e59b05605013afe4e2b61c139735fd4d
gpu_salt:     lmw1:e0438dafb1f71eefab002a6908359e0484c4d494676d89650f025b1b8ed1cf13
gpu_sharing:  lmw1:a49883a97abbb59ce52fbbb41b8afb5ea9e2576b3c35cf5233aab7efc474191f
model_tag:    6f466aae377f940c46bc6ad6566d9b46
```

These values are secrets of the key holder (except the model tag). They never appear in
a log line, a history row, a capture or an engine's argv.

On the wire (minor 1) the tenant tag goes in `tenant`, the scope tag in `scope_tag`,
the model tag in `model`. The daemon's error messages never repeat them.

## Ops

### `hello`
Request: `{"op":"hello","id":1}`
Reply: `protocol` (int, 1), `minor` (int, 2; missing on a minor 0 daemon), `ram_path`
(string), `ram_bytes` (int), and (minor 2) `pool_error` (string, sent only when there
is no RAM pool for a reason; missing means null: the same text as `stats.pool_error`). Check `protocol == 1`
before anything else. The daemon creates the RAM file (and commits all of it) before it
listens, so once `hello` answers the file at `ram_path` exists with `ram_bytes` bytes
(0: no RAM tier).

### `register_ns`
Request: `namespace` (object with exactly the fields `model_repo`, `revision_sha`,
`tokenizer_sha`, `kv_dtype`, `block_size`, `attention_layout`, `kv_groups` (list of
strings), `tp`, `pp`, `engine_family`, `layout_version`) and `groups` (object: group
name to the byte size of one block's payload for that group, positive integers), and
optionally `nvme` (boolean, default `true`). With `nvme` false the namespace's blocks
stay in RAM only: `commit_save` never queues an NVMe write for them, and `lookup`,
`begin_save` and `begin_load` ignore any copy already on NVMe.

Minor 1 fields, all optional:

- `owner` (string, at most 255 UTF-8 bytes, default `""`). The namespace remembers each
  owner with its `nvme` flag. NVMe is on for the namespace only while every owner
  wants it. The legacy owner `""` registering again sets its own flag again (the last
  registration wins, as in minor 0). `release_owner` drops an owner.
- `model` (hex, 16 bytes or empty, default empty: the first 16 bytes of the namespace
  id).
- `role` (string, at most 32 bytes, default `"attention"`): which part of the model the
  namespace holds, for example `attention`, `gdn_state` or `mtp`. Reported in `stats`.
- `rank` (int, 0 or more, default 0): the parallel rank, reported in `stats`.

`model`, `role` and `rank` are fixed by the first registration of the namespace; a
later registration with other values only adds its owner.

Minor 2 adds `staging` (boolean, default `false`; any other type is `bad_request`). A
staging namespace keeps a block in RAM only while it moves between the engine and NVMe
(a disk-only model). The rules, all inside the daemon and only for staging namespaces:

- A namespace is staging only while its NVMe is on for every owner and every owner
  registered it with `staging: true`. One owner without it makes a plain namespace.
  `release_owner` and registering again decide it again.
- While the NVMe tier is off (switched off by an error, or the directory not yet ours),
  `begin_save` answers `null`. The daemon logs one warning each time this starts.
- A `commit_save` that cannot queue its NVMe write drops the block instead of keeping it
  in RAM.
- Once a block's NVMe write lands, its RAM copy goes at once. If a load pins it, it goes
  at that load's `end_load`.
- A write that does not land (no room under the cap, a tenant's NVMe cap, an owner
  without NVMe joining meanwhile, an NVMe error, its scope retired) drops the block, at
  `end_load` if a load pins it.
- A block a load read from NVMe leaves RAM when the last load pinning it ends.
- Saves being written or waiting for their write hold at most half the pool's slots;
  past that, `begin_save` answers `null`. Loads may use any free slot.
- With no free slot a staging block may evict like a load. Under `lru` that is the
  usual victim. Under `fair` it takes a dead position, or else the least recently used
  one whose every RAM block is also on NVMe, and never one that is only in RAM: with
  neither, `begin_save` answers `null`. Tenant RAM caps and shares do not apply to
  staging blocks: they are not counted in any tenant's RAM bytes.
- These drops are not evictions: they count in `stats.staging`, never in `evictions`,
  `ram_evictions` or `evicted_by`.

`lookup` is unchanged: a staging block counts while it is in RAM (committed) and, once
written, through NVMe.
Reply: `ns` (hex id). Idempotent; registering again with different group sizes is
`bad_request`. A namespace whose blocks need larger slots than the RAM pool has may
wait for the pool to go idle, then run without RAM (lookups return 0) until it
registers again.

### `lookup`
Request: `ns`, `keys` (list of hex). Reply: `n`, the number of leading keys stored
(RAM or NVMe). Blocks still being saved do not count. An unknown namespace gives 0.

`lookup` takes no lock in the daemon and reads no disk: it is answered from the in-memory
indexes on the daemon's event loop, so it does not wait behind saves, evictions or NVMe
writes. Its answer is a snapshot (a block may land or leave while the keys are walked);
`begin_load` decides and may return fewer blocks.

### `begin_save`
Request: `ns`, `key`, `parent` (the previous block's key, or the root key), `scope`,
and optionally (minor 1) `tenant` (16 bytes, default empty), `scope_tag` (16 bytes,
default empty: a sharing block) and `pos` (32 bytes, default `key`). Minor 2 adds
`depth` (int, 0 or more, default unknown; a negative number, a boolean or a non-integer
is `bad_request`): the block's index in its prefix chain, 0 for the first block.
With `depth` above 0 the reply is `null` unless the parent is stored in the same
namespace (in RAM in any state, or on NVMe) and its scope is not retired. `depth` 0 or
no `depth` skips the check. Send `depth` only for namespaces saved as a prefix chain
(attention groups, including the MTP layer). Do not send it for sparse state
namespaces: a state block's parent key belongs to the attention chain, so the check
would refuse every state block. The check reads in-memory indexes only.
Reply: `offsets`: object group to byte offset, or `null` when the block already
exists or is being saved, or there is no free slot, or the namespace is unusable
(not registered, or released by its last owner). It is also `null` when `scope_tag`
is retired, and for any non-empty `scope_tag` while the retired scope file cannot be
read (see `retire_scopes`). An adapter must send `scope_tag` for every block saved under an isolation scope. The
daemon cannot tell an isolated block from a sharing one, so an untagged block can be
neither retired nor refused.
On an object, write each group's payload (exactly its registered size) at its
offset, then `commit_save`.

### `commit_save`
Request: `ns`, `key`. Reply: `{}`. The block becomes visible to lookups and is
queued for its NVMe write (only if its namespace has `nvme` true). Unknown or already committed blocks are ignored.

### `abort_save`
Request: `ns`, `key`. Reply: `{}`. Gives back a slot from `begin_save` that will not
be committed. A block that is not being saved is ignored.

### `begin_load`
Request: `ns`, `keys`, and optionally (minor 1) `tenant` (16 bytes, default empty).
A non-empty `tenant` takes over the charge of every loaded block, in RAM and on NVMe.
Minor 2 adds `tag` (string, at most 255 UTF-8 bytes, default none; anything else is
`bad_request`): a name for the request, the same on every rank and group that loads
for it. Each position returned counts one load per tag (one per call without a tag).
Without a tag a load never counts a reload (see `end_load`).
Reply: `handle` (int), `slots`: a list, one object
(group to byte offset) per key, for a prefix of `keys` (it may be shorter than
`lookup` reported, or empty), and `nvme` (int): how many of those blocks this call
read from NVMe (the rest were already in RAM). Blocks that live only on NVMe are
first read into RAM, so this call can take a while. The listed slots are pinned: they stay valid until
`end_load`. Read them from the file, then end the load.

### `end_load`
Request: `handle`. Reply: `{}`. Releases exactly the pins that `begin_load` took.
An unknown or ended handle is ignored.
Minor 2 adds `used` (boolean, default unknown; `null` is unknown too; anything else is
`bad_request`). Send `used: true` once every slot was copied, the copy synced and the
RAM file checked unchanged. It counts one reload of each position the load returned,
once per `begin_load` tag, after the pins are released: a `ram` reload when the
position was in RAM at `begin_load`, an `nvme` reload when that call read it from NVMe.
`false` or no `used` counts nothing more. With loads split into windows, `used` is per
window: if a later window fails, the earlier windows' reloads stay counted. Counters
are advisory, so this is accepted.

### `record_hits`
Request: `tag`, `ram_tokens` (int), `nvme_tokens` (int), `load_s` (number), and
optionally (minor 1) `tenant` (16 bytes, default empty).
Reply: `{}`. Adds to the running totals kept for `tag`. The daemon keeps the most
recent 10 000 tags. The tokens are also added to the tenant's totals in `stats`.

### `calib_sample` (minor 6)
Request: `kind` (`"compute"`, `"ram"` or `"nvme"`), `tokens` (int), `seconds` (number).
Reply: `recorded` (bool; false for a sample that is too small, too slow or of an unknown
kind). One data point for the cost model: `compute` is a GPU prefill of `tokens` that took
`seconds`. The daemon also learns the load lines itself, from `record_hits`: a load of one
tier is a sample of it, and a mixed load gives NVMe what the RAM line leaves of its time.
Each line is a Theil-Sen fit over its latest 96 samples, from 8 samples on; before that it
is a default (the d5 measurements on the latency-fixed daemon, RAM a guess). Only loads that completed are samples. The window is kept in `calib.json` in the
NVMe directory (`LMW_KV_CALIB_PATH` overrides; with no NVMe tier and no override it is in
memory only), written at most every 30 s.

### `record_decision` (minor 6)
Request: `loaded_ram`, `loaded_nvme`, `skipped_ram`, `skipped_nvme` (tokens), `why`
(string, optional). Reply: `{}`. Counts what the connector decided for one request (it
sends it when something was skipped); `stats.calibration` shows the totals and the last 50.

### `prefetch` (minor 7)
Request: `ns`, `keys` (hex, in prefix order), `tenant` (16 bytes, optional). Reply: `queued`,
the number of keys accepted. The call reads nothing from disk: the daemon promotes the keys
that are on NVMe and not in RAM on background threads, in order, and stops at the first it
cannot serve. A `begin_load` of such a key meanwhile waits for the promotion in flight (it
does not read the record twice). It never evicts: a promotion takes a free slot only while
at least a tenth of the pool's slots would stay free, and, under the `fair` policy, only
below the tenant's `max_ram_pct`; otherwise the key is skipped and loads from NVMe when a
request needs it. A staging namespace ignores it (reply `queued: 0`). The promoted block is
charged to `tenant` as a load would charge it. `stats.prefetch` counts `queued`, `promoted`,
`already_ram`, `refused_no_room` and `failed`.

### `record_shadow` (minor 8)
Request: `lookups`, `lookups_missed`, `matched_tokens`, `hypothetical_tokens`, `chunk_tokens`
(integers, counts since the connector's last call) and `feature_on` (boolean). Reply: `{}`.
Adds the counts to `stats.shadow`. The connector sends it at most every 5 s, and only for a
model with sliding-window groups. `stats.shadow` is `{lookups, lookups_missed, matched_tokens,
hypothetical_tokens, resumable_tokens_missed, chunk_tokens, feature_on}`, where
`resumable_tokens_missed = hypothetical_tokens - matched_tokens`. Per lookup, in tokens past the
GPU's own prefix: `matched` is what the store matched (window anchors gate it);
`hypothetical` is how far the full-attention groups match, rounded down to a `chunk_tokens`
boundary and never below `matched`. It assumes the window anchors are the only gate: for a model
with state groups (GDN, Mamba) it is an upper bound. It is an estimate from the lookup alone, not
a replay: it ignores the cost of the extra saves and whether the load would beat recomputing.

### `pin` (minor 9)
Request: `ns`, `keys` (hex, in prefix order, at most 16384), `tenant` (16 bytes, optional),
`ttl_s` (number, 0 to 31 days; 0 releases the pins of these keys) and `preload` (boolean,
default false). Reply: the counts `pinned` (blocks among the keys now pinned, new or
extended), `ram` and `nvme` (how many of those are pinned in each tier), `missing` (keys from
the first one that is not stored, or all of them for an unknown namespace), `refused` (keys from
the first one a limit refused), `released`, `preload_queued`, and `tenant_ram_bytes`,
`tenant_nvme_bytes`, `ram_bytes`, `nvme_bytes` (pinned bytes now).

A pin keeps a block where it is. A block in RAM cannot be evicted while it is pinned (any
policy, watermarks included) and is charged to `tenant` as a load would charge it. A block
that is only on NVMe is not read: its segment goes last in the reclaim order (in `lru` and
`fair` alike) but is never refused, so when nothing else can be freed it is reclaimed and its
pin is forgotten. The expiry is the shorter of `ttl_s` and the policy's `pin_max_ttl_s`
(default 3600 s); asking again extends a pin, never shortens it. `preload` also starts
`prefetch` of the keys, which only uses free memory.

The walk stops at the first key that is not stored or that a limit refuses, as a later block
of a prefix is no use without its parent. The limits, per tier: all pins together hold at most
`policy.pin_max_pct` percent of it (default 0, which refuses every pin), and each tenant at
most its weighted part of that (the weights of the tenants the policy lists, of those holding
pins and of the asker), bounded by its own `max_ram_pct` or `max_nvme_pct`. Another tenant's
pins therefore cannot use up a tenant's part. Nothing is charged for the call itself;
`stats.pins` has `max_pct`, `max_ttl_s`, the pinned bytes and blocks per tier and their limits,
`tenants` (how many hold pins) and the counters `requests`, `pinned_blocks`, `extended`,
`released`, `expired`, `refused_global`, `refused_tenant`, `refused_off` and `stale` (pins
dropped because their block left by a path that ignores pins).

### `stats.lookups` (minor 9)
`{"queries", "queries_hit", "blocks_asked", "blocks_ram", "blocks_nvme", "blocks_untiered"}`,
counted since the daemon started over every `lookup` and `lookup_many` query (a query is one
namespace and one list of keys; the connector also sends one-key queries to probe for window and
state snapshots, so these are rates of probing, not of requests). `blocks_ram` and `blocks_nvme`
are the stored blocks found in each tier (`lookup_many`, minor 6 replies), `blocks_untiered`
those the plain `lookup` found, and `blocks_asked` minus what was found is the misses.

### `stats.compress` (minor 7)
`{"codec", "blocks", "raw_record_bytes", "stored_record_bytes"}`: the codec the daemon writes
NVMe blocks with (`"none"` in a build without a block codec plug-in, which is the only
choice there) and what the blocks written with it took, against what they would have taken
uncompressed. Compression is a property of the NVMe segment files, not of the wire: no op
changes and RAM holds plain bytes. A build without a plug-in reads segments of format
version 1 and treats a version 2 record as a miss. See `lmw_kv/format.py` and
`lmw_kv/codec.py`.

### `pop_hits`
Request: `tag`. Reply: `hits`: `{"ram_tokens", "nvme_tokens", "load_s"}`, or `{}` (an
empty object) when nothing was recorded for `tag`. The tag is forgotten. A client tells
"nothing recorded" (`{}`) from a failed call (no reply, `ok: false`); daemons before this
revision replied `null` for nothing recorded, which a client reads as `{}`.

### `stats`
Reply: `stats`: `ram_bytes`, `ram_used`, `nvme_used`, `nvme_enabled`, `blocks`,
`evictions`, `nvme_evictions`, and (minor 6) `calibration`: `tiers.{ram,nvme,compute}` each
`{a, b, samples, samples_total, fitted, break_even_tokens}` (`break_even_tokens`, for a
load tier: the fewest tokens above which loading beats recomputing, null when never),
`skipped.{ram,nvme}` `{decisions, tokens}`, `loaded`, and `recent` decisions. `nvme_used` is the bytes of the segment files on disk
(what the NVMe cap limits), not the live payload.

Minor 1 adds (byte counts are RAM slot bytes and NVMe record bytes on disk; tenants,
models and namespaces are hex):

- `policy` (`"lru"` or `"fair"`) and `nvme_cap_bytes` (the operator's cap,
  `--nvme-cap-gb`, while NVMe is on; 0 while it is off). The cap the store enforces can
  be lower: see `nvme_cap_effective_bytes` (minor 2).
- `pool_error` (string or null, minor 2, default null): why there is no RAM pool. The
  daemon compares the pool it is asked for with the free space of the pool file's
  filesystem (`statvfs`, plus the size of an earlier pool file it replaces). A pool that
  does not fit is not created and not shrunk: `RAM pool 8 GiB does not fit /dev/shm 2
  GiB` (figures in GiB, at most one decimal). When space there is still held by deleted
  files (an earlier daemon's pool that an engine still maps) the text says so. A pool
  that fits but would shrink to nothing (the 2 GiB kept for the engines, or free memory)
  or fails to commit has a reason too. The store then stores nothing: every save is
  refused (fail open).
- `nvme_error` (string or null, minor 2, default null): why the NVMe tier is off while it
  is off, for example `NVMe tier off: /tmp is on the root filesystem (overlay); mount a
  dedicated disk there, or set kv_store_nvme_allow_root_disk`. The daemon refuses an NVMe
  directory whose filesystem is the root filesystem (`st_dev` of `/`) or an `overlay`,
  `tmpfs` or `ramfs` mount (from `/proc/self/mountinfo`; where that is missing only the
  `st_dev` rule applies), unless started with `--nvme-allow-root-disk`. Also a missing
  marker (`--nvme-marker`), a lock held by another daemon, a disk with no room left
  (below), or an I/O error that switched the tier off.
- `nvme_cap_effective_bytes` (int, minor 2, default `nvme_cap_bytes`): the cap the store
  enforces, `min(--nvme-cap-gb, segment bytes on disk + free bytes - 15% of the
  filesystem's size)`, worked out when the tier comes on (at start and on each retry),
  not per write; 0 while NVMe is off. When that is 0 the tier stays off and `nvme_error` says the disk
  is too full.
- `nvme_cap_note` (string or null, minor 2, default null): why the cap in force is under
  `--nvme-cap-gb`, for example `cap 250 GB clamped to 42.1 GB: the filesystem has 49.5 GB
  free and 15% is kept free` (figures in GB of 10^9 bytes).
- `parent_refused` (int, minor 2): `begin_save` calls refused by the parent check, since
  `started_at`.
- `staging` (minor 2): `namespaces` (how many namespaces are staging now), `in_flight`
  (RAM slots held by staging blocks now, in any state), and since `started_at`:
  `save_refused` (staging saves answered `null` because NVMe was off, half the pool was
  already saving, or no slot could be found), `save_waited` (staging saves that found no
  room and waited for writes to land, up to 1.5 s, before they got a slot or were
  refused; a save that waits answers later, so a client gives `begin_save`,
  `commit_save` and `abort_save` a deadline longer than that wait), `write_dropped` (staging blocks dropped
  because their write could not be queued or did not land) and `released` (staging
  blocks that left RAM once on NVMe).
- `started_at` (float, Unix seconds, wall time): when the store started. Evictions,
  `evicted_by` and the hit token counts below are counted since then; a daemon that
  does not send it is read as "unknown".
- `retired_scopes` (int, how many scope tags are retired), `isolation_refused`
  (boolean: the retired scope file cannot be read, so isolated blocks are refused) and
  `retired_persist_degraded` (boolean: some retired tags are in memory only).
- `dead_bytes`: `{"ram", "nvme"}`, bytes of blocks no one can use again (retired scope,
  or a namespace with no owner). They are not counted below.
- `by_tenant`: tenant to `ram_bytes`, `nvme_bytes`, `ram_share`, `nvme_share` (its fair
  share in bytes, summed over models), `ram_evictions`, `nvme_evictions` (its blocks
  evicted), `evicted_by` (tenant to how many of its blocks that tenant's saves evicted),
  `ram_tokens`, `nvme_tokens` (from `record_hits`).
- `by_model`: model to `owners` (list), `last_owner` (the owner that registered the
  model last, `""` if none: it names a model whose owners are all released), `weight`, `ram_part`, `nvme_part` (its part of
  each tier in bytes), `ram_bytes`, `nvme_bytes`, and `tenants`: tenant to `ram_bytes`,
  `nvme_bytes`, `ram_share`, `nvme_share`, `ram_evictions`, `nvme_evictions` and
  `evicted_by` inside that model (the eviction fields default to 0 and `{}` when a
  daemon does not send them). A tenant whose blocks were all evicted keeps its row. The
  per-model eviction counts are kept for the 4096 most recently counted pairs; `by_tenant`
  keeps every count.
- `by_namespace`: namespace id to `model`, `role`, `rank`, `owners` (owner to its
  `nvme` flag), `live` (false once the last owner is released), `ram_bytes`,
  `nvme_bytes`, and (minor 2) `staging` (boolean: the namespace is staging now) and
  `block_size` (int: tokens per block of the namespace, so tokens per position; absent from
  daemons before this field, 0 when unknown).
- `reuse` (minor 2), store-wide: `reuse_persist_degraded` (boolean), `half_life_s`
  (21600, the decay half-life), `order` (`"lru"`: the victim order inside one pair) and,
  since `started_at`, `nvme_bytes_written` (record bytes that landed on NVMe) and
  `nvme_bytes_read` (record bytes read back by promotions).
- `reuse` in each `by_tenant` row, and `by_model[*].reuse`: tenant to the same map for
  that model (minor 2; beside `tenants`, for the pairs listed there and every pair with
  a position stored now). Two views. A daemon that does not send it is read as "not
  available".
  - `charged`, the tenant paying for a position now: `positions` and
    `positions_reloaded` (stored now, and stored now with at least one reload), each
    `{"ram", "nvme"}` (a position in both tiers counts in both); `reloads`,
    `ram_reloads`, `nvme_reloads` (of the positions stored now); `evicted_hist`.
  - `saver`, the tenant that saved a position: `positions` and `positions_reloaded`
    (ints, a position counted once across tiers), `saver_reloads`, `evicted_hist`,
    `nvme_bytes_written`, `nvme_bytes_read`, `wasted_nvme_bytes`, `regret`,
    `admission_skipped` and `ghost_admitted` (both 0 in this minor). In the saver view
    "reused" means reused by the saver itself: `positions_reloaded`, the saver
    histogram and `wasted_nvme_bytes` count only `saver_reloads`, never reloads by other
    tenants. So another key's reload of a sharing key's position never moves the
    sharing key's own figures.
  - `evicted_hist`: per tier (`ram`, `nvme`), per bucket of reloads when the position
    left that tier by eviction or reclaim (`"0"`, `"1"`, `"2-3"`, `"4-7"`, `"8+"`),
    `{"positions", "bytes"}`, since `started_at`. Staging releases are not evictions
    and are not counted.
  - `wasted_nvme_bytes`: NVMe bytes written for positions that left NVMe without a
    reload by their saver. `regret`: saves of a position that left both tiers less than
    24 hours earlier.
  - A position whose every block is dead (retired scope, or a namespace with no owner)
    appears in no figure.

A **position** is `(model, pos)`: the same `pos` in every namespace of a model (every
group and rank) is one position, counted once. Its counters live from the first commit
of any member until it leaves both tiers. **No decision between two (model, tenant)
pairs reads reuse counters.** No victim, refusal or admission reads them at all in this
minor: they only count.

### `release_owner` (minor 1)
Request: `owner` (string, at most 255 bytes). Reply: `released` (int): how many
namespaces were left with no owner. The owner is dropped from every namespace that
has it; an unknown owner is not an error (`released` 0). A namespace left with no owner
is unregistered until it registers again: `lookup` gives 0, `begin_load` gives no
slots, `begin_save` gives `null`, and its blocks are the first to be evicted under
`fair`. Until they are evicted its blocks stay, and registering again makes them
visible again.

### `retire_scopes` (minor 1)
Request: `scope_tags` (list of hex, each 16 bytes). Reply: `added` (int): how many of
them were not retired before. A retired scope tag is retired for good. Its blocks are
never found, loaded or saved again, in any tier, and are the first to be evicted under
`fair`. The op is idempotent: sending the same tags again adds 0, so a client can send
its whole list again after every reconnect (LM Warden does). A tag of the wrong length
anywhere in the list is `bad_request` and retires none of them.

The set takes effect in memory at once. While the NVMe tier is on it is also kept in
`<nvme_dir>/retired.db`, an SQLite file with one table `retired` (`tag` BLOB primary
key, `at` REAL seconds since the epoch), so it survives a restart. A daemon without
NVMe keeps it in memory only and relies on the client sending it again.

Failure is closed for isolation. If the file cannot be opened, read or written when
the daemon attaches it (at start, or when the NVMe tier comes on), the daemon logs an
error, keeps every tag it knows retired and reports `isolation_refused: true` in
`stats`. Every block with a non-empty scope tag is then refused (`lookup` stops at it,
`begin_load` stops before it, `begin_save` gives `null`) until a later attach works, in
practice a restart. Sharing blocks are not affected, and the daemon keeps serving. A
later write that fails keeps the new tags retired in memory, retries them on the next
write and reports `retired_persist_degraded: true`.

The reuse counters (minor 2) are kept the same way in `<nvme_dir>/reuse.db`, one table
`reuse` keyed by (model, position) with one column per counter of a position. The
daemon writes the changed rows in one transaction every 30 seconds and at a clean stop,
outside the store lock. Only positions with a member on NVMe are written. At attach, a
row whose position has no NVMe member is deleted, and a position on NVMe with no row
starts with no reloads and `d = 1`. Unlike `retired.db`, failure is open: if the file
cannot be opened, read or written, the daemon keeps counting in memory, logs one warning
and reports `reuse.reuse_persist_degraded: true`. No isolation property depends on it.

### `set_policy` (minor 1)
Request: `policy`, an object. Reply: `{}`. Every key is optional (missing means the
default), and keys the daemon does not know are ignored:

- `mode`: `"lru"` (the default) or `"fair"`.
- `idle_ram_s`, `idle_nvme_s`: seconds unused after which a block is idle and loses its
  protection; numbers above 0, default 7200 (2 hours) and 604800 (7 days).
- `ram_high_pct`, `ram_low_pct`, `nvme_high_pct`, `nvme_low_pct` (minor 7): watermarks, an
  integer 1 to 100, percent of the tier. When a tier's use passes its high mark the daemon
  evicts in the background, one position (RAM) or one segment (NVMe) at a time in the
  policy's own victim order, until use is at or below the low mark; a save then rarely
  has to evict while it waits. A high mark of 100 is off (the default: eviction only when
  room is needed). Given a high mark alone the low one is ten points under it; given
  both, the low one must be below the high one. `stats.watermark` shows the marks and
  what the passes did (`ram_passes`, `ram_evicted`, `nvme_passes`, `nvme_freed_bytes`).
  Pinned blocks, blocks being saved and blocks waiting for their disk write are never
  trimmed; a pass that finds nothing it may evict stops.
- `pin_max_pct` (minor 9): an integer 0 to 50, the share of each tier that keep-warm pins
  (`pin`) may hold in all; 0, the default, refuses every pin. `pin_max_ttl_s`: the longest
  a pin lasts, a number above 0, default 3600.
- `owners`: owner to weight (integer 1 to 100). A model's weight is the largest weight
  of its owners, default 1.
- `tenants`: tenant (hex, 16 bytes) to `{"weight", "max_ram_pct", "max_nvme_pct"}`.
  `weight` is an integer 1 to 100, default 6 (LM Warden sends a key's scheduler
  priority plus 1). `max_ram_pct` and `max_nvme_pct` are hard caps, an integer 1 to 100
  (percent of that tier) or `null` for no cap (the default). A tenant not listed gets
  the defaults.

A policy with any bad value is `bad_request` and changes nothing: the previous policy
stays in force. A good one replaces the whole policy at once; the next eviction uses
it. The daemon starts with `{"mode": "lru"}`.

### `top_reused` (minor 2)
Request: `view` (`"admin"` or `"holder"`), `n` (int, 1 to 50), and optionally `model`
and `tenant` (16 bytes each, default any). `tenant` is required for `"holder"`.
Anything else is `bad_request`. Reply: `rows`, at most `n` stored positions, most
reloaded first, never a dead one. A minor 1 daemon answers `unknown_op`: read that as
"not available".

- `"holder"`: the tenant's own top list, ranked by its own reloads (a bounded top-64
  count per tenant), so it never shows reloads by other tenants. A row is `label`,
  `model` (hex), `depth` (-1 when unknown) and `reloads` (the tenant's own count).
- `"admin"`: positions reloaded at least once, by all reloads (with `tenant`: only those
  it is charged for). A row adds to the holder fields `decayed` (the reload count
  halved every `half_life_s`), `last_reload` and `first_saved` (Unix seconds, wall time;
  `last_reload` 0 when never), `tiers` (list of `"ram"`, `"nvme"`), `tenants_seen` (how
  many distinct tenants reloaded it, at most 4), `many` (true once a fifth one did) and
  `charged` (hex tenant).

### `reclaim_nvme` (minor 3; `deadline_s` minor 4)
Request: `bytes` (int, 1 to 2^50) and optionally `dead_only` (bool, default false) and
`deadline_s` (a positive number: how long the caller will wait; the daemon works to it, at
most its own 60 s, and deletes nothing for the call after it; a daemon that predates the
field ignores it). Reply:
`freed` (int, bytes of segment files deleted) and `nvme_used` (int, the bytes that count
against the cap after). Anything else is `bad_request`. The daemon deletes whole segments
until about `bytes` are freed or nothing more can go, and answers with what it freed,
which can be less than asked (blocks a load is reading, or whose descendants are busy,
stay) and is 0 while NVMe is off. Order: segments of dead namespaces first (no owner, or
never registered since the store opened and the grace is over; a retired scope inside a
live namespace does not count, a segment holds blocks of many scopes), the oldest first; then, unless `dead_only`, the eviction policy's own choice (`lru`: the oldest
segment; `fair`: the best-scored one). A dropped block loses its NVMe copy exactly as when
a write needs room: a block with a valid RAM copy stays present, one without is gone with
its descendants. The work runs on the writer thread, in line with the NVMe writes, so it
never deletes a segment under a write in flight, and the lock is let go between segments.
The job is queued ahead of the pending writes (it waits only for the write in flight) and
the daemon works to one deadline: `deadline_s` (minor 4; at most, and without it, 60 s). It
stops deleting for a call that has run out of time and answers with what it had freed; a
client's socket should outlast `deadline_s` by a margin (the bundled client: 2 s; without
`deadline_s`, 90 s).
A minor 2 daemon answers `unknown_op`: read that as "cannot reclaim".

A **label** is `HMAC-SHA256(label_key, "lmw-reuse-label\0" + view_tenant + model +
pos)`, its first 6 bytes in hex (12 characters). `view_tenant` is the holder's tenant,
or empty for `"admin"`, so two tenants see unrelated labels for the same position.
`label_key` is the NVMe data key while NVMe is on (labels are stable across restarts),
else 32 random bytes made when the daemon starts. A label is not a block key or a
position key and cannot be matched to either. Rows carry no key, scope or scope tag,
and labels are never logged.

## Binary frames (minor 5)

A binary request frame is, little-endian:

| bytes | field |
|---|---|
| 1 | magic `0xB5` (a JSON line starts with `{`, so the first byte tells them apart) |
| 1 | op code |
| 4 | `id` (unsigned; echoed in the reply) |
| 4 | payload length in bytes, at most 8 MiB (a longer one closes the connection) |
| n | payload |

The reply is a JSON line: `{"id": <id>, "ok": true, ...}` or `{"id": <id>, "ok": false,
"error": "<code>: <message>"}`. An op code the daemon does not know is `unknown_op`; a
payload that is too short, too long for its counts, or has a bad field is `bad_request`.
Neither closes the connection. `lmw_kv/protocol.py` has the reference `pack_*` and
`unpack_*` functions.

### `lookup_many` (op code 1)
Payload: `u16` number of queries, then per query: `ns` (32 bytes), `u32` number of keys,
the keys (32 bytes each). A key count of `0xFFFFFFFF` means "the same keys as the query
before" and is followed by no keys (the first query cannot use it): an engine that asks
several namespaces about one prefix sends the prefix once.
Reply: `counts`, a list with one int per query: what `lookup` answers for it. Like
`lookup`, it takes no lock and reads no disk.

Minor 6 adds to the reply: `tiers`, one list per query of five ints `[ram_lead,
ram_blocks, nvme_blocks, ram_bytes, nvme_bytes]` for that query's stored prefix
(`counts[i]` blocks): `ram_lead` is the leading run of blocks held in RAM, `ram_blocks`
the blocks in RAM (a block on both tiers counts as RAM), `nvme_blocks` those only on NVMe,
and the bytes are the namespace's payload per block times the blocks. And `cost`, the
cost model: `{"ram": [a, b, fitted], "nvme": [a, b, fitted], "compute": [c, d, fitted]}`,
seconds = `a + b * tokens` to load that tier's tokens, or to prefill them; `fitted` is 1 once
the line has enough real samples and 0 while it is the built-in default (a reader may also
get a flagless `[a, b]` pair: a fitted line). A connector skips a load on an unfitted line
only when the load is tiny. A reader treats a missing,
short or malformed `tiers` as "tier unknown" and a missing `cost` as the built-in defaults.

### `begin_saves` (op code 2)
Payload: `u16` number of blocks, then per block: `ns`, `key`, `parent`, `pos` (32 bytes
each), `tenant`, `scope_tag` (16 bytes each), `depth` (`i32`; -1: not given), flags (`u8`:
1 `tenant` given, 2 `scope_tag` given, 4 `pos` given, 8 speculative (minor 12); a field not given is sent as zero
bytes and means what a missing field means in `begin_save`), the scope's length (`u8`)
and the scope (0 to 255 bytes).
Reply: `offsets`, a list with one entry per block, in order: what `begin_save` answers
for it (an object group to byte offset, or `null`). The blocks are begun in order under
one lock hold, so send a block after its parent: the parent check (`depth` above 0) sees
the blocks begun earlier in the same frame. In a staging namespace the whole frame waits
for room no longer than one `begin_save` would.

### `commit_saves` (op code 3) and `abort_saves` (op code 4)
Payload: `u16` number of blocks, then per block `ns` and `key` (32 bytes each).
Reply: `{}`. `commit_save` or `abort_save` for each, in one lock hold.

A step is: one `begin_saves`, write each granted block's payloads at its offsets, one
`commit_saves` for the blocks written (and one `abort_saves` for any granted block that
will not be written). The reference client sends at most 2048 blocks per frame and splits
a larger step.

## Eviction

Under `lru` (the default) the daemon evicts exactly as minor 0: the oldest evictable
RAM block, and on NVMe the oldest segment file that can go. Tenants and models are
only counted.

Under `fair`, a **RAM** victim is a whole position: every block that shares its
`model` and `pos`, all evicted in one step, and only when each of them can go (not
pinned by a load, not being saved or written, and either on NVMe already or with no
child). The daemon takes, in order: dead blocks (retired scope or a namespace with no
owner), idle blocks (unused longer than `idle_ram_s`), then the least recently used
position of whoever is most over their share, and only then the oldest position
overall. A taker that is itself over its share, when nobody over has a position that can
go, never gets the oldest position overall: its save is refused, and a load (a block
promoted from NVMe by `begin_load`) takes only the oldest position whose every block is
also on NVMe, so its owner moves to the slower tier and loses nothing. The loader is
charged for the block and is evicted first afterwards. Each tier is split between models by
weight, and each model's part between the tenants that hold blocks in it, by tenant
weight. A tenant at its `max_ram_pct` cap evicts its own oldest position first, or its
save is refused.

On **NVMe** the unit is a whole segment file, because only deleting a file frees disk.
Under `fair` the daemon reclaims the segment with the most dead bytes, then the most
idle bytes (unused longer than `idle_nvme_s`), then the most bytes of tenants over
their share, then the oldest. Every block in that segment leaves NVMe, together with
its position's members in other namespaces, and with any descendant left without a
parent. A tenant at its `max_nvme_pct` cap reclaims the segment where its share of the
live bytes is largest; if others hold more live bytes there than it does, its write
stays in RAM only. A namespace that has not registered since the
daemon started counts as dead only after 30 minutes, so a model that loads slowly keeps
its blocks.

## Connection loss

A connection owns the saves it began and the loads it began, but any connection may
commit, abort or end them by key or handle (the client library uses one connection per
thread).

For each connection the daemon tracks the saves begun and not committed or aborted,
and the loads begun with at least one slot and not ended. When the connection drops,
it aborts those saves and ends those loads. A crashed engine therefore leaks neither
slots nor pins. Committed blocks stay.

## Failing open

The daemon is an optimisation. A client must treat a missing socket, a connection
error, a reply that does not arrive within its deadline, and `ok: false` as "no
cache": lookups return 0, saves are dropped, the request proceeds as if the daemon
did not exist. Keep the deadline short (tens of milliseconds for `lookup` and
`begin_save`). The same holds for a daemon of an older minor than the adapter needs: no
cache, never an error and never a frame it cannot read. `begin_load` may read every key from NVMe, so give it a deadline that
grows with the number of keys (the reference client allows 2 s plus 50 ms per key, at
most 30 s). `register_ns` runs once per namespace when an engine starts; the
reference client gives it 30 s and, after a timeout or connection error (not after
`ok: false`), tries it once more, since registering is idempotent. Drop the
connection after any failure (a late reply cannot be matched
to a new request), and back off before reconnecting. The reference client is
`lmw_kv/client.py`.

## Example

```
-> {"op":"hello","id":1}
<- {"id":1,"ok":true,"protocol":1,"ram_path":"/dev/shm/lmw-kv.pool","ram_bytes":8589934592}
-> {"op":"begin_save","id":2,"ns":"<64 hex>","key":"<64 hex>","parent":"<64 hex>","scope":""}
<- {"id":2,"ok":true,"offsets":{"full":0,"gdn":8192}}
-> {"op":"commit_save","id":3,"ns":"<64 hex>","key":"<64 hex>"}
<- {"id":3,"ok":true}
```
