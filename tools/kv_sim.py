#!/usr/bin/env python3
"""tools/kv_sim.py: offline replay of recorded office-bench runs against the REAL lmw_kv Store.

The real ``Store`` class (from --src, a checkout of the repo) is driven the way the vLLM
connector drives it (same match code: connector_logic.matched_blocks; same save plan:
attention blocks of every whole prompt block, window anchors at the prompt's end; loads
through begin_load/end_load), on a recorded workload (runs/<label>/{trace.json,<label>.jsonl}),
with every byte quantity scaled down 128x (512 KiB record -> 4 KiB) so the slot count
(24,576), records per segment (127; 63 for the 1 MiB w4 records) and NVMe capacity in
records (~477k) match d5.

What is modelled / not:
  + 48 namespaces: 1 full-attention + 6 window(4 tok) + 5 window(1024 tok) groups x 4 ranks
  + keys chained from the prompt text (so shared prefixes and same-seed replays collide
    exactly as on d5: the trace scripts the assistant turns, so prompts are deterministic)
  + recorded send / first-token times; prefill saves interleaved between concurrent requests
  + a GPU prefix cache (LRU over blocks, 315,645 tokens)
  + daemon restart between runs (--restart-before LABEL): RAM empty, NVMe kept
  - real time (the writer always keeps up; no begin_saves timeouts unless --save-fail-p)
  - other tenants

Instrumentation (monkeypatched, read only): why each block lost its NVMe copy while in RAM,
why each block left the store, and, for every returning turn that misses, which loss
caused it.

A dev tool, not part of the product: it needs recorded runs (not in this repository) and is
not run by CI. ``tests/unit/lmw_kv/test_reclaim_replay.py`` is the small, fast regression
test of the same claims on a synthetic workload.

usage: tools/kv_sim.py --src REPO/lmw_kv --runs-dir RUNS --seq A,B,C,D
                [--restart-before D] [--out out.json]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--runs-dir", required=True)
ap.add_argument("--seq", required=True, help="comma list of run labels, replayed in order")
ap.add_argument("--restart-before", default="", help="comma list of labels: restart daemon first")
ap.add_argument("--scale-nvme", type=float, default=1.0, help="multiply NVMe capacity")
ap.add_argument("--pay", type=int, default=4096, help="bytes of a scaled attention record's payload")
ap.add_argument("--tenants", type=int, default=1, help="tenants holding NVMe bytes (d5: 5); the others are small, so the benchmark's is over its share")
ap.add_argument("--chunk", type=int, default=32, help="blocks saved per prefill step")
ap.add_argument("--save-fail-p", type=float, default=0.0, help="P(a prefill step's saves are dropped)")
ap.add_argument("--out", default="")
ap.add_argument("--trace-session", default="", help="label:session to print a per-turn story for")
ap.add_argument("--quiet", action="store_true")
A = ap.parse_args()

sys.path.insert(0, A.src)
from lmw_kv import store as S  # noqa: E402
from lmw_kv import connector_logic as CL  # noqa: E402
from lmw_kv.fair import Policy  # noqa: E402
from lmw_kv.keys import Namespace  # noqa: E402

# the simulated pool is ~100 MB: never refuse it for the host's free memory (a busy host
# made a simulated daemon restart fail)
S.Store._fit_budget = staticmethod(lambda cfg: (cfg.ram_bytes, None))
# ---- scale ----------------------------------------------------------------------
BS = 64
REAL_REC = 524_288 + 75  # d5 manifests: attention and w1024 records hold 512 KiB, w4 records 1 MiB
PAY_ATT = A.pay
PAY_W4 = 2 * A.pay
SLOT_BYTES = max(4096, -(-PAY_W4 // 4096) * 4096)
SLOTS = 24_576
GPU_BLOCKS = 315_645 // BS
rec_att = S.record_size("g11." + "A" * 8, PAY_ATT)
S.SEGMENT_BYTES = int(67_108_864 / REAL_REC * rec_att)
NVME_CAP = int(250e9 / REAL_REC * rec_att * A.scale_nvme)
RANKS = 4
TENANT = b"T" * 16
MODEL = b"M" * 16

# The store's clock. It starts at the real time and runs ahead of it (a replayed run takes
# minutes): segment files and manifest rows carry real wall times, which a restarted store
# reads back as ages, so a clock started at an arbitrary number made everything written
# before a simulated restart look newer than everything written after it.
NOW = [time.time()]
GROUPS = []
for gid in range(12):
    if gid < 6:
        GROUPS.append(CL.GroupDesc(gid, "W" * 20, 1, 786432, False, window=True, window_tokens=4))
    elif gid < 11:
        GROUPS.append(CL.GroupDesc(gid, "W" * 20, 1, 786432, False, window=True, window_tokens=1024))
    else:
        # d5 segment files: a 1024-window record is 11 bytes longer than an attention record
        GROUPS.append(CL.GroupDesc(gid, "A" * 8, 1, 786432, False))


def role(g):
    return "attn" if g.window_tokens == 0 else ("w4" if g.window_tokens == 4 else "w1024")


class Sim:
    def __init__(self, workdir: Path):
        self.dir = workdir
        self.store = None
        self.ns = {}  # (gid, rank) -> ns_id
        self.ns_role = {}  # ns_id -> role
        self.death = {}  # ik -> (t, cause)
        self.nd_cause = {}  # ik -> cause of durable=False while in RAM
        self.ctx = None  # current reclaim context
        self.tally = collections.Counter()
        self.reclaims = []
        self.open()

    # -- lifecycle
    def open(self):
        cfg = S.StoreConfig(
            ram_path=self.dir / "pool", ram_bytes=SLOTS * SLOT_BYTES, nvme_dir=self.dir / "nvme",
            nvme_cap_bytes=NVME_CAP, clock=lambda: NOW[0],
        )
        (self.dir / "nvme").mkdir(exist_ok=True)
        st = S.Store(cfg)
        if hasattr(st, "enable_nvme") and not st._nvme_enabled:
            st.enable_nvme()
        st.set_policy(Policy(mode="fair"))
        self.store = st
        self.instrument(st)
        for g in GROUPS:
            for r in range(RANKS):
                ns = Namespace("sim/model", "a" * 40, "b" * 40, "bf16", BS, "LBNHC", (f"{g.name}@{r}",), 4, 1, "vllm", 1)
                size = PAY_W4 if g.window_tokens == 4 else PAY_ATT
                nid = st.register_namespace(ns, {g.name: size}, owner="sim", model=MODEL, role="attention", rank=r)
                self.ns[(g.gid, r)] = nid
                self.ns_role[nid] = role(g)
        assert st._pool is not None, st._pool_error
        assert st._nvme_enabled, st._nvme_error

    def restart(self):
        self.store.flush()
        self.store.close()
        self.nd_cause.clear()
        self.open()

    # -- instrumentation
    def instrument(self, st):
        sim = self
        o_apply, o_peers, o_drop, o_remove, o_note = (
            st._apply_reclaim, st._drop_position_peers, st._drop_nvme, st._remove, st._note_evicted,
        )

        def apply_reclaim(ns_id, seg, plan):
            own = set(st._seg_bytes.get((ns_id, seg), ()))
            score = st._segment_score(ns_id, seg)
            made = st._segs.get((ns_id, seg), (0.0, 0.0))
            use = st._seg_use.get((ns_id, seg))
            reason = "dead" if score[0] else "idle" if score[1] else "over" if score[2] else "oldest"
            rec = dict(t=NOW[0], role=sim.ns_role.get(ns_id, "?"), reason=reason, own=len(own),
                       nv=len(plan[0]), ram=len(plan[1]), age=NOW[0] - made[0], size=made[1],
                       use_age=(NOW[0] - use[1]) if use else None, kept_ram=0, peers=0, peers_kept_ram=0)
            sim.ctx = ("reclaim", own, rec)
            try:
                return o_apply(ns_id, seg, plan)
            finally:
                sim.ctx = None
                sim.reclaims.append(rec)
                sim.last_rec = rec

        def drop_peers(ns_id, recs):
            rec = getattr(sim, "last_rec", None)
            sim.ctx = ("peer", None, rec)
            try:
                return o_peers(ns_id, recs)
            finally:
                sim.ctx = None

        def drop_nvme(ns_id, key):
            ik = (ns_id, key)
            had = ik in st._nv
            out = o_drop(ns_id, key)
            if had:
                kind = sim.ctx[0] if sim.ctx else "other"
                if kind == "reclaim":
                    cause = "seg_own" if key in sim.ctx[1] else "seg_cascade"
                else:
                    cause = kind
                b = st._ram.get(ik)
                r = sim.ns_role.get(ns_id, "?")
                if b is not None and b.state == S._VALID:
                    sim.nd_cause[ik] = cause
                    sim.tally[f"nvme_copy_dropped_ram_kept:{cause}:{r}"] += 1
                    if sim.ctx and sim.ctx[2] is not None:
                        sim.ctx[2]["kept_ram" if kind == "reclaim" else "peers_kept_ram"] += 1
                else:
                    sim.death[ik] = (NOW[0], cause)
                    sim.tally[f"gone:{cause}:{r}"] += 1
                if kind == "peer" and sim.ctx[2] is not None:
                    sim.ctx[2]["peers"] += 1
            return out

        def remove(ik, b):
            gone = b.state == S._VALID and ik not in st._nv
            if gone:
                r = sim.ns_role.get(ik[0], "?")
                if sim.ctx and sim.ctx[0] == "reclaim":
                    cause = "seg_cascade_ram"
                else:
                    cause = "ram_evict_after:" + sim.nd_cause.get(ik, "never_durable")
                sim.death[ik] = (NOW[0], cause)
                sim.tally[f"gone:{cause}:{r}"] += 1
            sim.nd_cause.pop(ik, None)
            return o_remove(ik, b)

        def note_evicted(ik, b):
            if not (b.durable or b.staging or not st._nvme_on(ik[0])):
                kind = "from_late" if b.late else "write_skipped" if b.write_skipped else "other"
                sim.tally[f"evicted_not_durable_{kind}:{sim.nd_cause.get(ik, 'never_durable')}:{sim.ns_role.get(ik[0], '?')}"] += 1
            return o_note(ik, b)

        st._apply_reclaim, st._drop_position_peers, st._drop_nvme = apply_reclaim, drop_peers, drop_nvme
        st._remove, st._note_evicted = remove, note_evicted

    # -- connector-like operations
    def lookup_many(self, queries):
        return self.store.lookup_many(queries)

    def match(self, keys):
        """(matched blocks n, attention blocks attn_n)."""
        attn = [self.ns[(g.gid, r)] for g in GROUPS if g.window_tokens == 0 for r in range(RANKS)]
        wins = [(self.ns[(g.gid, r)], g) for g in GROUPS if g.window_tokens > 0 for r in range(RANKS)]
        info = {}
        n = CL.matched_blocks(None, attn, [], keys, CL.STATE_PROBES, wins, BS, lookup_many=self.lookup_many, info=info)
        return n, info.get("attn_n", 0)

    def load(self, keys, start, end, tag):
        """Pin + release blocks [start,end) as after_alloc would; True if complete."""
        ok = True
        handles = []
        for g in GROUPS:
            if g.window_tokens > 0:
                pos = [p for p in CL.window_positions(g, end, BS) if p >= start]
            else:
                pos = list(range(start, end))
            if not pos:
                continue
            ks = [keys[p] for p in pos]
            for r in range(RANKS):
                h = self.store.begin_load(self.ns[(g.gid, r)], ks, tenant=TENANT, tag=tag)
                handles.append(h)
                if len(h.slots) < len(ks):
                    ok = False
        for h in handles:
            self.store.end_load(h.id, used=ok)
        return ok

    def save(self, keys, root, lo, hi, at_end):
        """One prefill step: attention blocks [lo,hi) and, at the prompt's end, the anchors."""
        blocks = []
        for g in GROUPS:
            if g.window_tokens > 0:
                pos = list(CL.window_positions(g, hi, BS)) if at_end else []
                depth = None
            else:
                pos = list(range(lo, hi))
                depth = True
            for bi in pos:
                for r in range(RANKS):
                    blocks.append(dict(ns=self.ns[(g.gid, r)], key=keys[bi], parent=keys[bi - 1] if bi > 0 else root,
                                       scope=b"", tenant=TENANT, scope_tag=b"", depth=(bi if depth else None)))
        if not blocks:
            return 0
        got = self.store.begin_saves(blocks)
        pairs = [(b["ns"], b["key"]) for b, o in zip(blocks, got) if o is not None]
        self.tally["save_offered"] += len(blocks)
        self.tally["save_begun"] += len(pairs)
        if pairs:
            self.store.commit_saves(pairs)
        return len(pairs)

    def live_counts(self):
        """NVMe blocks of rank 0 by role, and attention chain ends with a w4 anchor on them."""
        st = self.store
        a_ns, w_ns, x_ns = self.ns[(11, 0)], self.ns[(0, 0)], self.ns[(6, 0)]
        with st._cond:
            att = {k[1]: r.parent for k, r in st._nv.items() if k[0] == a_ns}
            w4 = {k[1] for k in st._nv if k[0] == w_ns}
            w16 = sum(1 for k in st._nv if k[0] == x_ns)
        parents = set(att.values())
        ends = [k for k in att if k not in parents]
        return dict(attn=len(att), w1024=w16, w4=len(w4), chain_ends=len(ends), chain_ends_with_w4=sum(1 for k in ends if k in w4))

    def present(self, gid, key):
        st = self.store
        for r in range(RANKS):
            ik = (self.ns[(gid, r)], key)
            b = st._ram.get(ik)
            if not ((b is not None and b.state == S._VALID) or ik in st._nv):
                return False, ik
        return True, None


def keychain(text: str, n_blocks: int, cpb: float):
    h = hashlib.sha256()
    out = []
    data = text.encode()
    step = cpb
    for i in range(n_blocks):
        a, b = int(i * step), int((i + 1) * step)
        chunk = data[a:b]
        if len(chunk) < (b - a):
            chunk = chunk + bytes(str(i), "ascii")  # past the text: still deterministic
        h.update(chunk)
        out.append(h.copy().digest())
    return out


def load_run(runs_dir: Path, label: str, salt: str = ""):
    tr = json.load(open(runs_dir / label / "trace.json"))
    rows = [json.loads(line) for line in open(runs_dir / label / f"{label}.jsonl")]
    sess = {s["id"]: s for s in tr["sessions"]}
    reqs = []
    tot_c = tot_t = 0
    for r in rows:
        if r.get("status") != 200 or not r.get("prompt_tokens"):
            continue
        s = sess[r["session"]]
        k = r["turn"]
        parts = [salt, s["system"]]
        for x in s["turns"][:k]:
            parts += ["\x01u", x["user"], "\x01a", x["asst"] or "Done."]
        parts += ["\x01u", s["turns"][k]["user"]]
        text = "".join(parts)
        tot_c += len(text.encode())
        tot_t += r["prompt_tokens"]
        reqs.append(dict(r, text=text))
    cpb = tot_c / tot_t * BS  # bytes of prompt text per 64-token block (one constant per run)
    for q in reqs:
        # whole blocks of the prompt text (one bytes-per-block constant per run, so a turn's
        # chain is exactly a prefix of the next turn's, as with real token ids)
        nb = int(len(q["text"].encode()) / cpb)
        q["keys"] = keychain(q["text"], nb, cpb)
        q["root"] = hashlib.sha256(b"root").digest()
        del q["text"]
    return reqs


def main():
    runs_dir = Path(A.runs_dir)
    seq = A.seq.split(",")
    restart_before = set(filter(None, A.restart_before.split(",")))
    work = Path(tempfile.mkdtemp(prefix="kvsim-", dir=os.environ.get("KVSIM_TMP")))
    sim = Sim(work)
    for t in range(1, A.tenants):
        other = bytes([0xE0 + t]) * 16
        ks = keychain(f"tenant-{t}", 2000, 64.0)
        blocks = []
        for bi, k in enumerate(ks):
            for r in range(RANKS):
                blocks.append(dict(ns=sim.ns[(11, r)], key=k, parent=ks[bi - 1] if bi else b"\x00" * 32, scope=b"",
                                   tenant=other, scope_tag=b"", depth=bi))
        for i in range(0, len(blocks), 512):
            got = sim.store.begin_saves(blocks[i:i + 512])
            sim.store.commit_saves([(b["ns"], b["key"]) for b, o in zip(blocks[i:i + 512], got) if o is not None])
            sim.store._queue.join()
    rng = random.Random(1)
    gpu = collections.OrderedDict()  # block key -> None, LRU
    summary = {}
    t_wall = time.time()
    tsess = A.trace_session.split(":") if A.trace_session else None
    try:
        for label in seq:
            if label in restart_before:
                sim.restart()
                gpu.clear()
                if not A.quiet:
                    print(f"-- daemon restart before {label}", flush=True)
            salt = ""
            real_label = label
            if label.startswith("pre:"):
                real_label = label[4:]
                salt = label
            reqs = load_run(runs_dir, real_label, salt)
            sim.death.clear()  # a miss is explained by what left the store during its own run
            base = NOW[0] + 600.0  # runs are 10 simulated minutes apart
            ev = []  # (time, order, kind, req index, payload)
            for i, q in enumerate(reqs):
                t0 = q["sent_rel"]
                t1 = q["first_rel"] if q.get("first_rel") else q["end_rel"]
                ev.append((t0, 0, "start", i, None))
                ev.append((t1, 2, "end", i, None))
            ev.sort(key=lambda e: (e[0], e[1], e[3]))
            pend = []  # dynamically generated save events
            import heapq
            heap = [(e[0], e[1], n, e[2], e[3], e[4]) for n, e in enumerate(ev)]
            heapq.heapify(heap)
            ctr = len(heap)
            state = {}
            prev_full = {}  # session -> (blocks of its last prompt, keys)
            res = collections.Counter()
            causes = collections.Counter()
            st0 = dict(sim.store._losses), dict(sim.store._reclaim_stats), sim.store._parent_refused
            tally0 = collections.Counter(sim.tally)
            nrec0 = len(sim.reclaims)
            per_req = []
            while heap:
                t, _, _, kind, i, payload = heapq.heappop(heap)
                NOW[0] = base + t
                q = reqs[i]
                keys = q["keys"]
                nb = len(keys)
                if kind == "start":
                    gpu_hit = 0
                    for k in keys:
                        if k in gpu:
                            gpu_hit += 1
                        else:
                            break
                    n, attn_n = sim.match(keys)
                    load_ok = None
                    cached = gpu_hit
                    if n > gpu_hit:
                        load_ok = sim.load(keys, gpu_hit, n, f"{label}-{i}")
                        cached = n if load_ok else 0  # a failed load recomputes everything
                    # why did a returning turn miss?
                    ses = q["session"]
                    why = ""
                    if q["turn"] > 0 and ses in prev_full:
                        pf = prev_full[ses]
                        exp = pf
                        res["exp_blocks"] += exp
                        res["got_blocks"] += min(cached, exp)
                        res["got_store_blocks"] += max(0, min(cached, exp) - min(gpu_hit, exp))
                        if cached < exp - 16:
                            why = sim_why(sim, keys, exp, n, attn_n, load_ok)
                            causes[why] += exp - cached
                            res["lost_turns"] += 1
                        else:
                            res["hit_turns"] += 1
                    res["prompt_blocks"] += nb
                    res["cached_blocks"] += cached
                    res["actual_cached_tokens"] += q.get("cached_tokens") or 0
                    res["prompt_tokens"] += q["prompt_tokens"]
                    res["match_ok" if n > 0 else ("anchor_zero" if attn_n > 0 else "n_zero")] += 1
                    if load_ok is False:
                        res["load_failed"] += 1
                    per_req.append(dict(t=round(t, 1), session=ses, turn=q["turn"], nb=nb, gpu=gpu_hit, n=n, attn_n=attn_n,
                                        cached=cached, actual=(q.get("cached_tokens") or 0) // BS, why=why))
                    if tsess and tsess[0] == label and tsess[1] == ses:
                        print(f"   [{label} {ses} turn {q['turn']}] t={t:.0f}s blocks={nb} gpu={gpu_hit} attn_n={attn_n} "
                              f"match={n} load_ok={load_ok} cached={cached} actual={(q.get('cached_tokens') or 0)//BS} {why}")
                    # the saves: everything not matched, spread over the prefill
                    saved_upto = n  # as SchedulerLogic.match: all of the matched prefix is stored
                    lo = saved_upto
                    t1 = q["first_rel"] if q.get("first_rel") else q["end_rel"]
                    steps = list(range(lo, nb, A.chunk)) or [nb]
                    for si, a in enumerate(steps):
                        b = min(a + A.chunk, nb)
                        ts = t + (t1 - t) * (si + 1) / len(steps)
                        ctr += 1
                        heapq.heappush(heap, (ts, 1, ctr, "save", i, (a, b, b >= nb)))
                    state[i] = dict(cached=cached)
                elif kind == "save":
                    a, b, at_end = payload
                    if A.save_fail_p and rng.random() < A.save_fail_p:
                        sim.tally["save_step_dropped"] += 1
                    else:
                        sim.save(keys, q["root"], a, b, at_end)
                        sim.store._queue.join()  # every write landed (the journal thread drains on its own)
                elif kind == "end":
                    for k in keys:
                        gpu[k] = None
                        gpu.move_to_end(k)
                    while len(gpu) > GPU_BLOCKS:
                        gpu.popitem(last=False)
                    prev_full[q["session"]] = nb
            sim.store.flush()
            sat = {k: sim.store._losses[k] - st0[0].get(k, 0) for k in sim.store._losses}
            rc = {k: v - st0[1].get(k, 0) for k, v in sim.store._reclaim_stats.items() if not k.endswith("_max")}
            tl = sim.tally - tally0
            recs = sim.reclaims[nrec0:]
            byrole = collections.Counter((r["role"], r["reason"]) for r in recs)
            out = dict(
                label=label,
                cached_pct=round(100 * res["cached_blocks"] / max(res["prompt_blocks"], 1), 1),
                actual_cached_pct=round(100 * res["actual_cached_tokens"] / max(res["prompt_tokens"], 1), 1),
                returning=dict(hit=res["hit_turns"], lost=res["lost_turns"],
                               expectable_blocks=res["exp_blocks"], got_blocks=res["got_blocks"]),
                match=dict(ok=res["match_ok"], anchor_zero=res["anchor_zero"], n_zero=res["n_zero"], load_failed=res["load_failed"]),
                lost_blocks_by_cause=dict(causes.most_common()),
                losses={k: v for k, v in sat.items() if v}, parent_refused=sim.store._parent_refused - st0[2],
                reclaim=rc, reclaims_by_role_reason={f"{a}/{b}": n for (a, b), n in sorted(byrole.items())},
                tally=dict(sorted(tl.items(), key=lambda kv: -kv[1])),
                live=sim.live_counts(),
                nvme_fill=round(sim.store._nvme_used / NVME_CAP, 3), blocks_nvme=len(sim.store._nv), blocks_ram=len(sim.store._ram),
                wall_s=round(time.time() - t_wall, 1),
            )
            summary[label] = out
            summary[label + ":requests"] = per_req
            if not A.quiet:
                print(json.dumps(out, indent=1), flush=True)
            else:
                print(label, "sim cached %", out["cached_pct"], "actual", out["actual_cached_pct"], "returning", out["returning"],
                      "match", out["match"], flush=True)
        if A.out:
            summary["reclaims"] = sim.reclaims
            json.dump(summary, open(A.out, "w"))
    finally:
        try:
            sim.store.close()
        except Exception as exc:  # noqa: BLE001
            print("close:", exc)
        shutil.rmtree(work, ignore_errors=True)


def sim_why(sim, keys, exp, n, attn_n, load_ok):
    """Classify one returning-turn miss: which blocks are missing at the previous prompt's
    end (block exp-1 holds its anchors) and how the first missing one left the store."""
    if load_ok is False:
        return "load_incomplete"
    exp = min(exp, len(keys))
    # attention chain
    for bi in range(exp):
        ok, ik = sim.present(11, keys[bi])
        if not ok:
            d = sim.death.get(ik)
            return f"attn_missing@{'head' if bi < 4 else 'mid' if bi < exp - 16 else 'tail'}:" + (d[1] if d else "never_saved")
    # anchors at exp-1
    for g in GROUPS:
        if g.window_tokens == 0:
            continue
        for p in CL.window_positions(g, exp, BS):
            ok, ik = sim.present(g.gid, keys[p])
            if not ok:
                d = sim.death.get(ik)
                return f"anchor_missing:{role(g)}:" + (d[1] if d else "never_saved")
    return f"other(n={n},attn_n={attn_n},exp={exp})"


if __name__ == "__main__":
    main()
