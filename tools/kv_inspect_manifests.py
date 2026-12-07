#!/usr/bin/env python3
"""kv_inspect_manifests.py DIR: store-state inspector over copied manifest.db files
(DIR/attn0, DIR/w1024, DIR/w4: one full-attention, one 1024-token-window and one 4-token-window
namespace of the same TP rank). Read only. Answers: how many stored attention chains still
have a usable anchor (window snapshots) near their end?"""
import sqlite3, sys, collections, datetime
D = sys.argv[1]
def rows(n):
    c = sqlite3.connect(f"file:{D}/{n}/manifest.db?mode=ro", uri=True)
    return c.execute("select key,parent,seg,nbytes,last_used from blocks").fetchall()
att, w16, w4 = rows("attn0"), rows("w1024"), rows("w4")
ts = lambda t: datetime.datetime.utcfromtimestamp(t).strftime("%m-%d %H:%M")
print(f"blocks on NVMe: attention {len(att)}, w1024 {len(w16)}, w4 {len(w4)};  mean record bytes: "
      f"{sum(r[3] for r in att)//len(att)}, {sum(r[3] for r in w16)//max(len(w16),1)}, {sum(r[3] for r in w4)//max(len(w4),1)}")
A = {r[0]: r for r in att}; W16 = {r[0]: r for r in w16}; W4 = {r[0]: r for r in w4}
kids = collections.Counter(r[1] for r in att)
orphans = [r for r in att if r[1] not in A]
roots = len(set(r[1] for r in orphans))
leaves = [r for r in att if kids[r[0]] == 0]
print(f"attention forest: {roots} roots, {len(leaves)} chain ends (leaves), {sum(1 for k,n in kids.items() if n>1)} branch points")
def depth_anchor(k):
    """complete anchor at block k: w4 has k, w1024 has k and its 15 ancestors (or up to chain start)."""
    if k not in W4: return False
    cur = k
    for _ in range(16):
        if cur not in W16: return False
        p = A.get(cur)
        if p is None: break
        cur = p[1]
        if cur not in A: break
    return True
full = [k for k in W4 if depth_anchor(k)]
print(f"w4 anchors {len(W4)}: with attention block present {sum(1 for k in W4 if k in A)}, complete (w1024 window whole) {len(full)}")
print(f"w1024 blocks {len(W16)}: with attention block present {sum(1 for k in W16 if k in A)}; "
      f"window-end blocks (no w1024 child) {sum(1 for k in W16 if not any(1 for _ in [0] if False))}")
w16kids = collections.Counter(r[1] for r in w16)
ends = [r for r in w16 if w16kids[r[0]] == 0]
print(f"w1024 window ends {len(ends)}: of them with a w4 anchor at the same block {sum(1 for r in ends if r[0] in W4)}")
# for every attention chain end: is there a complete anchor within 16 blocks above it?
ok = far = 0; lost_tokens = 0; byday = collections.Counter()
fullset = set(full)
for r in leaves:
    cur = r[0]; found = False; depth = 0
    for _ in range(16):
        if cur in fullset: found = True; break
        p = A.get(cur)
        if p is None: break
        cur = p[1]
    # chain length
    n = 0; cur = r[0]
    while cur in A and n < 5000:
        n += 1; cur = A[cur][1]
    day = ts(r[4])[:8]
    byday[(day, found)] += 1
    if found: ok += 1
    else: far += 1; lost_tokens += n * 64
print(f"attention chain ends with a complete anchor within 16 blocks: {ok}; without: {far} "
      f"(their chains hold {lost_tokens/1e6:.1f}M tokens of attention that no lookup can use at the end)")
print("chain ends by last-use time (day hour, has anchor):")
for (d, f), n in sorted(byday.items()): print(f"   {d}  anchor={'yes' if f else 'no '}  {n}")
print("w4 anchors by segment and last use:")
for seg, n, a, b in sqlite3.connect(f"file:{D}/w4/manifest.db?mode=ro", uri=True).execute("select seg,count(*),min(last_used),max(last_used) from blocks group by seg"):
    print(f"   seg {seg}: {n} anchors, last used {ts(a)} .. {ts(b)}")
print("w1024 blocks by segment:")
for seg, n, a, b in sqlite3.connect(f"file:{D}/w1024/manifest.db?mode=ro", uri=True).execute("select seg,count(*),min(last_used),max(last_used) from blocks group by seg"):
    print(f"   seg {seg}: {n} blocks, last used {ts(a)} .. {ts(b)}")
segs = collections.Counter(r[2] for r in att)
print(f"attention segments holding live records: {len(segs)}; live records per segment histogram (of ~112):",
      sorted(collections.Counter(min(n // 20 * 20, 100) for n in segs.values()).items()))
