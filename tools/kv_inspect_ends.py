#!/usr/bin/env python3
"""kv_inspect_ends.py DIR: for every stored attention chain end, what is left of its anchors?
The signature of a peer drop after a w4 segment reclaim is: the attention chain ends one
block short of a prompt end, and the 1024-token window (16 blocks) under it has its last
block missing (15 left) with no w4 block."""
import sqlite3, sys, collections, datetime
D = sys.argv[1]
def rows(n):
    return sqlite3.connect(f"file:{D}/{n}/manifest.db?mode=ro", uri=True).execute("select key,parent,seg,last_used from blocks").fetchall()
A = {r[0]: r for r in rows("attn0")}; W16 = {r[0]: r for r in rows("w1024")}; W4 = {r[0]: r for r in rows("w4")}
kids = collections.Counter(r[1] for r in A.values())
sig = collections.Counter(); ex = {}
for k, r in A.items():
    if kids[k]: continue
    # w1024 run length ending at k (walking attention parents)
    run = 0; cur = k
    while cur in W16 and run < 40:
        run += 1; cur = A[cur][1] if cur in A else None
    # nearest w1024 block above the end, within 32 blocks
    gap = None; cur = k
    for d in range(64):
        if cur in W16: gap = d; break
        if cur not in A: break
        cur = A[cur][1]
    day = datetime.datetime.fromtimestamp(r[3], datetime.timezone.utc).strftime("%m-%d")
    s = ("w4 present" if k in W4 else "w4 MISSING") + f", w1024 run at end={run if run < 16 else '16+'}" + ("" if run else f", nearest w1024 block {gap} above" if gap is not None else ", no w1024 within 64")
    sig[s] += 1; ex.setdefault(s, (k.hex()[:12], day))
for s, n in sig.most_common(): print(f"{n:4d}  {s}   e.g. {ex[s]}")
