#!/usr/bin/env python3
"""kv_sim_summary.py LOG...: one block per replayed run from kv_sim.py's log (the JSON objects it prints)."""
import json, sys
for path in sys.argv[1:]:
    s = open(path).read(); dec = json.JSONDecoder(); i = 0
    print("==", path)
    while True:
        j = s.find("{\n", i)
        if j < 0: break
        try: o, k = dec.raw_decode(s[j:])
        except Exception: break
        i = j + k
        r = o["returning"]
        print(f"{o['label']:5s} sim cached {o['cached_pct']:5.1f}% (d5 actual {o['actual_cached_pct']:5.1f}%) returning hit/lost {r['hit']}/{r['lost']} "
              f"match {o['match']} fill {o.get('nvme_fill')} wall {o['wall_s']}")
        print("      lost blocks by cause:", dict(list(o["lost_blocks_by_cause"].items())[:7]))
        print("      losses:", {k: int(v) for k, v in o["losses"].items()}, "parent_refused", o["parent_refused"])
        print("      reclaim:", {k: int(v) for k, v in o["reclaim"].items() if "sum" not in k}, o["reclaims_by_role_reason"])
        print("      live on NVMe (rank 0):", o.get("live"))
        t = o["tally"]
        print("      tally:", {k: v for k, v in list(t.items())[:14]})
