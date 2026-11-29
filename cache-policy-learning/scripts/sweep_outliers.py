"""Look closer at the sets that deviate from the typical set in a sweep: in which probe,
and in which direction (extra misses = something else using the set; extra hits = a
policy that keeps more)."""
import json
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, "scripts")
from analyze_set_sweep import labels  # noqa: E402

recs = [json.loads(l) for l in open(sys.argv[1])]
ok = {r["set"]: r for r in recs if r["ok"]}
R = next(iter(ok.values()))["R"]; names = next(iter(ok.values()))["streams"]
sets = sorted(ok)
LA = {s: labels(ok[s]["counts"][0], R) for s in sets}
LB = {s: labels(ok[s]["counts"][1], R) for s in sets}
flatA = np.stack([np.concatenate(LA[s]) for s in sets])
mode = np.array([Counter(c).most_common(1)[0][0] for c in flatA.T])
bounds = np.cumsum([0] + [len(x) for x in LA[sets[0]]])


def cyc_share(L):
    seg = L[names.index("cyc18x4")][18:72]
    m = seg != 0
    return float((seg[m] == 1).mean())


rows = []
for i, s in enumerate(sets):
    a = flatA[i]
    m = (a != 0) & (mode != 0)
    extra_miss = int(((a == 2) & (mode == 1) & m).sum())
    extra_hit = int(((a == 1) & (mode == 2) & m).sum())
    per_stream = [int(((a[bounds[j]:bounds[j + 1]] != mode[bounds[j]:bounds[j + 1]]) & m[bounds[j]:bounds[j + 1]]).sum())
                  for j in range(len(names))]
    rows.append((s, extra_miss, extra_hit, per_stream, cyc_share(LA[s]), cyc_share(LB[s])))

typ_cyc = np.median([r[4] for r in rows])
print(f"typical set: 18-line-cycle L2 hit share {typ_cyc:.3f}; probes: {names}")
print("sets with >= 10 deviating labels, or an unusual 18-line-cycle share:")
for s, em, eh, ps, c1, c2 in rows:
    if em + eh >= 10 or abs(c1 - typ_cyc) > 0.04:
        print(f"  set {s:4d}  extra misses {em:3d}  extra hits {eh:3d}  per probe {ps}  cycle share {c1:.3f}/{c2:.3f}")
tot_m = sum(r[1] for r in rows); tot_h = sum(r[2] for r in rows)
print(f"\nall sets: extra misses {tot_m}, extra hits {tot_h}")
