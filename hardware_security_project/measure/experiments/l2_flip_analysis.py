import sys, numpy as np, pandas as pd
d = sys.argv[1]
df = pd.read_parquet(f"{d}/samples.parquet")
times = {}
for ln in open(f"{d}/_tmp/times.txt"):
    f = ln.split(); s, r = int(f[0]), int(f[1])
    times.setdefault(s, []).append(np.array(f[2:], np.int64))
amb_t, rows = [], []
for s, r in df.iterrows():
    a = np.asarray(r.accesses); p1 = np.asarray(r.p_l1); p2 = np.asarray(r.p_l2); p3 = np.asarray(r.p_dram)
    T = np.stack(times[s])                      # [R, L]
    for t in range(len(a)):
        if p1[t] > 0.5: continue
        q = p2[t] / max(p2[t] + p3[t], 1e-9)
        if 0.25 < q < 0.75:
            amb_t.append(T[:, t])
            # L2 reuse distance: distinct lines among L1-miss accesses since this line's previous access
            prev = [u for u in range(t) if a[u] == a[t]]
            rd = len(set(a[u] for u in range(prev[-1] + 1, t) if p1[u] <= 0.5)) if prev else -1
            rows.append((s, t, int(r["pool"]), round(q, 2), rd))
print(f"ambiguous L2-vs-DRAM accesses: {len(rows)} of {int(sum((np.asarray(p) <= .5).sum() for p in df.p_l1))} L1 misses")
v = np.concatenate(amb_t)
print("their timings: <=58 (L1):", (v <= 58).mean().round(3), " 59-96 (L2):", ((v > 58) & (v <= 96)).mean().round(3),
      " 97-140:", ((v > 96) & (v <= 140)).mean().round(3), " >140:", (v > 140).mean().round(3))
print("timings within +-5 of the 96 cut:", (np.abs(v - 96) <= 5).mean().round(4))
rd = np.array([x[4] for x in rows]); pools = np.array([x[2] for x in rows])
print("L2 reuse distance of ambiguous accesses: ", {k: int((rd == k).sum()) for k in sorted(set(rd.tolist()))})
print("pool sizes of ambiguous accesses: ", {k: int((pools == k).sum()) for k in sorted(set(pools.tolist()))})
print("examples (stream, t, pool, P(L2|miss), L2 reuse dist):", rows[:8])
