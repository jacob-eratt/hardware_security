import sys
import numpy as np
t = np.concatenate([np.array(ln.split()[2:], dtype=np.int64) for ln in open(sys.argv[1])])
c1, c2 = int(sys.argv[2]), int(sys.argv[3])
print(f"all in-stream timings: {t.size:,}")
print(f"  L1   (<= {c1}): {(t <= c1).mean():.4f}")
print(f"  L2   ({c1+1}-{c2}): {((t > c1) & (t <= c2)).mean():.4f}")
print(f"  DRAM (> {c2}): {(t > c2).mean():.4f}")
for c in (c1, c2):
    print(f"  within +-3 ticks of cut {c}: {(np.abs(t - c) <= 3).mean():.5f}")
h, e = np.histogram(t, bins=np.arange(40, 262, 2))
print("histogram, 2-tick buckets holding > 0.05% of samples:")
for n_, lo in zip(h, e[:-1]):
    if n_ > t.size * 0.0005:
        print(f"  {lo:3d}-{lo+1:3d}: {n_:8d} " + "#" * int(60 * n_ / h.max()))
print(f"  >= 260: {(t >= 260).sum()}")
