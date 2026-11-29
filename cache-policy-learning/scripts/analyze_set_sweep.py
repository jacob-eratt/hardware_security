"""Analyse a per-set L2 sweep (sweep_sets.py output): do some sets behave differently?

Per set and condition, each probe access gets a majority label (L1 / L2 / DRAM). For the
accesses that missed L1 we compare L2-vs-DRAM labels:
  noise      -- labels that differ between the set's two runs of the SAME condition
  deviation  -- labels that differ from the most common label at that position across
                all sets (the "typical set")
A set is an outlier if its deviation is far above what its own noise can explain.
Also per set: L2 hit share in cycles 2-4 of the 18-line cyclic probe (an LRU-like set
gets ~0 there; a thrash-resistant one keeps some lines), and in the re-access phase of
the reuse/scan probe.

    python scripts/analyze_set_sweep.py sweep_none.jsonl [--cond-a 0 --cond-b 1]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np


def labels(lines, R):
    """lines: per stream 'nL1,nHit ...' -> concatenated tier labels (0 L1, 1 L2, 2 DRAM)."""
    out = []
    for ln in lines:
        l1, hit = np.array([list(map(int, t.split(","))) for t in ln.split()]).T
        out.append(np.where(l1 > R / 2, 0, np.where(hit - l1 > R - hit, 1, 2)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep")
    ap.add_argument("--cond-a", type=int, default=0)
    ap.add_argument("--cond-b", type=int, default=1)
    a = ap.parse_args(argv)
    recs = [json.loads(l) for l in open(a.sweep)]
    ok = [r for r in recs if r["ok"]]
    bad = [r for r in recs if not r["ok"]]
    print(f"sets measured: {len(ok)} ok, {len(bad)} failed self-test after retries: {[r['set'] for r in bad][:40]}")
    retried = [r["set"] for r in ok if r["attempts"] > 1]
    print(f"sets that needed a retry: {len(retried)} {retried[:40]}")
    R = ok[0]["R"]; names = ok[0]["streams"]
    A = {r["set"]: labels(r["counts"][a.cond_a], R) for r in ok}
    B = {r["set"]: labels(r["counts"][a.cond_b], R) for r in ok}
    sets = sorted(A)
    LA = np.stack([np.concatenate(A[s]) for s in sets])          # [n_sets, n_access]
    LB = np.stack([np.concatenate(B[s]) for s in sets])
    miss = (LA != 0) & (LB != 0)                                  # L1 misses in both runs
    print(f"accesses per set: {LA.shape[1]}, of which L1 misses (typ.): {int(np.median(miss.sum(1)))}")
    l1_diff = int(((LA == 0) != (LB == 0)).sum())
    print(f"L1 labels differing between the two runs, all sets together: {l1_diff}")

    noise = ((LA != LB) & miss).sum(1)
    mode = np.array([Counter(col).most_common(1)[0][0] for col in LA.T])
    dev = ((LA != mode[None, :]) & miss).sum(1)
    print(f"\nwithin-set noise (labels differing between the 2 runs): median {np.median(noise):.0f}, "
          f"mean {noise.mean():.2f}, max {noise.max()}  ->  share {noise.sum() / miss.sum():.4f}")
    print(f"deviation from the typical set:                        median {np.median(dev):.0f}, "
          f"mean {dev.mean():.2f}, max {dev.max()}")
    print("histogram of deviation (labels):", dict(sorted(Counter(np.minimum(dev, 40).tolist()).items())))

    # outliers: deviation well above noise (both runs must agree that the set is different)
    devB = ((LB != mode[None, :]) & miss).sum(1)
    thr = max(3 * np.median(dev) + 6, 10)
    out = [(s, int(d), int(db), int(n)) for s, d, db, n in zip(sets, dev, devB, noise) if d >= thr and db >= thr]
    print(f"\noutlier sets (deviation >= {thr:.0f} in BOTH runs): {len(out)}")
    for s, d, db, n in out[:80]:
        print(f"   set {s:4d}  bin {s:010b}  deviation {d:3d}/{db:3d}  own noise {n}")

    # probe metrics
    off = np.cumsum([0] + [len(x) for x in A[sets[0]]])
    def share(Ls, s, name, lo, hi):
        j = names.index(name); seg = Ls[s][j][lo:hi]
        m = seg != 0
        return float((seg[m] == 1).mean()) if m.any() else float("nan")
    cyc = np.array([share(A, s, "cyc18x4", 18, 72) for s in sets])
    rsc = np.array([share(A, s, "reuse_scan", 36, 48) for s in sets])
    print(f"\n18-line cycle, cycles 2-4, L2 hit share per set: min {np.nanmin(cyc):.3f} median {np.nanmedian(cyc):.3f} "
          f"max {np.nanmax(cyc):.3f}")
    print("   histogram (rounded to 0.05):", dict(sorted(Counter((np.round(cyc * 20) / 20).tolist()).items())))
    print(f"reuse/scan re-access phase, L2 hit share: min {np.nanmin(rsc):.3f} median {np.nanmedian(rsc):.3f} max {np.nanmax(rsc):.3f}")
    print("   histogram (rounded to 0.05):", dict(sorted(Counter((np.round(rsc * 20) / 20).tolist()).items())))


if __name__ == "__main__":
    main()
