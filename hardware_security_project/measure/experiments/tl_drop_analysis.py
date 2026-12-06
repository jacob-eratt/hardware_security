"""Tiger Lake L3: what does a "drop" do to a follower line? (RESULTS 12-05 section 19)
Training recordings only (test sets untouched).

  1. probe chains (tl_keepdrop_program.py): kept rate by gap (castout -> re-access) and line type,
     at high / low drop pressure. If a dropped line is simply not stored, the gap does not matter.
  2. many-set programs (tl_multiset_program.py), follower sets, tl2 replay with the refit hand
     counter deciding keep/drop at every simulated miss ("free-running"): are the extra errors
     (predicted miss, measured hit) runs on the same line?
  3. the same replay synchronised with the measured outcome ("observed"): a measured hit means the
     line is there (an L3-hit line is kept); keep/drop only decides at measured misses.

    python tl_drop_analysis.py <keep/drop recording dir> <many-set recording dir> [max programs]
"""
import collections
import glob
import sys

import numpy as np

from tl_keepdrop_dataset import from_ms, program_rows
from tl_keepdrop_l3_check import counter_keep
from tl_keepdrop_program import labels_of
from tl_policy_model import L3Set

THR = 160


def part1(rec, nmax):
    rows = []
    for f in sorted(glob.glob(f"{rec}/prog_*.npz"))[:nmax]:
        d = np.load(f)
        lab = labels_of(d)
        pf = d["pf_step"][lab["cast"]]
        rows += list(zip(lab["prev"], lab["gap"], lab["kept"], pf))
    R = np.array(rows, float); prev, gap, kept, pf = R.T
    print(f"1. probe chains ({nmax} programs, {len(R)} labels): kept rate by gap (castout -> re-access, steps)")
    bins = [1, 2, 4, 8, 16, 32, 64, 121]
    print(f"   {'line type':10s} {'pressure':9s} " + " ".join(f"{a:>3d}-{b - 1:<4d}" for a, b in zip(bins[:-1], bins[1:])))
    for t, nm in enumerate(("new fetch", "L3 hit", "L2 reuse")):
        for lo, hi, pn in ((0, 0.25, "low"), (0.55, 1.01, "high")):
            m = (prev == t) & (pf >= lo) & (pf < hi)
            cells = []
            for a, b in zip(bins[:-1], bins[1:]):
                mm = m & (gap >= a) & (gap < b)
                cells.append(f"{kept[mm].mean():8.3f}" if mm.sum() >= 30 else f"{'-':>8s}")
            print(f"   {nm:10s} {pn:9s} " + " ".join(cells))


def replay(d, kn, observed):
    tg, ln, ld, hit = d["target"], d["line"], d["leader"].astype(bool), d["lat"] < THR
    sets, rows = {}, []
    for s in range(len(tg)):
        S = sets.setdefault(int(tg[s]), L3Set("tl2")); x = int(ln[s])
        p = S.lookup(x)
        if observed:
            if hit[s] and not p:                     # measured hit: the line is there
                S.access(x)
            elif not hit[s]:
                if p:                                # measured miss of a line the sim holds: it is gone
                    S.tag[S.tag.index(x)] = None
                if ld[s] or kn is None or kn[s]:
                    S.access(x)
        elif not p and (ld[s] or kn is None or kn[s]):
            S.access(x)
        if not ld[s]:
            rows.append((int(tg[s]), x, p, hit[s]))
    return rows


def part23(rec, nmax):
    files = sorted(glob.glob(f"{rec}/prog_*.npz"))[:nmax]
    res = collections.defaultdict(list); runs = collections.Counter()
    for f in files:
        d = from_ms(np.load(f)); kn = counter_keep(program_rows(d, ms=True)[0])
        for obs in (False, True):
            for nm, k in (("tl2 (always keep)", None), ("tl2 + counter", kn)):
                rows = replay(d, k, obs)
                res[(obs, nm)] += [(p, h) for _, _, p, h in rows]
                if not obs and k is not None:                  # runs of extra errors per line
                    cur = collections.Counter()
                    for t, x, p, h in rows:
                        if (not p) and h:
                            cur[(t, x)] += 1
                        else:
                            if cur[(t, x)]:
                                runs[min(cur[(t, x)], 6)] += 1
                            cur[(t, x)] = 0
                    for v in cur.values():
                        if v:
                            runs[min(v, 6)] += 1
    print(f"\n2. many-set programs ({len(files)}), follower sets, free-running tl2 + counter: extra errors "
          f"(predicted miss, measured hit) in runs on the same line")
    tot = sum(k * v for k, v in runs.items())
    print("   run length:      " + "  ".join(f"{k}{'+' if k == 6 else ''}: {v}" for k, v in sorted(runs.items())))
    print("   share of extra errors in runs of 2 or more: "
          f"{sum(k * v for k, v in runs.items() if k >= 2) / max(tot, 1):.3f}")
    print(f"\n3. follower accuracy, free-running vs synchronised with the measured outcome")
    for obs in (False, True):
        for nm in ("tl2 (always keep)", "tl2 + counter"):
            a = np.array(res[(obs, nm)], bool); p, h = a.T
            print(f"   {'observed' if obs else 'free-running':13s} {nm:20s} acc {np.mean(p == h):.4f}  "
                  f"lost {np.mean(p & ~h):.4f}  extra {np.mean(~p & h):.4f}")


if __name__ == "__main__":
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    part1(sys.argv[1], n)
    part23(sys.argv[2], n)
