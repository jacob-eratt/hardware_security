"""Tiger Lake L3: which line is evicted, by insertion order and reuse? (one exact set, leader = always keeps)

Per trial, in one L3 set (same slice + per-slice index, physical addresses):
  clear : insert 24 filler lines (pushes out foreign data), then clflush them -> mostly empty ways
  fill  : insert A0..A11 in order (load, then 28 pushers in A's L2 set, index ^0x400 / ^0xC00 only)
  reuse : optionally reload A_r (an L3 hit: moves it to L2) and push it out again (re-inserted)
  extra : insert k new lines X1..Xk
  probe : time A0..A11 (a hit moves a line to L2; L2 victims then go to OTHER L3 sets, so later
          probes still see the set as it was)
Reports, per condition, how often each A_i is gone. Conditions: k = 1, 2, 4 with no reuse; k = 1, 4
with A0 reused; k = 4 with A5 reused; and a control with k = 0.

    python tl_victim.py [trials] [targets] [x|a] [pushers per insertion, default 28]
With 'x', probes the extra lines X1..Xk instead (what the new lines did to each other).
Writes tl_victim.json.
"""
import json
import sys

import os

import numpy as np

from cpl.data.l3_engine import L3Engine, set_of
from tl_counter import THR, A_SETS

SAFE = (0x400, 0xC00)   # pushers never in the target's L3 set (tl_flip_check.py: ^0x800 is)

CONDS = [(k, None) for k in (1, 2, 4, 8, 11, 12, 13, 14, 16, 20, 21, 22, 23, 24)] + [(k, 0) for k in (4, 11, 12, 16, 24)] + [(k, 5) for k in (6, 12)]

NPUSH = int(os.environ.get("NPUSH", "1"))   # engine helper loads per op; 0 = none (engine >= npush-0 build)


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    ntarg = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    probe_x = len(sys.argv) > 3 and sys.argv[3] == "x"   # probe X1..Xk instead of A0..A11
    npu = int(sys.argv[4]) if len(sys.argv) > 4 else 28  # pushers per insertion
    rng = np.random.default_rng(221)
    out = {}
    with L3Engine() as e:
        n = e.npages * 8

        def ins(T, a):
            return [("l", T, a)] + [("l", T ^ int(rng.choice(SAFE)), int(i)) for i in rng.integers(n, size=npu)]

        targets = [int(t) for t in rng.choice(A_SETS, ntarg, replace=False)]
        for T in targets:
            sl = set_of(e.phys(T, np.arange(n)))          # exact set: slice + hashed 12th index bit
            k0 = int(sl[int(rng.integers(n))])
            same = np.where(sl == k0)[0]
            for k, reuse in CONDS:
                prog = []
                for _ in range(trials):
                    pick = [int(a) for a in rng.choice(same, 24 + 12 + k, replace=False)]
                    Z, A, X = pick[:24], pick[24:36], pick[36:]
                    for z in Z:
                        prog += ins(T, z)
                    prog += [("f", T, z) for z in Z]
                    for a in A:
                        prog += ins(T, a)
                    if reuse is not None:
                        prog += ins(T, A[reuse])
                    for x in X:
                        prog += ins(T, x)
                    prog += [("a", T, a) for a in (X if probe_x else A)]
                    prog += [("f", T, a) for a in pick]           # leave the set clean
                m = k if probe_x else 12
                if m == 0:
                    continue
                t = e.ops(prog, npush=NPUSH).reshape(trials, m)
                gone = (t >= THR).mean(0)
                l1 = (t < 76).mean(0)                     # L1-latency probes (tl_lat_hist.py): never left L1
                key = f"T{T}-k{k}-r{reuse}" + ("-x" if probe_x else "")
                out[key] = gone.tolist()
                print(f"set {T:4d} gset {k0} push {npu} k={k} reuse={'-' if reuse is None else 'A' + str(reuse)}: "
                      f"gone per {'X1..Xk' if probe_x else 'A0..A11'} {' '.join(f'{v:.2f}' for v in gone)}   total {gone.sum():.2f}", flush=True)
                l2 = ((t >= 76) & (t < 92)).mean(0)        # L2-latency probes
                if l1.sum() + l2.sum() > 0.2:
                    print(f"{'':38s}L1 / L2 hits per line {' '.join(f'{a:.2f}/{b:.2f}' for a, b in zip(l1, l2))}", flush=True)
    json.dump(out, open("tl_victim_x.json" if probe_x else "tl_victim.json", "w"))


if __name__ == "__main__":
    main()
