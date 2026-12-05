"""Tiger Lake L3: direct check of the fitted mode counter (tl_counter_fit.py: first hit +0.012, fresh
leader line -0.00075, keep while c >= 0.5).

  to-drop : saturate keep (40 keep-driver steps), then load N fresh leader lines; predicted flip at
            N ~ 0.5 / 0.00075 ~ 670
  to-keep : saturate drop (10000 fresh leader lines), then K keep-driver steps (29 new lines in one
            leader set, then reload the previous 29: ~23 first hits); predicted flip at K ~ 2
Mode probe after each: 4 new lines in a follower set, each loaded and pushed out of L2 (28 safe
pushers), then timed: the share stored is ~1 in keep mode and ~0 in drop mode.

    python tl_counter_probe.py [trials]
"""
import os
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine, set_of
from tl_counter import THR, A_SETS, REST

SAFE = (0x400, 0xC00)


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    rng = np.random.default_rng(1206)
    with L3Engine(buf_mb=1024) as e:
        n = e.npages * 8
        fresh_pool = rng.permutation(np.array(np.meshgrid(A_SETS, np.arange(n))).reshape(2, -1).T)
        fp = [0]
        F = int(rng.choice(REST))
        g = set_of(e.phys(F, np.arange(n)))
        fgrp = np.where(g == g[int(rng.integers(n))])[0]
        chain = {"set": int(rng.choice(A_SETS)), "prev": None}

        def keep_step(r=29, timed=False):
            """29 new lines in the chain set, then reload r of the previous step's 29 (first L3 hits)."""
            new = [int(x) for x in rng.integers(n, size=29)]
            ops = [("l", chain["set"], x) for x in new]
            if chain["prev"]:
                ops += [("a" if timed else "l", chain["set"], x) for x in chain["prev"][:r]]
            chain["prev"] = new
            return ops

        def fresh(k):                       # never-reused leader lines (a reused line can give a first hit)
            out = [("l", int(s_), int(x)) for s_, x in fresh_pool[fp[0]:fp[0] + k]]
            fp[0] += k
            return out

        def probe():
            xs = [int(x) for x in rng.choice(fgrp, 4, replace=False)]
            ops = [("f", F, x) for x in xs]
            for x in xs:
                ops += [("l", F, x)] + [("l", F ^ int(rng.choice(SAFE)), int(i)) for i in rng.integers(n, size=28)]
            return ops + [("a", F, x) for x in xs] + [("f", F, x) for x in xs]

        print("to-drop: fresh leader lines after saturated keep -> share of probe lines stored")
        for N in [int(x) for x in os.environ.get("NS", "0,1000,2000,3000,4000,6000,8000").split(",")]:
            prog = []
            for _ in range(trials):
                chain["prev"] = None
                for _s in range(40):
                    prog += keep_step()
                prog += fresh(N) + probe()
            st = (e.ops(prog, npush=0).reshape(trials, 4) < THR).mean()
            print(f"  N {N:5d}: stored {st:.2f}", flush=True)
        print("to-keep: keep-driver steps after saturated drop -> share stored")
        for K, r in [tuple(int(v) for v in x.split("x")) for x in os.environ.get("KR", "1x29,2x29,3x29,4x29,6x29").split(",")]:
            prog = []
            for _ in range(trials):
                chain["prev"] = None
                prog += fresh(10000)
                chain["set"] = int(rng.choice(A_SETS))
                for _s in range(K):
                    prog += keep_step(r, timed=True)
                prog += probe()
            lat = e.ops(prog, npush=0)
            nre = (K - 1) * r                                     # timed reloads per trial
            lat = lat.reshape(trials, nre + 4)
            fh = (lat[:, :nre] < THR).sum(1).mean()
            st = (lat[:, nre:] < THR).mean()
            print(f"  K {K:3d} steps, {r:2d} reloads per step: first hits {fh:5.1f}, fresh {29 * K}: stored {st:.2f}", flush=True)


if __name__ == "__main__":
    main()
