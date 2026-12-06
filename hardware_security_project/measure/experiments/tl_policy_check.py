"""Tiger Lake L3: check the in-set replacement model (tl_policy_model.py) on random programs.

Per trial, in one exact set of a leader set index (always keeps): clear (24 fillers + clflush), then a
random program of `steps` loads, each either a NEW line (prob 1-r) or a reload of a line used before
(prob r; an L3 hit if the line is still there, else a DRAM refill); every load is followed by 28 safe
pushers, so the line goes back to L3. Then probe up to 12 of the lines used (random) and flush all.
Writes tl_policy_check.npz (programs, probe lists, latencies); tl_policy_eval.py scores the models.

    NPUSH=0 [REPEAT=1] [PREFILL=12] python tl_policy_check.py [trials] [steps] [r]
"""
import os
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine, set_of
from tl_counter import A_SETS

SAFE = (0x400, 0xC00)
NPUSH = int(os.environ.get("NPUSH", "0"))
REPEAT = os.environ.get("REPEAT") == "1"
PREFILL = int(os.environ.get("PREFILL", "0"))   # first PREFILL loads are forced new lines (fills the set)   # run every program twice and report probe agreement


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    r = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
    rng = np.random.default_rng(int(os.environ.get("SEED", "381")))
    progs, probes, lats, sets, rep = [], [], [], [], []
    with L3Engine() as e:
        n = e.npages * 8
        T = int(rng.choice(A_SETS))
        gs = set_of(e.phys(T, np.arange(n)))
        g0 = int(gs[int(rng.integers(n))])
        same = np.where(gs == g0)[0]

        def ins(a):
            return [("l", T, a)] + [("l", T ^ int(rng.choice(SAFE)), int(i)) for i in rng.integers(n, size=28)]

        for _ in range(trials):
            pick = [int(a) for a in rng.choice(same, 24 + steps, replace=False)]   # >= steps new lines available
            Z, fresh = pick[:24], pick[24:]
            prog, seq, used = [], [], []
            for z in Z:
                prog += ins(z)
            prog += [("f", T, z) for z in Z]
            for _s in range(steps):
                if used and _s >= PREFILL and rng.random() < r:
                    a = int(rng.choice(used))
                else:
                    a = fresh.pop(0); used.append(a)
                seq.append(a); prog += ins(a)
            pr = [int(a) for a in rng.choice(used, min(12, len(used)), replace=False)]
            prog += [("a", T, a) for a in pr] + [("f", T, a) for a in used]
            lat = e.ops(prog, npush=NPUSH)
            if REPEAT:                                   # same program again: measurement repeatability
                lat2 = e.ops(prog, npush=NPUSH)
                rep.append(((lat < 160) == (lat2 < 160)).mean())
            progs.append(seq); probes.append(pr); lats.append(lat.tolist()); sets.append(T)
            print(".", end="", flush=True)
    np.savez("tl_policy_check.npz", progs=np.array(progs, dtype=object), probes=np.array(probes, dtype=object),
             lats=np.array(lats, dtype=object), T=np.array(sets), allow_pickle=True)
    print()
    if rep:
        print(f"repeat agreement per probe: {np.mean(rep):.3f}  (programs fully identical {np.mean(np.array(rep) == 1):.2f})")


if __name__ == "__main__":
    main()
