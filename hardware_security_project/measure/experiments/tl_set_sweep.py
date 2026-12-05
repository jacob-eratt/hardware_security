"""Tiger Lake L3 set sweep: keep/drop rate of an L2 victim for every per-slice set index (0..4095).

tl_trial_log found the drop rate depends on the set index (same in all 4 slices and across
processes), e.g. set 581 ~75% vs set 396 0%. But those sets always ran in the same order. Here each
round visits all 4096 indexes in a NEW random order (one trial each: flush x, load x, 28 pushers in
x's L2 set with bit 16/17 flipped, timed re-read), so set and program position are separated.

Run with pinned clocks (fix_clocks.sh on). Saves tl_set_sweep_<seed>.npz: set, slice, latency,
round, position.

    python tl_set_sweep.py [rounds] [seed]
"""
import sys
import time

import numpy as np

from cpl.data.l3_engine import L3Engine, slice_of

FLIPS = (0x400, 0x800, 0xC00)


def main():
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    rng = np.random.default_rng(seed)
    rec = {k: [] for k in ("set", "slice", "lat", "round", "pos")}
    with L3Engine() as e:
        n = e.npages * 8
        for r in range(rounds):
            order = rng.permutation(4096)
            prog, sets, xs = [], [], []
            for s in order:
                s = int(s)
                x = int(rng.integers(n))
                prog += [("f", s, x), ("l", s, x)]
                prog += [("l", s ^ int(rng.choice(FLIPS)), int(i)) for i in rng.integers(n, size=28)]
                prog += [("a", s, x)]
                sets.append(s); xs.append(x)
            t = e.ops(prog, npush=1).astype(int)
            sl = np.array([int(slice_of(np.array([e.phys(s, x)], dtype=np.uint64))[0]) for s, x in zip(sets, xs)])
            rec["set"] += sets; rec["slice"] += list(sl); rec["lat"] += list(t)
            rec["round"] += [r] * len(sets); rec["pos"] += list(range(len(sets)))
            print(f"round {r}: dropped (>=160) {(t >= 160).mean():.3f}", flush=True)
            time.sleep(0.5)
    np.savez(f"tl_set_sweep_{seed}.npz", **{k: np.array(v) for k, v in rec.items()})


if __name__ == "__main__":
    main()
