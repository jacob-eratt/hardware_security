"""Tiger Lake L3 replacement inside one set: eviction order by insertion history.

On this non-inclusive L3 a line enters the L3 only when L2 evicts it, and an L3 hit moves it back to
L2 (out of the L3). One target L3 set = one per-slice index T in one slice (physical addresses, the
published slice hash). A trial: flush the M lines A0..A(M-1), then insert them one at a time (load,
then 28 pushers in A's L2 set with bit 16/17 flipped, so another L3 set), then time A0.
  plain : A0 inserted first, as dead as the rest
  reused: A0 is inserted, hit once (reloaded from the L3), and pushed out again before the others
Survival of A0 vs M: a sharp drop at 12 means age order (LRU / FIFO); a gradual one, RRIP-style
insertion with ties. Target T is a leader set (always keeps) or an ordinary set held in keep mode by
first hits in other leader sets (and 2 follower trials per trial check the mode).

    python tl_repl.py [trials]
"""
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine
from tl_counter import THR, FLIPS, A_SETS, REST

MS = [6, 10, 11, 12, 13, 14, 16, 20, 24]


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    rng = np.random.default_rng(211)
    with L3Engine() as e:
        n = e.npages * 8
        targets = {"leader": int(A_SETS[5]), "ordinary": int(REST[1234])}
        # keep-mode upkeep: first hits on lines in leader sets other than the targets' L2 sets
        up_sets = [int(s) for s in A_SETS if (s & 0x3FF) not in {t & 0x3FF for t in targets.values()}]
        up_prev = {}

        def upkeep():
            s = int(rng.choice(up_sets)); b = s & 0x3FF
            g = [(int(b ^ rng.choice((0,) + FLIPS)), int(x)) for x in rng.integers(n, size=29)]
            out = [("l", a, x) for a, x in g] + ([("l", a, x) for a, x in up_prev[b]] if b in up_prev else [])
            up_prev[b] = g
            return out

        for name, T in targets.items():
            sl = e.slices(T)
            same = np.where(sl == sl[0])[0]                   # candidates of T in one slice
            print(f"target {name}: index {T} (0x{T:03x}), slice {sl[0]}, {len(same)} candidates", flush=True)
            for cond in ("plain", "reused"):
                surv = []
                for M in MS:
                    prog, probes = [], []
                    for _ in range(trials):
                        A = [int(x) for x in rng.choice(same, M, replace=False)]
                        prog += upkeep()
                        prog += [("f", T, a) for a in A]
                        for j, a in enumerate(A):
                            prog += [("l", T, a)] + [("l", T ^ int(rng.choice(FLIPS)), int(i)) for i in rng.integers(n, size=28)]
                            if j == 0 and cond == "reused":
                                prog += [("l", T, a)] + [("l", T ^ int(rng.choice(FLIPS)), int(i)) for i in rng.integers(n, size=28)]
                        prog += [("a", T, A[0])]
                        for s in rng.choice(REST, 2):         # mode check
                            s, x = int(s), int(rng.integers(n))
                            prog += [("f", s, x), ("l", s, x)] + [("l", s ^ int(rng.choice(FLIPS)), int(i)) for i in rng.integers(n, size=28)] + [("a", s, x)]
                    t = e.ops(prog, npush=1).reshape(trials, 3)
                    surv.append(float((t[:, 0] < THR).mean()))
                    mode = float((t[:, 1:] >= THR).mean())
                    print(f"  {cond:6s} M={M:2d}: A0 still in L3 {surv[-1]:.2f}   (follower drop {mode:.2f})", flush=True)


if __name__ == "__main__":
    main()
