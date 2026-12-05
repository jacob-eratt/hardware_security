"""Tiger Lake L3: which physical address bit is the 12th per-slice set-index bit?

tl_flip_check.py: PA bit 17 is not in the index; tl_capacity.py (safe pushers): 14 dead lines of one
slice and one 11-bit index (PA bits 6-16) are all kept, so they span two sets. For each PA bit b in
17..33, in a leader set (always keeps): insert x, then 16 lines of x's slice and index whose bit b
EQUALS x's (group 'eq') or DIFFERS (group 'ne'), all dead (28 safe pushers each), then time x.
The index bit gives x gone ~1 for 'eq' and ~0 for 'ne'; other bits ~ the same for both.

    python tl_index_bit.py [trials]
"""
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine, slice_of
from tl_counter import THR, A_SETS

SAFE = (0x400, 0xC00)


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    rng = np.random.default_rng(361)
    with L3Engine() as e:
        n = e.npages * 8

        def ins(T, a):
            return [("l", T, a)] + [("l", T ^ int(rng.choice(SAFE)), int(i)) for i in rng.integers(n, size=28)]

        T = int(rng.choice(A_SETS))
        pa = e.phys(T, np.arange(n))
        sl = slice_of(pa)
        print(f"set {T}, PA bits that vary over candidates: "
              f"{[b for b in range(6, 40) if len(np.unique((pa >> np.uint64(b)) & np.uint64(1))) > 1]}", flush=True)
        for b in range(17, 34):
            bit = ((pa >> np.uint64(b)) & np.uint64(1)).astype(int)
            if bit.min() == bit.max():
                continue
            res = {}
            for grp in ("eq", "ne"):
                prog = []
                for _ in range(trials):
                    x = int(rng.integers(n))
                    ok = (sl == sl[x]) & ((bit == bit[x]) if grp == "eq" else (bit != bit[x]))
                    ok[x] = False
                    Y = rng.choice(np.where(ok)[0], 16, replace=False)
                    prog += ins(T, x)
                    for y in Y:
                        prog += ins(T, int(y))
                    prog += [("a", T, x)] + [("f", T, int(y)) for y in Y] + [("f", T, x)]
                res[grp] = (e.ops(prog, npush=1) >= THR).mean()
            print(f"bit {b:2d}: x gone  eq {res['eq']:.2f}   ne {res['ne']:.2f}", flush=True)


if __name__ == "__main__":
    main()
