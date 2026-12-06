"""Tiger Lake L3: do pushers with bit 16 and/or 17 flipped share the target's L3 set?

tl_capacity.py / tl_clear_check.py: only ~7 of 12 dead lines fit in a set, whatever the clearing. The
pushers that move each line out of L2 differ from it in bit 16, 17 or both (index ^ 0x400 / 0x800 /
0xC00); if the L3 index hashes these bits, some pushers could land in the target set and take ways.
Same trial as tl_clear_check (dead24 clear, insert 12 dead lines, probe), with the pushers restricted
to one flip pattern, and with pushers restricted to other slices than the target's.

    python tl_flip_check.py [trials]
"""
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine, slice_of
from tl_counter import THR, A_SETS


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    rng = np.random.default_rng(251)
    with L3Engine() as e:
        n = e.npages * 8
        for T in [int(t) for t in rng.choice(A_SETS, 2, replace=False)]:
            sl = slice_of(e.phys(T, np.arange(n)))
            k0 = int(sl[int(rng.integers(n))])
            same = np.where(sl == k0)[0]
            for mode in ("all", "0x400", "0x800", "0xC00", "other-slice"):
                flips = {"all": (0x400, 0x800, 0xC00), "0x400": (0x400,), "0x800": (0x800,),
                         "0xC00": (0xC00,), "other-slice": (0x400, 0x800, 0xC00)}[mode]
                pool = {}
                for f in flips:
                    if mode == "other-slice":
                        s2 = slice_of(e.phys(T ^ f, np.arange(n)))
                        pool[f] = np.where(s2 != k0)[0]
                    else:
                        pool[f] = np.arange(n)

                def ins(a):
                    out = [("l", T, a)]
                    for _ in range(28):
                        f = int(rng.choice(flips))
                        out.append(("l", T ^ f, int(rng.choice(pool[f]))))
                    return out

                prog = []
                for _ in range(trials):
                    pick = [int(a) for a in rng.choice(same, 36, replace=False)]
                    Z, A = pick[:24], pick[24:]
                    for z in Z:
                        prog += ins(z)
                    prog += [("f", T, z) for z in Z]
                    for a in A:
                        prog += ins(a)
                    prog += [("a", T, a) for a in A]
                    prog += [("f", T, a) for a in pick]
                v = e.ops(prog, npush=1).reshape(trials, 12).astype(int)
                g = v >= THR
                print(f"set {T:4d} pushers {mode:11s}: kept {12 - g.sum(1).mean():5.2f} of 12   "
                      f"by position {' '.join(f'{v:.1f}' for v in g.mean(0))}", flush=True)
                # level by latency (tl_lat_hist.py): L1 <76, L2 76-91, L3 92-159, DRAM >=160
                lv = [(v < 76).sum(1).mean(), ((v >= 76) & (v < 92)).sum(1).mean(),
                      ((v >= 92) & (v < THR)).sum(1).mean(), g.sum(1).mean()]
                print(f"          of 12: L1 {lv[0]:5.2f}  L2 {lv[1]:5.2f}  L3 {lv[2]:5.2f}  DRAM {lv[3]:5.2f}", flush=True)


if __name__ == "__main__":
    main()
