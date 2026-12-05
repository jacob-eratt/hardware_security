"""Tiger Lake L3: record data to find the hidden 12th set-index bit (an XOR of upper PA bits).

tl_index_bit.py: no single PA bit 18-30 splits one slice+11-bit index into two sets, so the bit is a
hash. Per trial, in a leader set index T (always keeps): insert 26 random lines of one slice (dead, 28
safe pushers each), then time all 26 and flush them. With the right mask the lines fall into two sets;
only the set holding more than 12 loses lines. Writes tl_index_hash.npz (pa, gone, T) for offline
search over all masks of the bits that vary (see the analysis in tl_index_hash_fit.py).

    python tl_index_hash.py [trials per set] [sets]
"""
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine, slice_of
from tl_counter import THR, A_SETS

SAFE = (0x400, 0xC00)
K = 26


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    nsets = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    rng = np.random.default_rng(371)
    PA, G, TT, SL = [], [], [], []
    with L3Engine() as e:
        n = e.npages * 8
        for T in [int(t) for t in rng.choice(A_SETS, nsets, replace=False)]:
            pa = e.phys(T, np.arange(n))
            sl = slice_of(pa)
            prog, picks = [], []
            for _ in range(trials):
                k0 = int(sl[int(rng.integers(n))])
                Y = [int(y) for y in rng.choice(np.where(sl == k0)[0], K, replace=False)]
                for y in Y:
                    prog += [("l", T, y)] + [("l", T ^ int(rng.choice(SAFE)), int(i)) for i in rng.integers(n, size=28)]
                prog += [("a", T, y) for y in Y] + [("f", T, y) for y in Y]
                picks.append(Y)
                SL.append(k0)
            v = e.ops(prog, npush=1).reshape(trials, K)
            PA.append(pa[np.array(picks)]); G.append(v >= THR); TT += [T] * trials
            print(f"set {T}: mean gone {G[-1].sum(1).mean():.2f} of {K}", flush=True)
    np.savez("tl_index_hash.npz", pa=np.concatenate(PA), gone=np.concatenate(G), T=np.array(TT), slice=np.array(SL))


if __name__ == "__main__":
    main()
