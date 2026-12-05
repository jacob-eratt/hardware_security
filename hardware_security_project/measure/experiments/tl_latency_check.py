"""Tiger Lake: is the 'L3 stops keeping lines' effect real, or a latency shift?

One fresh engine process, several samples. Every sample mixes three kinds of timed reads:
  L2   : flush x, load x, timed re-read           (should hit L2)
  DRAM : flush x, timed read                       (must come from DRAM)
  L3?  : flush x, load x, 28 fresh pushers in x's L2 set (other L3 set), timed re-read
Prints median / 10th / 90th percentile in TSC cycles per kind per sample. If L2 and DRAM
references move between sample 1 and later samples, the threshold is the problem, not the L3.
"""
import numpy as np

from cpl.data.l3_engine import L3Engine

BASE = [100 + 37 * k for k in range(16)]
FLIPS = (0x400, 0x800, 0xC00)


def main(samples=6, per=4, seed=5):
    rng = np.random.default_rng(seed)
    with L3Engine() as e:
        n = e.npages * 8
        tgt = {s: list(rng.permutation(n)) for s in BASE}
        psh = {s: [(s ^ f, int(i)) for f in FLIPS for i in rng.permutation(n)] for s in BASE}
        for s in BASE:
            rng.shuffle(psh[s])
        for k in range(samples):
            prog, kinds = [], []
            for s in BASE:
                for _ in range(per):
                    for kind in rng.permutation(["L2", "DRAM", "L3?"]):
                        x = int(tgt[s].pop())
                        if kind == "DRAM":
                            prog += [("f", s, x), ("a", s, x)]
                        elif kind == "L2":
                            prog += [("f", s, x), ("l", s, x), ("a", s, x)]
                        else:
                            prog += [("f", s, x), ("l", s, x)]
                            prog += [("l", ps, i) for ps, i in (psh[s].pop() for _ in range(28))]
                            prog += [("a", s, x)]
                        kinds.append(kind)
            t = e.ops(prog, npush=1).astype(int)
            kinds = np.array(kinds)
            row = []
            for kind in ("L2", "L3?", "DRAM"):
                v = t[kinds == kind]
                row.append(f"{kind:4s} {int(np.median(v)):4d} [{int(np.percentile(v, 10)):4d},{int(np.percentile(v, 90)):4d}]")
            print(f"sample {k}: " + "   ".join(row), flush=True)


if __name__ == "__main__":
    main()
