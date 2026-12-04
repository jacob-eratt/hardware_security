"""Tiger Lake: do the L2 pushers themselves evict the target from the L3?

The engine's built-in push is reduced to 1 line (npush=1); the real push is done here with
explicit 'l' ops on 28 lines in x's L2 set (bits 6..15 equal) whose address differs from x's
in bit 16, bit 17, or both. If the L3 per-slice index includes the flipped bit, those pushers
cannot share x's L3 set and x should stay in L3 (re-read fast). Fresh pusher lines per sample
vs one fixed pusher group per set are both tried."""
import time

import numpy as np

from cpl.data.l3_engine import THR_L3_DRAM, L3Engine


def main():
    rng = np.random.default_rng(6)
    base_sets = (100, 517, 1500, 2000)
    flips = {"bit16": 0x400, "bit17": 0x800, "bit16+17": 0xC00}
    with L3Engine() as e:
        n = e.npages * 8
        fixed = {(s, f): rng.choice(n // 2, 28, replace=False) for s in base_sets for f in flips}
        for rnd in range(6):
            res = {}
            for mode in ("fresh", "fixed"):
                for fname, fbit in flips.items():
                    prog, cnt = [], 0
                    for s in base_sets:
                        ps = s ^ fbit
                        for x in rng.choice(np.arange(n // 2, n), 24, replace=False):
                            prog += [("f", s, int(x)), ("l", s, int(x))]
                            pushers = rng.choice(n // 2, 28, replace=False) if mode == "fresh" else fixed[(s, fname)]
                            prog += [("l", ps, int(p)) for p in pushers]
                            prog += [("a", s, int(x))]; cnt += 1
                    t = e.ops(prog, npush=1)
                    res[f"{mode}/{fname}"] = round(float((t > THR_L3_DRAM).mean()), 2)
            print(rnd, res, flush=True)
            time.sleep(1)


if __name__ == "__main__":
    main()
