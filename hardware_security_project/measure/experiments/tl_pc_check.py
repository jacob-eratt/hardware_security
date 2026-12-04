"""Tiger Lake L3 keep/drop: per load instruction (PC) or global?

Each ops kind runs a different instruction: 'w' (store), 'l' (load). One fresh engine process:
phases of ~N samples; in each, targets x are brought in by ONE kind (flush x, <kind> x, push out
of L2, timed re-read). If the decision is per-PC, switching to a kind not used yet in this process
is kept at once while the trained kind is dropped; if global, both behave the same.

    python tl_pc_check.py w l w l      # phase order (default)
"""
import sys
import time

import numpy as np

from cpl.data.l3_engine import THR_L3_DRAM, L3Engine


def sample(e, rng, kind, sets=(100, 517, 1500, 2000), n=32):
    prog = []
    for s in sets:
        for x in rng.choice(e.npages * 8, n, replace=False):
            prog += [("f", s, int(x)), (kind, s, int(x)), ("a", s, int(x))]
    t = e.ops(prog)
    return float((t > THR_L3_DRAM).mean())


def main():
    phases = sys.argv[1:] or ["w", "l", "w", "l"]
    rng = np.random.default_rng(7)
    with L3Engine() as e:
        for ph in phases:
            seq = []
            for _ in range(8):
                seq.append(round(sample(e, rng, ph), 2)); time.sleep(0.5)
            print(f"phase {ph}: miss rate per sample {seq}", flush=True)


if __name__ == "__main__":
    main()
