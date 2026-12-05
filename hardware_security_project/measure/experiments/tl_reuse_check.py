"""Tiger Lake L3 keep/drop: does reusing lines switch keeping off?

tl_pc_check showed: in a fresh engine process the first sample is kept, then ~98% of re-reads come
from DRAM, whatever the load instruction. Between sample 1 and 2 the engine's fixed pushers and
some targets have been used before. Here each condition runs in its OWN fresh process:

  fresh    : every target and every pusher is a line never touched before in this process
  fixedpush: fresh targets, one fixed group of 28 pushers per set, reused every trial
  reusetgt : a small pool of 8 targets per set, reused; fresh pushers
  engine   : the engine's built-in fixed push (32 lines), random targets (= tl_pc_check)

A trial: flush x, load x, load 28 pushers in x's L2 set (bit 16/17 flipped, so a different L3
set), timed re-read of x. The engine's own push is cut to its minimum (1 fixed line per op).

    python tl_reuse_check.py [conditions...]
"""
import sys
import time

import numpy as np

from cpl.data.l3_engine import THR_L3_DRAM, L3Engine

BASE = [100 + 37 * k for k in range(16)]          # 16 sets < 0x800 with distinct L2 sets
FLIPS = (0x400, 0x800, 0xC00)
NP, PER, SAMPLES = 28, 4, 8                       # pushers per trial, trials per set per sample


def run(cond, seed=11):
    rng = np.random.default_rng(seed)
    out = []
    with L3Engine() as e:
        n = e.npages * 8
        tgt = {s: list(rng.permutation(n)) for s in BASE}              # fresh targets, popped
        psh = {s: [(s ^ f, int(i)) for f in FLIPS for i in rng.permutation(n)] for s in BASE}
        for s in BASE:
            rng.shuffle(psh[s])
        fixed = {s: [psh[s].pop() for _ in range(NP)] for s in BASE}
        pool = {s: [int(tgt[s].pop()) for _ in range(8)] for s in BASE}
        for _ in range(SAMPLES):
            if cond == "engine":
                prog = []
                for s in BASE[:4]:
                    for x in rng.choice(n, 32, replace=False):
                        prog += [("f", s, int(x)), ("l", s, int(x)), ("a", s, int(x))]
                t = e.ops(prog, npush=32)
            else:
                prog = []
                for s in BASE:
                    for _ in range(PER):
                        x = int(rng.choice(pool[s])) if cond == "reusetgt" else int(tgt[s].pop())
                        ps = fixed[s] if cond == "fixedpush" else [psh[s].pop() for _ in range(NP)]
                        prog += [("f", s, x), ("l", s, x)]
                        prog += [("l", ps_s, i) for ps_s, i in ps]
                        prog += [("a", s, x)]
                t = e.ops(prog, npush=1)
            out.append(round(float((t > THR_L3_DRAM).mean()), 2))
            time.sleep(0.5)
    return out


def main():
    conds = sys.argv[1:] or ["fresh", "fixedpush", "reusetgt", "engine"]
    for c in conds:
        print(f"{c:10s} miss rate per sample {run(c)}", flush=True)


if __name__ == "__main__":
    main()
