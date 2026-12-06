"""Tiger Lake L3 keep/drop: is the mode updated at epoch boundaries?

tl_counter.py: fresh lines in leader sets do not flip the mode at once; it flips later, during
follower traffic. Hypothesis: evidence accumulates over an epoch of L3 accesses and the mode is set
at the epoch's end. Here: one long engine call of timed follower trials, with a burst of B fresh loads
in leader sets after every `gap`-th trial on alternate cycles. Every op is logged with a running count
of L2-missing accesses (loads of fresh lines + leader loads), so mode switch points can be located in
access counts and checked for a common period.

    python tl_epoch.py [trials] [gap] [burst] [seed]
Writes tl_epoch_<seed>.npz: per timed trial its drop flag and the access count at its re-read.
"""
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine

FLIPS = (0x400, 0x800, 0xC00)
THR = 160
S = np.arange(4096)
IS_A = (((S >> 5) & 31) == (S & 31)) & ((S & 2) == 0)
A_SETS, REST = S[IS_A], S[~IS_A]


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    gap = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    burst = int(sys.argv[3]) if len(sys.argv) > 3 else 400
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    rng = np.random.default_rng(seed)
    with L3Engine() as e:
        n = e.npages * 8
        prog, acc, at, bursts = [], 0, [], []
        for k in range(trials):
            if k % gap == 0 and (k // gap) % 2 == 1:
                bursts.append((k, acc))
                for s, x in zip(rng.choice(A_SETS, burst), rng.integers(n, size=burst)):
                    prog.append(("l", int(s), int(x))); acc += 1
            s, x = int(rng.choice(REST)), int(rng.integers(n))
            prog += [("f", s, x), ("l", s, x)]; acc += 1
            for i in rng.integers(n, size=28):
                prog.append(("l", s ^ int(rng.choice(FLIPS)), int(i))); acc += 1
            prog.append(("a", s, x)); acc += 1; at.append(acc)
        t = e.ops(prog, npush=1)
    d = t >= THR
    np.savez(f"tl_epoch_{seed}.npz", drop=d, acc=np.array(at), bursts=np.array(bursts))
    w = 25
    print(f"seed {seed}: overall drop {d.mean():.2f}; per {w} trials (| = burst):")
    line = ""
    bk = {b for b, _ in bursts}
    for i in range(0, trials, w):
        if any(i <= b < i + w for b in bk):
            line += "|"
        v = d[i:i + w].mean()
        line += " .:-=+*#%@"[min(9, int(v * 10))] if v > 0 else " "
    print(line, flush=True)


if __name__ == "__main__":
    main()
