"""Tiger Lake L3 keep/drop counter: weights of fresh leader lines, follower traffic and first hits.

The ladder's readout (4 timed follower trials per step) is itself follower traffic, which decays the
counter, so a flip after n steps mixes the fresh lines with the readout. After the warm-up (counter
saturated at keep), ladders that differ per step in:
  f   fresh leader lines per step (0, 16, 48)
  c   chain items per step (0 or 1: 29 new pool lines, and first hits on the previous 29 of that set)
Flip step n (3-step rolling drop >= 0.5). Model: n * (f*a + 4*b + c*k) = R, with a = 1 per fresh
line, b per follower trial, k per chain item (negative if it pushes toward keep), R = range from
saturated keep to the flip. Fitted by least squares over all runs.

    python tl_weights.py [reps]
"""
import json
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine
from tl_counter import THR
from tl_counter2 import P
from tl_firsthit import Chain

STEPS = 100
CONDS = [(0, 0), (16, 0), (48, 0), (16, 1), (48, 1)]


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    rng = np.random.default_rng(161)
    rows = []
    with L3Engine() as e:
        n = e.npages * 8
        for r in range(reps):
            for i in rng.permutation(len(CONDS)):
                f, c = CONDS[i]
                p = P(rng, n)
                ch = Chain(p)
                for _ in range(len(p.pool_l2)):          # start one chain group per pool L2 set
                    ch.item()
                prog = p.warm() + p.ftrials(48, timed=False)
                if c:
                    for b, g in ch.prev.items():
                        prog += [("l", s, x) for s, x in g]
                for _ in range(STEPS):
                    if f:
                        prog += p.fresh(f)
                    if c:
                        prog += ch.item()
                    prog += p.ftrials(4)
                d = (e.ops(prog, npush=1) >= THR)[-4 * STEPS:].reshape(STEPS, 4).mean(1)
                roll = np.convolve(d, np.ones(3) / 3, "valid")
                idx = np.where(roll >= 0.5)[0]
                k = int(idx[0]) if len(idx) else None
                rows.append({"f": f, "c": c, "n": k})
                print(f"rep {r} fresh/step={f:2d} chain/step={c}: flip at step {k if k is not None else '>' + str(STEPS)}   "
                      f"{''.join('x' if v >= .5 else '.' for v in d)}", flush=True)
    json.dump(rows, open("tl_weights.json", "w"))
    ok = [x for x in rows if x["n"]]
    # n*(f + 4b + c*k) = R  ->  f*n = R - 4b*n - k*c*n : linear in (R, b, k)
    A = np.array([[1.0, -4.0 * x["n"], -x["c"] * x["n"]] for x in ok])
    y = np.array([x["f"] * x["n"] for x in ok], dtype=float)
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    R, b, k = sol
    print(f"fit (units = one fresh leader line): range R = {R:.0f}, per follower trial b = {b:.1f}, "
          f"per chain item k = {k:.1f} (per first hit {k / 29:.2f})")
    for (f, c) in CONDS:
        v = [x["n"] for x in rows if x["f"] == f and x["c"] == c]
        print(f"  f={f:2d} c={c}: flip steps {v}")


if __name__ == "__main__":
    main()
