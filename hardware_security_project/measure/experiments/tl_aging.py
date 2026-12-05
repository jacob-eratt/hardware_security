"""Tiger Lake L3 keep/drop counter: does other traffic age the counter toward the threshold?

tl_follower_reuse.py: any follower traffic wipes the keep margin; tl_weights.py: follower traffic
alone never flips to drop. Hypothesis: the counter is aged (e.g. halved every so many accesses)
toward the threshold, and only leader evidence crosses it. Both sides, after N untimed follower
trials (N = 0, 10, 20, 40, 80, 160; ~30 L3 misses each):
  keep side: warm-up (first hits saturate keep), N trials, ladder of [16 fresh leader lines + 4 timed
             follower trials] -> fresh lines to flip to drop
  drop side: 2000 fresh leader lines (saturate drop), N trials, ladder of [1 chain item (29 first
             hits on leader lines) + 4 timed follower trials] -> chain items to flip to keep;
             also the drop rate of 8 timed trials right after the N trials (still drop?)

    python tl_aging.py [reps]
Writes tl_aging.json.
"""
import json
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine
from tl_counter import THR
from tl_counter2 import P
from tl_firsthit import Chain

NS = [0, 10, 20, 40, 80, 160]


def first_cross(d, up):
    roll = np.convolve(d, np.ones(3) / 3, "valid")
    idx = np.where(roll >= 0.5)[0] if up else np.where(roll < 0.5)[0]
    return int(idx[0]) if len(idx) else None


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    rng = np.random.default_rng(181)
    out = []
    with L3Engine() as e:
        n = e.npages * 8
        jobs = [(side, N) for side in ("keep", "drop") for N in NS]
        for r in range(reps):
            for i in rng.permutation(len(jobs)):
                side, N = jobs[i]
                p = P(rng, n)
                if side == "keep":
                    prog = p.warm() + p.ftrials(48, timed=False) + p.ftrials(N, timed=False)
                    for _ in range(60):
                        prog += p.fresh(16) + p.ftrials(4)
                    d = (e.ops(prog, npush=1) >= THR)[-240:].reshape(60, 4).mean(1)
                    k = first_cross(d, up=True)
                    val, after = (k * 16 if k is not None else 1000), None
                else:
                    ch = Chain(p)
                    for _ in range(len(p.pool_l2)):
                        ch.item()
                    prog = [("l", s, x) for g in ch.prev.values() for s, x in g]   # groups into L2/L3
                    prog += p.ftrials(48, timed=False) + p.fresh(2000) + p.ftrials(N, timed=False) + p.ftrials(8)
                    for _ in range(60):
                        prog += ch.item() + p.ftrials(4)
                    t = e.ops(prog, npush=1) >= THR
                    after = float(t[-248:-240].mean())
                    d = t[-240:].reshape(60, 4).mean(1)
                    k = first_cross(d, up=False)
                    val = k if k is not None else 1000
                out.append({"side": side, "N": N, "val": val, "after": after, "ladder": d.tolist()})
                extra = f"  drop rate right after: {after:.2f}" if after is not None else ""
                unit = "fresh lines to drop" if side == "keep" else "chain items to keep"
                print(f"rep {r} {side} N={N:3d}: {val if val < 1000 else '>max'} {unit}{extra}   "
                      f"{''.join('x' if v >= .5 else '.' for v in d)}", flush=True)
    json.dump(out, open("tl_aging.json", "w"))
    for side in ("keep", "drop"):
        print(side, "  ".join(f"N={N}: {int(np.median([o['val'] for o in out if o['side'] == side and o['N'] == N]))}" for N in NS))


if __name__ == "__main__":
    main()
