"""Tiger Lake L3 keep/drop sampler: does the keep margin decay with time or with other traffic?

tl_firsthit.py margin: after warming (first hits saturate the counter toward keep) and 40 steps
without leader activity, ~0 fresh leader lines are needed to flip to drop; with a steady supply of
first hits the margin holds at ~256. Here, after the warm-up, one of:
  traffic-N : N untimed follower trials (each ~30 L3 accesses)
  spin-M    : M loads of one cached line (L1 hits, no L3 traffic), about as long as traffic-N
  nothing   : straight to the ladder
then a ladder of [16 fresh leader lines + 4 timed follower trials]; reports fresh lines to flip.
The time of each phase is estimated from separate calls (engine 'ms').

    python tl_decay.py [reps]
"""
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine
from tl_counter import THR
from tl_counter2 import P


def ladder(p):
    out = []
    for _ in range(60):
        out += p.fresh(16) + p.ftrials(4)
    return out


def flip(t):
    d = (t[-240:] >= THR).reshape(60, 4).mean(1)
    roll = np.convolve(d, np.ones(3) / 3, "valid")
    idx = np.where(roll >= 0.5)[0]
    return (int(idx[0]) * 16 if len(idx) else 1000), d


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    rng = np.random.default_rng(151)
    with L3Engine() as e:
        n = e.npages * 8
        # timing calibration: ms per follower trial and per spin op
        p = P(rng, n)
        e.ops(p.ftrials(200, timed=False), npush=1)
        ms_tr = e.cmd(f"ops 1 {e.dir / 'prog.txt'} {e.dir / 'prog.out'}").get("ms", 0) / 200
        s0 = int(p.pool_sets[0]); x0 = p.pool[s0][0]
        e.ops([("l", s0, x0)] * 100000, npush=1)
        ms_sp = e.cmd(f"ops 1 {e.dir / 'prog.txt'} {e.dir / 'prog.out'}").get("ms", 0) / 100000
        print(f"calibration: {ms_tr * 1000:.1f} us per follower trial, {ms_sp * 1e6:.1f} ns per spin op", flush=True)
        res = {}
        for r in range(reps):
            jobs = ["nothing"] + [f"traffic-{k}" for k in (40, 160, 640)] + [f"spin-{k}" for k in (40, 160, 640)]
            for j in rng.permutation(jobs):
                p = P(rng, n)
                prog = p.warm() + p.ftrials(48, timed=False)
                if j.startswith("traffic"):
                    prog += p.ftrials(int(j.split("-")[1]), timed=False)
                elif j.startswith("spin"):
                    k = int(j.split("-")[1])
                    m = int(k * ms_tr / max(ms_sp, 1e-9))
                    s0 = int(p.pool_sets[0]); x0 = p.pool[s0][0]
                    prog += [("l", s0, x0)] * m
                f, d = flip(e.ops(prog + ladder(p), npush=1))
                res.setdefault(j, []).append(f)
                print(f"rep {r} {j:12s}: drop after {f if f < 1000 else '>960'} fresh lines   "
                      f"{''.join('x' if v >= .5 else '.' for v in d)}", flush=True)
        for j, v in sorted(res.items()):
            print(f"{j:12s}: median {int(np.median(v))}  all {v}")


if __name__ == "__main__":
    main()
