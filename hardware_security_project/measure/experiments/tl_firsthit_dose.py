"""Tiger Lake L3 keep/drop counter: how few first hits flip drop back to keep?

tl_aging.py: after 2000 fresh leader lines, one chain item (29 first hits) flipped to keep at once.
Setup: load every pool line once (inserted into the L3 when the next pool lines push it out of L2,
never hit), then a few follower trials, then F fresh leader lines (other L2 sets) to force drop,
then a ladder of [g first hits (reloads of unhit pool lines) + 4 timed follower trials].
First hits needed = g * (step of the flip). g = 1, 2, 4, 8, 16; F = 500, 2000.

    python tl_firsthit_dose.py [reps]
"""
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine
from tl_counter import THR
from tl_counter2 import P


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    rng = np.random.default_rng(191)
    res = {}
    with L3Engine() as e:
        n = e.npages * 8
        jobs = [(g, F) for g in (1, 2, 4, 8, 16) for F in (500, 2000)]
        for r in range(reps):
            for i in rng.permutation(len(jobs)):
                g, F = jobs[i]
                p = P(rng, n)
                lines = [(s, x) for s, xs in p.pool.items() for x in xs]
                order = rng.permutation(len(lines))
                prog = [("l",) + lines[j] for j in order]                 # one pass: insert, no hit
                prog += p.ftrials(48, timed=False) + p.fresh(F) + p.ftrials(8)
                # reload in the same order: the earliest-loaded lines are surely out of L2 by now
                steps = min(60, (len(lines) - 200) // g)
                for k in range(steps):
                    prog += [("l",) + lines[j] for j in order[k * g:(k + 1) * g]] + p.ftrials(4)
                t = e.ops(prog, npush=1) >= THR
                before = float(t[:8].mean())
                d = t[8:].reshape(steps, 4).mean(1)
                roll = np.convolve(d, np.ones(3) / 3, "valid")
                idx = np.where(roll < 0.5)[0]
                need = int(idx[0]) * g if len(idx) else None
                res.setdefault((g, F), []).append(need)
                print(f"rep {r} g={g:2d} F={F:4d}: drop before ladder {before:.2f}; keep after {need} first hits   "
                      f"{''.join('x' if v >= .5 else '.' for v in d)}", flush=True)
    for (g, F), v in sorted(res.items()):
        print(f"g={g:2d} F={F:4d}: {v}")


if __name__ == "__main__":
    main()
