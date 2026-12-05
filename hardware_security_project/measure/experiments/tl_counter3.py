"""Tiger Lake L3 keep/drop sampler: two-sided counter ladder (timing-based, one engine call per run).

tl_counter2.py: spread reuse in the leader sets (fixed lines of many leader sets, each revisited
rarely) is the keep evidence; fresh never-reused lines are the drop evidence; without our own leader
traffic the mode follows background traffic. So both directions are driven explicitly:
  down: warm pool, 232 fresh lines (drop), then a ladder of [1 spread item (29 pool lines of one
        leader set) + 4 timed follower trials]; flip = first step whose 3-step rolling drop < 0.5
  up  : warm pool, S spread items (S = 10, 40, 160) with 4 follower trials after each, then a ladder
        of [16 fresh lines + 4 timed follower trials]; flip = rolling drop >= 0.5. Also reports
        whether keep held at the end of the S phase.

    python tl_counter3.py [reps]
Writes tl_counter3.json.
"""
import json
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine
from tl_counter import THR
from tl_counter2 import P


def spread1(p):
    s = int(p.rng.choice(p.pool_sets))
    return [("l", s, x) for x in p.pool[s]]


def flip_at(d, up):
    r = np.convolve(d, np.ones(3) / 3, "valid")
    idx = np.where(r >= 0.5)[0] if up else np.where(r < 0.5)[0]
    return int(idx[0]) if len(idx) else None


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    rng = np.random.default_rng(121)
    out = []
    with L3Engine() as e:
        n = e.npages * 8
        for r in range(reps):
            jobs = [("down", 0)] + [("up", s) for s in (10, 40, 160)]
            for i in rng.permutation(len(jobs)):
                kind, S = jobs[i]
                p = P(rng, n)
                prog = p.warm() + p.ftrials(48, timed=False)
                if kind == "down":
                    prog += p.fresh(232) + p.ftrials(8)
                    for _ in range(80):
                        prog += spread1(p) + p.ftrials(4)
                    d = (e.ops(prog, npush=1) >= THR).astype(float)
                    pre, lad = d[:8].mean(), d[8:].reshape(80, 4).mean(1)
                    f = flip_at(lad, up=False)
                    msg = f"start drop {pre:.2f}, keep after {f} spread items ({f * 29 if f is not None else '-'} pool loads)"
                else:
                    for _ in range(S):
                        prog += spread1(p) + p.ftrials(4)
                    for _ in range(60):
                        prog += p.fresh(16) + p.ftrials(4)
                    d = (e.ops(prog, npush=1) >= THR).astype(float)
                    hold, lad = d[:4 * S].reshape(S, 4).mean(1), d[4 * S:].reshape(60, 4).mean(1)
                    f = flip_at(lad, up=True)
                    msg = (f"keep phase drop (last 5 items) {hold[-5:].mean():.2f}, "
                           f"drop after {f * 16 if f is not None else '>960'} fresh lines")
                    pre = hold[-5:].mean()
                out.append({"kind": kind, "S": int(S), "flip": f, "pre": float(pre), "ladder": lad.tolist()})
                print(f"rep {r} {kind:4s} S={int(S):3d}: {msg}   {''.join('x' if v >= .5 else '.' for v in lad)}", flush=True)
    json.dump(out, open("tl_counter3.json", "w"))


if __name__ == "__main__":
    main()
