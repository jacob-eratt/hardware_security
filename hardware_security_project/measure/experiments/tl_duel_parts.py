"""Tiger Lake L3 keep/drop: which part of a trial in a group-A set pushes followers to drop?

In tl_set_sweep, follower drop rises from 0.33 to 0.50 right after a trial in a group-A set and
decays over ~48 trials; plain fresh loads or reused hits in A sets (tl_duel_drive) do nothing.
A trial = flush x, load x, 28 fresh pushers (same L2 set), timed re-read x. Drives, 300 trials in
A sets each, with one part changed:
  full      : the trial as in the sweep
  noflush   : no clflush (x is a fresh line anyway)
  noreread  : no re-read of x
  flushkept : load x, pushers, then clflush x while it sits in L3 (no re-read)
  rest_full : full trials in NON-A sets (control)
Each drive is followed by 3 short follower probes (16 trials each). The order is repeated.

    python tl_duel_parts.py [reps]
"""
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine

FLIPS = (0x400, 0x800, 0xC00)
THR = 160
S = np.arange(4096)
IS_A = (((S >> 5) & 31) == (S & 31)) & ((S & 2) == 0)
A_SETS, REST = S[IS_A], S[~IS_A]


def trial(rng, n, s, flush=True, reread=True, flush_after=False, timed=False):
    x = int(rng.integers(n))
    p = [("f", s, x)] if flush else []
    p += [("l", s, x)]
    p += [("l", s ^ int(rng.choice(FLIPS)), int(i)) for i in rng.integers(n, size=28)]
    if reread:
        p += [("a" if timed else "l", s, x)]
    if flush_after:
        p += [("f", s, x)]
    return p


def probe(e, rng, n, k=16):
    prog = []
    for s in rng.choice(REST, k):
        prog += trial(rng, n, int(s), timed=True)
    return float((e.ops(prog, npush=1) >= THR).mean())


DRIVES = {
    "full": dict(),
    "noflush": dict(flush=False),
    "noreread": dict(reread=False),
    "flushkept": dict(reread=False, flush_after=True),
    "rest_full": dict(),
}


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    rng = np.random.default_rng(8)
    with L3Engine() as e:
        n = e.npages * 8
        for r in range(reps):
            for name, kw in DRIVES.items():
                sets = REST if name.startswith("rest") else A_SETS
                prog = []
                for s in rng.choice(sets, 300):
                    prog += trial(rng, n, int(s), **kw)
                e.ops(prog, npush=1)
                p = [probe(e, rng, n) for _ in range(3)]
                print(f"rep {r} {name:9s}: follower drop {' '.join(f'{v:.2f}' for v in p)}", flush=True)


if __name__ == "__main__":
    main()
