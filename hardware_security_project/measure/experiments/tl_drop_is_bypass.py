"""Tiger Lake L3: in 'drop' mode, is the L2 victim really not stored, or stored at the lowest priority
and then evicted by our own pushers?

tl_flip_check.py: PA bit 17 is NOT in the L3 set index, so pushers with index ^ 0x800 land in the
target's own set (same slice), while ^0x400 / ^0xC00 do not. All keep/drop trials so far used all
three flips. Here, in one engine call per case, follower trials with pushers restricted to
  safe : ^0x400 and ^0xC00 only (never the target's set)
  same : ^0x800 only (same set if same slice)
  all  : the usual mix
are interleaved with fresh leader lines (4 items of 29 per 32 trials: drop mode) or not (keep mode).
If 'safe' trials are kept in drop mode, drop mode is low-priority insertion (BRRIP-like), not bypass.

    python tl_drop_is_bypass.py [reps]
"""
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine
from tl_counter import THR, REST
from tl_counter2 import P

FL = {"safe": (0x400, 0xC00), "same": (0x800,), "all": (0x400, 0x800, 0xC00)}


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    rng = np.random.default_rng(261)
    with L3Engine() as e:
        n = e.npages * 8
        for r in range(reps):
            for mode in ("drop", "keep"):
                p = P(rng, n)
                prog, kinds = p.ftrials(48, timed=False), []
                for _ in range(30):
                    for kind in rng.permutation(["safe", "same", "all"] * 10):
                        s, x = int(rng.choice(REST)), int(rng.integers(n))
                        prog += [("f", s, x), ("l", s, x)]
                        prog += [("l", s ^ int(rng.choice(FL[kind])), int(i)) for i in rng.integers(n, size=28)]
                        prog += [("a", s, x)]
                        kinds.append(kind)
                    if mode == "drop":
                        prog += p.fresh(4 * 29)
                lat = e.ops(prog, npush=1).astype(int)
                t = lat >= THR
                kinds = np.array(kinds)
                print(f"rep {r} {mode} mode: dropped  " + "  ".join(f"{k} {t[kinds == k][60:].mean():.2f}" for k in FL), flush=True)
                for k in FL:
                    v = lat[kinds == k][60:]
                    print(f"      {k:4s} latency: L2-like (<80) {(v < 80).mean():.2f}  L3-like (80-159) {((v >= 80) & (v < THR)).mean():.2f}  "
                          f"DRAM-like {(v >= THR).mean():.2f}", flush=True)


if __name__ == "__main__":
    main()
