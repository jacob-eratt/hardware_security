"""Tiger Lake L3 keep/drop: which A-set traffic pattern pushes followers to drop, and what pulls back?

tl_duel_dose: 29 fresh loads in ONE A set (per item) interleaved with follower trials -> drop.
tl_duel_gap: the same number of loads scattered over random A sets -> mostly keep.
Interleaved streams, 40 blocks of [32 timed follower trials + 4 A items]; A item kinds:
  conc29 : 29 fresh lines in one A set (overflows its L2 set and its L3 sets)
  conc12 : 12 fresh lines in one A set (fits the L2 set's 20 ways)
  scat29 : 29 fresh lines, each in a random A set
  reuse29: 29 lines in one A set from a fixed group per set (re-used, hit after the first pass)
Then recovery from saturated drop, with follower traffic WITHOUT re-reads (noread) or WITH
re-reads (timed trials), probed by 16 timed trials after each 4-block chunk.
"""
import numpy as np

from cpl.data.l3_engine import L3Engine

FLIPS = (0x400, 0x800, 0xC00)
THR = 160
S = np.arange(4096)
IS_A = (((S >> 5) & 31) == (S & 31)) & ((S & 2) == 0)
A_SETS, REST = S[IS_A], S[~IS_A]


def ftrials(rng, n, k, reread=True):
    prog = []
    for s in rng.choice(REST, k):
        s, x = int(s), int(rng.integers(n))
        prog += [("f", s, x), ("l", s, x)]
        prog += [("l", s ^ int(rng.choice(FLIPS)), int(i)) for i in rng.integers(n, size=28)]
        if reread:
            prog += [("a", s, x)]
    return prog


def a_item(rng, n, kind, fixed):
    s = int(rng.choice(A_SETS))
    if kind == "conc29":
        return [("l", s, int(i)) for i in rng.integers(n, size=29)]
    if kind == "conc12":
        return [("l", s, int(i)) for i in rng.integers(n, size=12)]
    if kind == "scat29":
        return [("l", int(a), int(i)) for a, i in zip(rng.choice(A_SETS, 29), rng.integers(n, size=29))]
    if s not in fixed:
        fixed[s] = [int(i) for i in rng.integers(n, size=29)]
    return [("l", s, i) for i in fixed[s]]


def stream(e, rng, n, kind, blocks=40, fixed=None):
    prog = []
    for _ in range(blocks):
        prog += ftrials(rng, n, 32)
        for _ in range(4):
            prog += a_item(rng, n, kind, fixed if fixed is not None else {})
    d = (e.ops(prog, npush=1) >= THR).reshape(blocks, 32).mean(1)
    return d


def main():
    rng = np.random.default_rng(41)
    with L3Engine() as e:
        n = e.npages * 8
        fixed = {}
        for rep in range(2):
            for kind in ("conc29", "conc12", "scat29", "reuse29"):
                e.ops(ftrials(rng, n, 1500), npush=1)                    # settle to keep
                d = stream(e, rng, n, kind, fixed=fixed)
                print(f"rep {rep} {kind:7s}: follower drop 2nd half {d[20:].mean():.2f}   "
                      f"blocks {' '.join(f'{v:.1f}' for v in d)}", flush=True)
        for rep in range(2):
            for mode in ("noread", "timed"):
                stream(e, rng, n, "conc29", blocks=16)                    # saturate drop
                row = []
                for _ in range(8):
                    e.ops(ftrials(rng, n, 4 * 32, reread=(mode == "timed")), npush=1)
                    row.append(float((e.ops(ftrials(rng, n, 16), npush=1) >= THR).mean()))
                print(f"rep {rep} recover via {mode:6s}: probe after each 128 trials {' '.join(f'{v:.2f}' for v in row)}", flush=True)


if __name__ == "__main__":
    main()
