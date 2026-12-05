"""Tiger Lake L3 keep/drop: does drop mode survive a gap between engine calls?

tl_duel_dose: A-set misses interleaved with follower trials hold drop mode, but A-set loads in a
SEPARATE call before a follower probe did not (tl_duel_drive), and block 0 of each new call often
reads keep. Here, per-trial follower results (1 = dropped) in the first 48 trials of a probe call:
  same-call  : 64 follower trials with 16 A loads after each 32 (drop held), then 48 more in the SAME call
  next-call  : same drive, probe in the NEXT call (Python gap of a few ms)
  sleep-X    : same drive, sleep X s, then probe
  aonly      : a call of 3000 A loads only, then the probe
Each case is preceded by follower-only trials, so it starts from keep.
"""
import time

import numpy as np

from cpl.data.l3_engine import L3Engine

FLIPS = (0x400, 0x800, 0xC00)
THR = 160
S = np.arange(4096)
IS_A = (((S >> 5) & 31) == (S & 31)) & ((S & 2) == 0)
A_SETS, REST = S[IS_A], S[~IS_A]


def ftrials(rng, n, k):
    prog = []
    for s in rng.choice(REST, k):
        s, x = int(s), int(rng.integers(n))
        prog += [("f", s, x), ("l", s, x)]
        prog += [("l", s ^ int(rng.choice(FLIPS)), int(i)) for i in rng.integers(n, size=28)]
        prog += [("a", s, x)]
    return prog


def aloads(rng, n, k):
    return [("l", int(s), int(x)) for s, x in zip(rng.choice(A_SETS, k), rng.integers(n, size=k))]


def drive(rng, n):
    return ftrials(rng, n, 32) + aloads(rng, n, 16 * 29) + ftrials(rng, n, 32) + aloads(rng, n, 16 * 29)


def fmt(d):
    return "".join("x" if v else "." for v in d)


def main():
    rng = np.random.default_rng(31)
    with L3Engine() as e:
        n = e.npages * 8
        for rep in range(2):
            for case in ("same-call", "next-call", "sleep-0.1", "sleep-1", "sleep-10", "aonly"):
                e.ops(ftrials(rng, n, 400), npush=1)                       # settle to keep
                if case == "same-call":
                    t = e.ops(drive(rng, n) + ftrials(rng, n, 48), npush=1)
                    d, pre = t[-48:] >= THR, t[:64] >= THR
                else:
                    if case == "aonly":
                        e.ops(aloads(rng, n, 3000), npush=1); pre = np.array([])
                    else:
                        pre = e.ops(drive(rng, n), npush=1) >= THR
                    if case.startswith("sleep"):
                        time.sleep(float(case.split("-")[1]))
                    d = e.ops(ftrials(rng, n, 48), npush=1) >= THR
                print(f"rep {rep} {case:9s}: drive {fmt(pre[-32:]) if len(pre) else '-' * 32}  probe {fmt(d)}", flush=True)


if __name__ == "__main__":
    main()
