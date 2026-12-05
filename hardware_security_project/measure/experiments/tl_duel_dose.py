"""Tiger Lake L3 keep/drop: dose response of follower drop to interleaved group-A activity.

One long program per condition: 48 blocks of [32 timed follower trials, then k A-set items].
Follower-only streams settle in keep; mixing A trials in brings drop mode. Conditions:
  kind=full      A item = full trial (flush x, load x, 28 fresh pushers, re-read x)
  kind=noreread  A item = flush x, load x, 28 fresh pushers (no re-read)
  kind=loads     A item = 29 loads of fresh lines in A sets (no flush, nothing re-read)
  kind=reread    A item = load x, 28 fresh pushers, re-read x (no flush)
Prints the follower drop rate over the second half of the program (after it settles).

    python tl_duel_dose.py
"""
import numpy as np

from cpl.data.l3_engine import L3Engine

FLIPS = (0x400, 0x800, 0xC00)
THR = 160
S = np.arange(4096)
IS_A = (((S >> 5) & 31) == (S & 31)) & ((S & 2) == 0)
A_SETS, REST = S[IS_A], S[~IS_A]


def pushers(rng, n, s):
    return [("l", s ^ int(rng.choice(FLIPS)), int(i)) for i in rng.integers(n, size=28)]


def a_item(rng, n, kind):
    s, x = int(rng.choice(A_SETS)), int(rng.integers(n))
    if kind == "loads":
        return [("l", s, int(i)) for i in rng.integers(n, size=29)]
    p = [("f", s, x)] if kind in ("full", "noreread") else []
    p += [("l", s, x)] + pushers(rng, n, s)
    if kind in ("full", "reread"):
        p += [("l", s, x)]
    return p


def run(e, rng, n, k, kind, blocks=48):
    prog = []
    for _ in range(blocks):
        for s in rng.choice(REST, 32):
            s, x = int(s), int(rng.integers(n))
            prog += [("f", s, x), ("l", s, x)] + pushers(rng, n, s) + [("a", s, x)]
        for _ in range(k):
            prog += a_item(rng, n, kind)
    d = (e.ops(prog, npush=1) >= THR).reshape(blocks, 32).mean(1)
    return d[blocks // 2:].mean(), d


def main():
    rng = np.random.default_rng(21)
    with L3Engine() as e:
        n = e.npages * 8
        for k in (0, 1, 4, 16, 64, 0):
            m, d = run(e, rng, n, k, "full")
            print(f"full     k={k:3d}: follower drop {m:.2f}   per block {' '.join(f'{v:.1f}' for v in d)}", flush=True)
        for kind in ("noreread", "loads", "reread", "full", "noreread", "loads", "reread"):
            run(e, rng, n, 0, "full")                                   # settle into keep first
            m, d = run(e, rng, n, 4, kind)
            print(f"{kind:8s} k=  4: follower drop {m:.2f}   per block {' '.join(f'{v:.1f}' for v in d)}", flush=True)


if __name__ == "__main__":
    main()
