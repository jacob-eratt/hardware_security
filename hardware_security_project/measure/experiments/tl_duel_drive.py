"""Tiger Lake L3 keep/drop: what traffic drives the follower mode?

tl_set_sweep / tl_duel_flip: 64 'group A' sets always keep L2 victims; all other sets switch
together between keep (~0% drop) and drop (~92%), over tens of trials. No fixed-drop second group
exists. Hypothesis: group A is a sampler. Hits on lines kept in A (keeping was useful) push the
followers toward keep, while fills in A that are never reused push toward drop.

Drives (each followed by a short follower probe):
  uselessA / uselessR : stream of fresh lines (loaded once, never reused) in A / non-A sets
  usefulA  / usefulR  : cycle repeatedly over a fixed working set of 32 lines per L2 set in
                        8 A / non-A L2 sets; 32 > 20 L2 ways, so each line falls out of L2 and
                        is re-read from L3 if kept
Probe: 48 trials on random non-A sets (fresh target and pushers), reported as the drop rate.

    python tl_duel_drive.py [reps]
"""
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine

FLIPS = (0x400, 0x800, 0xC00)
THR = 160
S = np.arange(4096)
IS_A = (((S >> 5) & 31) == (S & 31)) & ((S & 2) == 0)
A_SETS, REST = S[IS_A], S[~IS_A]


def probe(e, rng, n, k=48):
    prog = []
    for s in rng.choice(REST, k):
        s, x = int(s), int(rng.integers(n))
        prog += [("f", s, x), ("l", s, x)]
        prog += [("l", s ^ int(rng.choice(FLIPS)), int(i)) for i in rng.integers(n, size=28)]
        prog += [("a", s, x)]
    return float((e.ops(prog, npush=1) >= THR).mean())


def useless(rng, n, sets, k=12000):
    return [("l", int(s), int(x)) for s, x in zip(rng.choice(sets, k), rng.integers(n, size=k))]


def useful(rng, n, sets, k=12000):
    l2 = rng.choice(np.unique(sets & 0x3FF), 8, replace=False)       # 8 L2 sets inside the group
    ws = [(int(b ^ rng.choice((0, 0x400, 0x800, 0xC00))), int(rng.integers(n))) for b in l2 for _ in range(32)]
    prog = []
    while len(prog) < k:
        prog += [("l", s, x) for s, x in ws]
    return prog[:k], ws


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    rng = np.random.default_rng(4)
    with L3Engine() as e:
        n = e.npages * 8
        print(f"start             : follower drop {probe(e, rng, n):.2f}", flush=True)
        for r in range(reps):
            for name in ("uselessA", "usefulA", "uselessR", "usefulR", "usefulA", "uselessA"):
                sets = A_SETS if name.endswith("A") else REST
                if name.startswith("useless"):
                    e.ops(useless(rng, n, sets), npush=1)
                    extra = ""
                else:
                    prog, ws = useful(rng, n, sets)
                    t_prog = prog[-len(ws):]                 # time the last pass over the working set
                    e.ops(prog[:-len(ws)], npush=1)
                    t = e.ops([("a", s, x) for _, s, x in t_prog], npush=1)
                    extra = f"  (working set from L3: {float(((t > 80) & (t < THR)).mean()):.2f}, DRAM: {float((t >= THR).mean()):.2f})"
                p = [probe(e, rng, n, 16) for _ in range(3)]
                print(f"rep {r} {name:9s}: follower drop {' '.join(f'{v:.2f}' for v in p)}{extra}", flush=True)


if __name__ == "__main__":
    main()
