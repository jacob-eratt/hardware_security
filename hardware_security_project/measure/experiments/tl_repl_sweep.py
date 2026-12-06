"""Tiger Lake L3: does the insertion (replacement) policy differ between set groups? (DRRIP-style duel)

tl_repl.py: a dead line A0 inserted into one L3 set survives 6 later insertions ~70% of the time
(RRIP-like distant insertion). Here, for every per-slice index T (0..4095), in random order, with
the lines of each trial in one slice: flush A0..A5, insert them one by one (load + 28 pushers with
bit 16/17 flipped), time A0. Keep mode is held by first hits in leader sets (one chain item per 8
trials) so ordinary sets do not drop; 1 follower trial per 8 trials checks the mode.
A set group with a different insertion policy shows a different survival rate, consistently across
processes.

    python tl_repl_sweep.py [rounds] [seed]
Writes tl_repl_sweep_<seed>.npz: set, survived, round; mode checks.
"""
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine, slice_of
from tl_counter import THR, FLIPS, A_SETS, REST

M = 6


def main():
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    rng = np.random.default_rng(seed)
    rec_set, rec_surv, rec_round, modes = [], [], [], []
    with L3Engine() as e:
        n = e.npages * 8
        cand_slices = slice_of(e.phys(0, np.arange(n)))           # slice depends on set too: per set below
        up_prev = {}

        def upkeep():
            b = int(rng.choice(np.unique(A_SETS & 0x3FF)))
            g = [(int(b ^ rng.choice((0,) + FLIPS)), int(x)) for x in rng.integers(n, size=29)]
            out = [("l", a, x) for a, x in g] + ([("l", a, x) for a, x in up_prev[b]] if b in up_prev else [])
            up_prev[b] = g
            return out

        for r in range(rounds):
            order = rng.permutation(4096)
            for c0 in range(0, 4096, 512):
                prog, chunk, kinds = [], [], []
                for k, T in enumerate(order[c0:c0 + 512]):
                    T = int(T)
                    if k % 8 == 0:
                        prog += upkeep()
                        s, x = int(rng.choice(REST)), int(rng.integers(n))
                        prog += [("f", s, x), ("l", s, x)] + [("l", s ^ int(rng.choice(FLIPS)), int(i)) for i in rng.integers(n, size=28)] + [("a", s, x)]
                        kinds.append("mode")
                    sl = slice_of(e.phys(T, np.arange(n)))
                    same = np.where(sl == sl[int(rng.integers(n))])[0]
                    A = [int(a) for a in rng.choice(same, M, replace=False)]
                    prog += [("f", T, a) for a in A]
                    for a in A:
                        prog += [("l", T, a)] + [("l", T ^ int(rng.choice(FLIPS)), int(i)) for i in rng.integers(n, size=28)]
                    prog += [("a", T, A[0])]
                    kinds.append("t"); chunk.append(T)
                t = e.ops(prog, npush=1)
                kinds = np.array(kinds)
                rec_set += chunk; rec_surv += list(t[kinds == "t"] < THR); rec_round += [r] * len(chunk)
                modes += list(t[kinds == "mode"] >= THR)
            print(f"round {r}: survival {np.mean(rec_surv[-4096:]):.3f}, follower drop (mode check) {np.mean(modes[-512:]):.2f}", flush=True)
    np.savez(f"tl_repl_sweep_{seed}.npz", set=np.array(rec_set), surv=np.array(rec_surv), round=np.array(rec_round), modes=np.array(modes))


if __name__ == "__main__":
    main()
