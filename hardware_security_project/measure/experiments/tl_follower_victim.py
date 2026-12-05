"""Tiger Lake L3: eviction order inside a FOLLOWER set, with the keep/drop mode held fixed.

Same trial as tl_victim.py (clear with 24 fillers + clflush, insert A0..A11, optional reuse of A0,
insert X1..Xk, probe A0..A11), but in a follower set, and with one leader driver step before every
follower insertion so the mode stays put:
  keep : chain step in one leader set: load 29 new lines, then reload (timed) the previous step's 29.
         First L3 hits on leader lines = keep evidence. The reload hit rate is printed as a check.
  drop : 58 fresh leader lines (never reused) = drop evidence.
  lead : baseline, target is a leader set, no driver (leader sets always keep).
Each trial starts with 12 untimed driver steps. Runs with npush 0 (engine helper loads off).
Prints the gone rate of A0..A11 per condition, plus the hand-written leader rule's prediction.

    python tl_follower_victim.py [trials] [targets per mode]
Writes tl_follower_victim.json.
"""
import json
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine, set_of
from tl_counter import THR, A_SETS, REST
from tl_policy_model import L3Set   # leader in-set rule

SAFE = (0x400, 0xC00)
CONDS = [(k, None) for k in (0, 1, 2, 4, 8, 12, 16, 24)] + [(k, 0) for k in (4, 12)]
WARM = 12


def leader_rule_gone(k, reuse):
    """Leader rule prediction for the same trial (deterministic, set starts empty after the clear)."""
    seq = [("A", i) for i in range(12)] + ([("A", reuse)] if reuse is not None else []) + [("X", j) for j in range(k)]
    S = L3Set("tl")
    for x in seq:
        if not S.lookup(x):
            S.access(x)
    return np.array([0.0 if ("A", i) in S else 1.0 for i in range(12)])


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    ntarg = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    rng = np.random.default_rng(271)
    out = {}
    lead_l2 = np.unique(A_SETS & 0x3FF)
    with L3Engine() as e:
        n = e.npages * 8

        def ins(T, a):
            return [("l", T, a)] + [("l", T ^ int(rng.choice(SAFE)), int(i)) for i in rng.integers(n, size=28)]

        for mode in ("lead", "keep", "drop"):
            pool = A_SETS if mode == "lead" else REST[~np.isin(REST & 0x3FF, lead_l2)]
            for T in [int(t) for t in rng.choice(pool, ntarg, replace=False)]:
                sl = set_of(e.phys(T, np.arange(n)))
                k0 = int(sl[int(rng.integers(n))])
                same = np.where(sl == k0)[0]
                for k, reuse in CONDS:
                    prog, tags = [], []          # tags: one per timed op, 'r' chain reload / 'p' probe
                    chain = [int(rng.choice(A_SETS)), None]

                    def drive():
                        if mode == "keep":
                            new = [int(x) for x in rng.integers(n, size=29)]
                            prog.extend(("l", chain[0], x) for x in new)
                            if chain[1] is not None:
                                prog.extend(("a", chain[0], x) for x in chain[1]); tags.extend("r" * 29)
                            chain[1] = new
                        elif mode == "drop":
                            for _ in range(2):
                                sx = int(rng.choice(A_SETS))
                                prog.extend(("l", sx, int(x)) for x in rng.integers(n, size=29))

                    for _ in range(trials):
                        pick = [int(a) for a in rng.choice(same, 24 + 12 + k, replace=False)]
                        Z, A, X = pick[:24], pick[24:36], pick[36:]
                        for _w in range(WARM):
                            drive()
                        for z in Z:
                            drive(); prog += ins(T, z)
                        prog += [("f", T, z) for z in Z]
                        for a in A + ([A[reuse]] if reuse is not None else []) + X:
                            drive(); prog += ins(T, a)
                        prog += [("a", T, a) for a in A]; tags.extend("p" * 12)
                        prog += [("f", T, a) for a in pick]
                    lat = e.ops(prog, npush=0).astype(int)
                    tags = np.array(tags)
                    t = lat[tags == "p"].reshape(trials, 12)
                    gone = (t >= THR).mean(0)
                    rl = lat[tags == "r"]
                    chk = f"  chain reload hit {(rl < THR).mean():.2f}" if len(rl) else ""
                    pred = leader_rule_gone(k, reuse)
                    out[f"{mode}-T{T}-k{k}-r{reuse}"] = gone.tolist()
                    print(f"{mode} set {T:4d} k={k:2d} reuse={'-' if reuse is None else 'A0'}: gone "
                          f"{' '.join(f'{v:.2f}' for v in gone)}  total {gone.sum():5.2f} (rule {pred.sum():4.1f}){chk}", flush=True)
                    if (pred != (gone > 0.5)).any():
                        print(f"{'':30s}rule   {' '.join(f'{v:4.0f}' for v in pred)}", flush=True)
    json.dump(out, open("tl_follower_victim.json", "w"))


if __name__ == "__main__":
    main()
