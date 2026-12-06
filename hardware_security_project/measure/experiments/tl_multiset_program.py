"""Tiger Lake L3: realistic test. Random programs over several leader and follower sets at once; the
keep/drop mode is driven only by the program's own leader-set traffic (no separate driver).

Per program: 3 leader and 6 follower exact sets (distinct L2 sets), a pool of 16 lines per set. Each
step is one timed access to one target set (leader with probability 0.3) followed by 28 pusher loads
in the target's L2 set (index ^0x400 / ^0xC00). Follower targets: fresh pusher lines (follower sets,
no effect on the mode). Leader targets: pushers are leader lines, drawn from a reusable pool of 64
lines per flip (all-fresh pushers keep the cache in drop mode: a first pilot gave ~7% follower hits);
they are recorded and simulated by the hand model. Phases of 40-150 steps:
  reuse  : every target from its pool
  stream : leader targets get new lines (never reused), followers from their pools
  mixed  : leader targets new lines with probability 0.5
Records per program: target index, set key, line, leader flag, phase and latency per step, in
tl_multiset_raw/prog_XXXX.npz. Then scores the hand-written model (tl_policy_model + tl_counter_fit
counter), without and with past outcomes, and the "always keep" rule.

    python tl_multiset_program.py record [programs] [steps]
      env OUT=dir, SEED=, PFRESH=0,0.05,0.2,0.5,1 (per program, the share of leader-target pushers that are
      new lines instead of the reusable pool: drives the keep/drop mode; default 0 = as before)
    KIND=tl2 python tl_multiset_program.py eval   (in-set rule, default tl)
"""
import glob
import os
import sys

import numpy as np

THR = 160
SAFE = (0x400, 0xC00)
NPUSH_PER = 28
OUT = os.environ.get("OUT", "tl_multiset_raw")   # recording directory
KIND = os.environ.get("KIND", "tl")              # in-set rule of tl_policy_model: tl or tl2


def record(nprog, steps):
    from cpl.data.l3_engine import L3Engine, set_of
    from tl_counter import A_SETS, REST
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(int(os.environ.get("SEED", "1205")))
    pfresh_list = [float(v) for v in os.environ.get("PFRESH", "0").split(",")]
    with L3Engine(buf_mb=1024) as e:
        n = e.npages * 8
        for k in range(nprog):
            f = f"{OUT}/prog_{k:04d}.npz"
            if os.path.exists(f):
                continue
            while True:                                    # targets in distinct L2 sets
                tl = [int(x) for x in rng.choice(A_SETS, 3, replace=False)]
                tf = [int(x) for x in rng.choice(REST, 6, replace=False)]
                T = tl + tf
                if len({t & 0x3FF for t in T}) == len(T):
                    break
            info = {}
            for t in T:
                g = set_of(e.phys(t, np.arange(n)))
                g0 = int(g[int(rng.integers(n))])
                grp = rng.permutation(np.where(g == g0)[0])
                info[t] = {"g0": g0, "pool": [int(x) for x in grp[:16]], "fresh": [int(x) for x in grp[16:]],
                           "push": {fl: [int(x) for x in rng.permutation(n)] for fl in SAFE},
                           "ppool": {fl: [int(x) for x in rng.choice(n, 64, replace=False)] for fl in SAFE},
                           "pset": {fl: set_of(e.phys(t ^ fl, np.arange(n))) for fl in SAFE}}
            pfresh = float(rng.choice(pfresh_list))          # share of leader pushers that are new lines
            prog = [("f", t, x) for t in T for x in info[t]["pool"]]
            rec = []                                       # (target, line, leader, phase)
            pushrec = []                                   # leader-target pushers: (step, set key, line id)
            s = 0
            while s < steps:
                kind = int(rng.choice(3, p=[0.4, 0.4, 0.2]))
                for _ in range(int(rng.integers(40, 151))):
                    if s >= steps:
                        break
                    lead = rng.random() < 0.3
                    t = int(rng.choice(tl)) if lead else int(rng.choice(tf))
                    new = lead and (kind == 1 or (kind == 2 and rng.random() < 0.5))
                    x = info[t]["fresh"].pop() if new else int(rng.choice(info[t]["pool"]))
                    prog.append(("a", t, x))
                    for _p in range(NPUSH_PER):
                        fl = int(rng.choice(SAFE))
                        if lead and rng.random() >= pfresh:
                            y = int(rng.choice(info[t]["ppool"][fl]))
                            pushrec.append((s, int(info[t]["pset"][fl][y]), (t ^ fl) * 100000 + y))
                        else:
                            y = info[t]["push"][fl].pop()
                            if lead:                           # a new leader-set line (drop evidence)
                                pushrec.append((s, int(info[t]["pset"][fl][y]), (t ^ fl) * 100000 + y))
                        prog.append(("l", t ^ fl, y))
                    rec.append((t, x, int(lead), kind))
                    s += 1
            lat = e.ops(prog, npush=0).astype(np.uint16)
            r = np.array(rec, dtype=np.int64)
            pr = np.array(pushrec, dtype=np.int64).reshape(-1, 3)
            np.savez(f, target=r[:, 0], line=r[:, 1], leader=r[:, 2], phase=r[:, 3], lat=lat,
                     gset=np.array([info[t]["g0"] for t in r[:, 0]]),
                     push_step=pr[:, 0], push_set=pr[:, 1], push_line=pr[:, 2], pfresh=pfresh)
            hit = lat < THR
            print(f"program {k}: {len(rec)} steps, hit rate leader {hit[r[:, 2] == 1].mean():.3f} "
                  f"follower {hit[r[:, 2] == 0].mean():.3f}; follower by phase "
                  + " ".join(f"{nm} {hit[(r[:, 2] == 0) & (r[:, 3] == q)].mean():.3f}"
                             for q, nm in enumerate(("reuse", "stream", "mixed"))), flush=True)


def evaluate(feedback, up, down, always_keep=False):
    """Hand-written model over all programs, counter carried across programs in recording order."""
    from tl_policy_model import L3Set
    c = 0.5
    ok = {0: [0, 0], 1: [0, 0]}
    for f in sorted(glob.glob(f"{OUT}/prog_*.npz")):
        d = np.load(f)
        sets, unhit = {}, set()                            # unhit: leader lines from DRAM, not yet hit
        psets = {}                                         # leader pusher sets (by exact set key)
        pstep, pset_, pline = d["push_step"], d["push_set"], d["push_line"]
        j = 0
        for s_, (t, x, lead, h) in enumerate(zip(d["target"], d["line"], d["leader"], d["lat"] < THR)):
            key, x, lead = int(t), int(x), int(lead)
            S = sets.setdefault(key, L3Set(KIND))
            p = x in S
            ok[lead][0] += p == h; ok[lead][1] += 1
            hit = h if feedback else p                     # what the model goes on from here
            keep = always_keep or c >= 0.5
            if feedback and hit and not p:                 # present though the model lost it
                if None not in S.tag:
                    while 3 not in [g for x_, g in zip(S.tag, S.age) if x_ is not None]:
                        S.age = [min(3, g + 1) for g in S.age]
                    i = S.age.index(3)
                else:
                    i = S.tag.index(None)
                S.tag[i] = x; S.age[i] = 2
            if feedback and not hit and p:                 # gone though the model kept it
                i = S.tag.index(x); S.tag[i] = None; S.age[i] = 0
            if hit:
                S.lookup(x)
                if lead and x in unhit:
                    unhit.discard(x); c = min(1.0, c + up)
            else:
                if lead:
                    S.access(x); unhit.add(x); c = max(0.0, c - down)
                elif keep:
                    S.access(x)
            while j < len(pstep) and pstep[j] == s_:      # this step's leader pushers (untimed: model only)
                P = psets.setdefault(int(pset_[j]), L3Set(KIND)); y = ("p", int(pline[j]))
                if P.lookup(y):
                    if y in unhit:
                        unhit.discard(y); c = min(1.0, c + up)
                else:
                    P.access(y); unhit.add(y); c = max(0.0, c - down)
                j += 1
    tot = (ok[0][0] + ok[1][0]) / (ok[0][1] + ok[1][1])
    return tot, ok[1][0] / ok[1][1], ok[0][0] / ok[0][1]


def main():
    if sys.argv[1] == "record":
        record(int(sys.argv[2]) if len(sys.argv) > 2 else 40, int(sys.argv[3]) if len(sys.argv) > 3 else 600)
    else:
        from tl_counter_fit import BEST
        up, down = BEST[0], BEST[1]
        for nm, fb, ak in (("always keep (rule only)", False, True), ("hand model", False, False),
                           ("hand model + past outcomes", True, False), ("always keep + past outcomes", True, True)):
            tot, l, fo = evaluate(fb, up, down, ak)
            print(f"{nm:30s}: all {tot:.4f}  leader sets {l:.4f}  follower sets {fo:.4f}")


if __name__ == "__main__":
    main()
