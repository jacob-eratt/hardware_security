"""Tiger Lake L3: where does the randomness of follower sets come from?

Scenario (cleared exact set): fill A0..A11, then insert X1..X6, then probe A5..A11 and X1..X5.
The written-down rule (tl_policy_model) says: A0..A5 gone, everything else present. If a new line
is sometimes inserted at age 3 ("evict me next", as in bimodal RRIP with 1/32), Xi is the next
victim and A(i) survives one step longer: X missing together with A5 present. A random victim
among age-3 lines shows as A6..A10 missing instead.

Conditions (interleaved in random order, each engine call starts with a 40-step keep warm-up):
  set     : leader (always keeps) / follower
  counter : sat  = keep-driver step before every load (counter held at keep)
            nearK = 40 keep steps, then K fresh never-reused leader lines (K = 0..900: counter moved toward the
                   keep->drop switch, ~1000), no driver during the scenario   (follower only)
  xhist   : dead   = X loaded once, then pushed out of L2
            reused = X loaded, pushed out of L1 only (14 pushers), reloaded (an L2 hit, timed),
                     then pushed out of L2 (the L2 should not mark it dead)

    python tl_random_insert.py [trials per condition]      |  python tl_random_insert.py report
  EXP=2: leader / follower (sat) x reused / mixed (X1,3,5 reused in L2, X2,4,6 dead) / l3hit (X pushed
         into the L3, reloaded from it, pushed out again)   -> tl_random_insert2.npz
writes tl_random_insert.npz (per trial: condition, probe latencies, reload latencies)
"""
import os
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine, set_of
from tl_counter import THR, A_SETS, REST

SAFE = (0x400, 0xC00)
PROBE = [f"A{i}" for i in range(5, 12)] + [f"X{i}" for i in range(1, 7)]
NEARS = (0, 300, 600, 900)
CONDS = ([("leader", "sat", "dead"), ("leader", "sat", "reused"),
          ("follower", "sat", "dead"), ("follower", "sat", "reused")]
         + [("follower", f"near{k}", xh) for k in NEARS for xh in ("dead", "reused")])
if os.environ.get("EXP") == "2":            # round 2: mixed dead/reused X, and X hit in the L3
    CONDS = [(k, "sat", xh) for k in ("leader", "follower") for xh in ("reused", "mixed", "l3hit")]
NT = 8                                       # target sets per kind
L2LAT = 88                                   # below: still in L2 (L2 ~67-76, L3 ~100)


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    rng = np.random.default_rng(20261205)
    with L3Engine(buf_mb=1024) as e:
        n = e.npages * 8
        fresh_pool = rng.permutation(np.array(np.meshgrid(A_SETS, np.arange(n))).reshape(2, -1).T)
        fp = [0]
        DRV = int(rng.choice(A_SETS))
        chain = [None]

        def drive():
            new = [int(x) for x in rng.integers(n, size=29)]
            ops = [("l", DRV, x) for x in new] + ([("l", DRV, x) for x in chain[0]] if chain[0] else [])
            chain[0] = new
            return ops

        def fresh(k):
            out = [("l", int(s_), int(x)) for s_, x in fresh_pool[fp[0]:fp[0] + k]]
            fp[0] += k
            return out

        # several target sets per kind, so one odd set does not decide the result
        targets = {}
        for kind, pool in (("leader", A_SETS), ("follower", REST)):
            targets[kind] = []
            for T in rng.choice(pool, NT, replace=False):
                T = int(T)
                gs = set_of(e.phys(T, np.arange(n)))
                targets[kind].append((T, np.where(gs == int(gs[int(rng.integers(n))]))[0]))

        def push(T, k):
            return [("l", T ^ int(rng.choice(SAFE)), int(i)) for i in rng.integers(n, size=k)]

        order = [c for c in range(len(CONDS)) for _ in range(trials)]
        rng.shuffle(order)
        recs = []
        B = 24
        for b in range(0, len(order), B):
            batch = order[b:b + B]
            chain[0] = None
            prog = []
            for _ in range(40):
                prog += drive()
            nre, tgt = [], []
            for ci in batch:
                kind, ctr, xh = CONDS[ci]
                ti = int(rng.integers(NT))
                T, same = targets[kind][ti]
                tgt.append((ti, T))
                d = (lambda: drive()) if ctr == "sat" else (lambda: [])
                if ctr.startswith("near"):
                    chain[0] = None
                    for _ in range(40):
                        prog += drive()
                    prog += fresh(int(ctr[4:]))
                lines = [int(x) for x in rng.choice(same, 24 + 18, replace=False)]
                Z, A, X = lines[:24], lines[24:36], lines[36:42]
                for z in Z:                                  # clear the set
                    prog += d() + [("l", T, z)] + push(T, 28)
                prog += [("f", T, z) for z in Z]
                for a in A:
                    prog += d() + [("l", T, a)] + push(T, 28)
                for x in X:
                    xi = X.index(x)
                    if xh == "dead" or (xh == "mixed" and xi % 2 == 1):
                        prog += d() + [("l", T, x)] + push(T, 28)
                    elif xh == "l3hit":                  # into L3, then an L3 hit (timed), then out of L2 again
                        prog += d() + [("l", T, x)] + push(T, 28) + [("a", T, x)] + push(T, 28)
                    else:
                        prog += d() + [("l", T, x)] + push(T, 14) + [("a", T, x)] + push(T, 56)
                nre.append({"reused": 6, "l3hit": 6, "mixed": 3}.get(xh, 0))
                nm = dict(zip([f"A{i}" for i in range(12)] + [f"X{i}" for i in range(1, 7)], A + X))
                prog += [("a", T, nm[p]) for p in PROBE] + [("f", T, a) for a in A + X]
            lat = e.ops(prog, npush=0)
            o = 0
            for pos, (ci, k, (ti, T)) in enumerate(zip(batch, nre, tgt)):
                rl = lat[o:o + k]; o += k
                pl = lat[o:o + len(PROBE)]; o += len(PROBE)
                recs.append((ci, pl, np.pad(rl, (0, 6 - k), constant_values=0), ti, T, pos))
            assert o == len(lat), (o, len(lat))
            if (b // B) % 10 == 0:
                print(f"batch {b // B + 1}/{(len(order) + B - 1) // B}", flush=True)
        cond = np.array([r[0] for r in recs]); probe = np.array([r[1] for r in recs]); rel = np.array([r[2] for r in recs])
        ti = np.array([r[3] for r in recs]); tk = np.array([r[4] for r in recs]); pos = np.array([r[5] for r in recs])
        np.savez("tl_random_insert2.npz" if os.environ.get("EXP") == "2" else "tl_random_insert.npz", cond=cond, probe=probe, reload=rel, target=ti, tkey=tk, pos=pos)
        report(cond, probe, rel, ti, tk, pos)


def report(cond, probe, rel, ti=None, tk=None, pos=None):
    pres = probe < THR
    print(f"present share per probed line (rule: A5 0, others 1); {'  '.join(PROBE)}")
    print(f"probes at L2 latency (< {L2LAT}): {(probe < L2LAT).mean():.4f}")
    for ci, c in enumerate(CONDS):
        m = cond == ci
        if not m.any():
            continue
        p = pres[m].mean(0)
        xs = pres[m][:, 7:12]                                # X1..X5
        a5 = pres[m][:, 0]
        xmiss = 1 - xs.mean()
        both = ((~xs).any(1) & a5).mean()
        r = rel[m]
        rinfo = f" reload lat median {np.median(r[r > 0]):.0f}" if (r > 0).any() else ""
        print(f"{'/'.join(c):26s} n={m.sum():4d} X missing {xmiss:.3f}  A5 present {a5.mean():.3f}  "
              f"(X missing & A5 present {both:.3f})  A6-A10 missing {1 - pres[m][:, 1:6].mean():.3f}  "
              f"A11 missing {1 - pres[m][:, 6].mean():.3f}  X6 missing {1 - pres[m][:, 12].mean():.3f}{rinfo}")
        print("    " + " ".join(f"{v:.2f}" for v in p))
        if c[2] == "mixed":
            xp = pres[m][:, 7:13]
            ev = ~xp[:, 0::2].any(1)                         # every reused X (1,3,5) missing
            print(f"    mixed: trials with all reused X missing {ev.mean():.3f}; in those, dead X (2,4,6) present "
                  f"{xp[ev][:, 1::2].mean() if ev.any() else float('nan'):.3f}; all dead X missing {(~xp[:, 1::2].any(1)).mean():.3f}")

    if ti is None:
        return
    xall = ~pres[:, 7:13].any(1)                             # trial with every X missing
    print("trials with ALL X1..X6 missing, per target set (index 0-7) and condition")
    for ci, c in enumerate(CONDS):
        m = cond == ci
        row = []
        for t in range(NT):
            mt = m & (ti == t)
            row.append(f"{xall[mt].mean():.2f}/{mt.sum():3d}" if mt.any() else "  -   ")
        print(f"  {'/'.join(c):26s} " + " ".join(row))
    kinds = np.array([CONDS[c][0] for c in cond])
    for kind in ("leader", "follower"):
        keys = sorted({int(k) for k in tk[kinds == kind]})
        print(f"  {kind} set keys by index: {[hex(k) for k in keys]}")
    fs = np.array([CONDS[c][1] == "sat" and CONDS[c][0] == "follower" for c in cond])
    for xh in ("dead", "reused"):
        m = fs & np.array([CONDS[c][2] == xh for c in cond])
        print(f"  follower/sat/{xh}: all-X-missing by position in engine call (0-7, 8-15, 16-23): "
              + " ".join(f"{xall[m & (pos // 8 == q)].mean():.3f}" for q in range(3)))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "report":
        d = np.load(sys.argv[2] if len(sys.argv) > 2 else "tl_random_insert.npz")
        report(d["cond"], d["probe"], d["reload"], d["target"], d["tkey"], d["pos"])
    else:
        main()
