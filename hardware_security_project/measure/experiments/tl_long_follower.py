"""Tiger Lake L3: long programs with many L3 hits, leader vs follower set (counter held at keep).

Each program: a pool of M lines (M in 13, 16, 20, 24) in one exact set, 240 steps; a step accesses one
pool line (60% one of the 4 most recent other lines, else uniform), timed, then 28 safe pushers.
Every program runs RUNS times in a leader set and RUNS times in a follower set, each run from a
cleared set with fresh physical lines; a keep-driver step (29 new + 29 reloaded leader lines) comes
before every access in both, so the two differ only in the target set.

    python tl_long_follower.py record [programs] [runs]     -> tl_long_follower.npz
    python tl_long_follower.py eval [npz]
    FSETS=0x2c7,...: follower runs only in these set keys (default: 6 random); OUT=file.npz
    SEED=, POOLS=13,16,...(<= 32), PATTERNS=local,uniform,scan,mixed (cycled over programs)
    PUSH=56: pushers after each access (default 28; 28 leave ~7% of back-to-back reuses in the L2)
Eval: per access, the written-down rule (tl_policy_model) without and with state corrected from
past outcomes; run-to-run disagreement; and every "lost" event (rule with corrected state says
present, measured missing) with the line's history.
"""
import os
import sys

import numpy as np

THR = 160
SAFE = (0x400, 0xC00)
STEPS = 240
POOLS = tuple(int(v) for v in os.environ.get("POOLS", "13,16,20,24").split(","))
NPUSHERS = int(os.environ.get("PUSH", "28"))   # L2 pushers after each access


PATTERNS = os.environ.get("PATTERNS", "local").split(",")


def gen_program(rng, M, pat="local"):
    """local: 60% one of the 4 most recent other lines, else uniform; uniform; scan: a hot set of
    3-6 lines (50%) mixed with sweeps through the other lines in order; mixed: segments of 20-60
    steps, each local / uniform / scan."""
    seq, recent = [], []
    hot = [int(x) for x in rng.choice(M, int(rng.integers(3, 7)), replace=False)]
    cold = [x for x in range(M) if x not in hot]
    ptr = int(rng.integers(len(cold)))
    seg, segpat = 0, pat
    for _ in range(STEPS):
        if pat == "mixed":
            if seg == 0:
                segpat, seg = str(rng.choice(["local", "uniform", "scan"])), int(rng.integers(20, 61))
            seg -= 1
        p_ = segpat
        if p_ == "local" and recent and rng.random() < 0.6:
            x = int(rng.choice(recent[-4:]))
        elif p_ == "scan":
            if rng.random() < 0.5:
                x = int(rng.choice(hot))
            else:
                x = cold[ptr % len(cold)]; ptr += 1
        else:
            x = int(rng.integers(M))
        seq.append(x)
        recent = [r for r in recent if r != x] + [x]
    return seq


def record(nprog, runs):
    from cpl.data.l3_engine import L3Engine, set_of
    from tl_counter import A_SETS, REST
    rng = np.random.default_rng(int(os.environ.get("SEED", "1207")))
    progs, lats, kinds, pools, pats = [], [], [], [], []
    with L3Engine(buf_mb=1024) as e:
        n = e.npages * 8
        DRV = int(rng.choice(A_SETS))
        chain = [None]

        def drive():
            new = [int(x) for x in rng.integers(n, size=29)]
            ops = [("l", DRV, x) for x in new] + ([("l", DRV, x) for x in chain[0]] if chain[0] else [])
            chain[0] = new
            return ops

        def push(T, k=NPUSHERS):
            return [("l", T ^ int(rng.choice(SAFE)), int(i)) for i in rng.integers(n, size=k)]

        tsets = {}
        for kind, pool in (("leader", A_SETS), ("follower", REST)):
            tsets[kind] = []
            fixed = [int(v, 16) for v in os.environ.get("FSETS", "").split(",") if v] if kind == "follower" else []
            for T in (fixed * 6)[:6] if fixed else rng.choice(pool, 6, replace=False):
                T = int(T)
                while (T & 0x3FF) == (DRV & 0x3FF):
                    T = int(rng.choice(pool))
                gs = set_of(e.phys(T, np.arange(n)))
                tsets[kind].append((T, gs))
        for p in range(nprog):
            M = POOLS[p % len(POOLS)]
            pat = PATTERNS[(p // len(POOLS)) % len(PATTERNS)]
            seq = gen_program(rng, M, pat)
            hr = {}
            for kind in ("leader", "follower") if p % 2 == 0 else ("follower", "leader"):
                chain[0] = None
                prog = []
                for _ in range(40):
                    prog += drive()
                for r in range(runs):
                    T, gs = tsets[kind][int(rng.integers(6))]
                    same = np.where(gs == int(gs[int(rng.integers(n))]))[0]
                    lines = [int(x) for x in rng.choice(same, 24 + M, replace=False)]
                    Z, L = lines[:24], lines[24:]
                    for z in Z:
                        prog += drive() + [("l", T, z)] + push(T)
                    prog += [("f", T, z) for z in Z]
                    for x in seq:
                        prog += drive() + [("a", T, L[x])] + push(T)
                    prog += [("f", T, a) for a in L]
                lat = e.ops(prog, npush=0).reshape(runs, STEPS)
                progs.append(seq); lats.append(lat); kinds.append(kind == "follower"); pools.append(M); pats.append(pat)
                hr[kind] = (lat < THR).mean()
            print(f"program {p + 1}/{nprog} (pool {M}): hit rate leader {hr['leader']:.3f} follower {hr['follower']:.3f}", flush=True)
    np.savez(os.environ.get("OUT", "tl_long_follower.npz"), seq=np.array(progs), lat=np.array(lats), follower=np.array(kinds), pool=np.array(pools),
             pattern=np.array(pats))


def run_model(seq, hits=None):
    """Rule over one program. hits given: state corrected from the measured outcomes (online), and
    the lost / extra events returned with the line's history."""
    from tl_policy_model import L3Set
    S = L3Set("tl")
    pred, events, expo = [], [], []
    nhit, last, ins = {}, {}, {}
    for t, x in enumerate(seq):
        p = x in S
        pred.append(p)
        h = p if hits is None else bool(hits[t])
        if p:
            expo.append((S.age[S.tag.index(x)], nhit.get(x, 0), t - last.get(x, t), h))
        if hits is not None and p != h:
            age = S.age[S.tag.index(x)] if p else None
            events.append({"t": t, "line": x, "kind": "lost" if p else "extra", "age": age,
                           "hits_since_insert": nhit.get(x, 0), "since_last": t - last.get(x, t),
                           "since_insert": t - ins.get(x, t), "full": None not in S.tag})
            if p:                                         # gone though the model kept it
                i = S.tag.index(x); S.tag[i] = None; S.age[i] = 0
            else:                                         # present though the model lost it
                if None not in S.tag:
                    while not any(y is not None and g == 3 for y, g in zip(S.tag, S.age)):
                        S.age = [min(3, g + 1) for g in S.age]
                    i = S.age.index(3)
                else:
                    i = S.tag.index(None)
                S.tag[i] = x; S.age[i] = 2
        if h:
            S.lookup(x)
            nhit[x] = nhit.get(x, 0) + 1
        else:
            S.access(x)
            nhit[x] = 0; ins[x] = t
        last[x] = t
    return (np.array(pred), events, expo) if hits is not None else (np.array(pred), events)


def evaluate(f):
    d = np.load(f)
    seq, lat, fol, pool = d["seq"], d["lat"], d["follower"], d["pool"]
    hit = lat < THR
    print(f"{len(seq)} program runs-sets, {hit.shape[1]} runs each; latency L3-hit median {np.median(lat[hit]):.0f}, "
          f"miss median {np.median(lat[~hit]):.0f}, share in 130-200 (unclear) {((lat > 130) & (lat < 200)).mean():.4f}")
    for kind, fk in (("leader", False), ("follower", True)):
        m = fol == fk
        acc0 = acc1 = n = 0
        dis = []
        ev, expos, hsum = [], [], []
        per_pool = {}
        for s, h, M in zip(seq[m], hit[m], pool[m]):
            pr, _ = run_model(s)
            maj = h.mean(0) >= 0.5
            hsum.append(h.mean())
            dis.append((h != maj).mean())
            for r in range(h.shape[0]):
                _, e_, ex = run_model(s, h[r])
                expos += ex
                acc0 += (pr == h[r]).sum(); n += len(s)
                acc1 += len(s) - len(e_)
                ev += e_
                pp = per_pool.setdefault(int(M), [0, 0, 0]); pp[0] += (pr == h[r]).sum(); pp[1] += len(s) - len(e_); pp[2] += len(s)
        print(f"\n{kind}: hit rate {np.mean(hsum):.3f}; rule {acc0 / n:.4f}, rule with corrected state {acc1 / n:.4f}; "
              f"runs disagree with majority {np.mean(dis):.4f}")
        print("  by pool size: " + "  ".join(f"M={k}: rule {v[0] / v[2]:.4f} corrected {v[1] / v[2]:.4f}" for k, v in sorted(per_pool.items())))
        lost = [e for e in ev if e["kind"] == "lost"]; extra = [e for e in ev if e["kind"] == "extra"]
        print(f"  events per access: lost {len(lost) / n:.4f}, extra {len(extra) / n:.4f}")
        if lost:
            for key, bins in (("age", (0, 1, 2, 3)), ("hits_since_insert", (0, 1, 2, 3, 5, 10, 1000))):
                vals = np.array([e[key] for e in lost])
                if key == "age":
                    print("  lost by model age: " + " ".join(f"{b}:{(vals == b).mean():.2f}" for b in bins))
                else:
                    print("  lost by L3 hits since insert: " + " ".join(
                        f"[{bins[i]},{bins[i + 1]}):{((vals >= bins[i]) & (vals < bins[i + 1])).mean():.2f}" for i in range(len(bins) - 1)))
            sl = np.array([e["since_last"] for e in lost])
            print(f"  lost: steps since last access median {np.median(sl):.0f}, quartiles {np.percentile(sl, 25):.0f}-{np.percentile(sl, 75):.0f}; "
                  f"set full {np.mean([e['full'] for e in lost]):.2f}")
        if extra:
            sl = np.array([e["since_last"] for e in extra])
            print(f"  extra: steps since last access median {np.median(sl):.0f}; hits since insert 0: "
                  f"{np.mean([e['hits_since_insert'] == 0 for e in extra]):.2f}")
        # loss RATE: of the accesses where the rule (corrected state) says present, share found missing
        E = np.array(expos)
        if len(E):
            age, nh, sl, hh = E[:, 0], E[:, 1], E[:, 2], E[:, 3].astype(bool)
            print("  loss rate by model age: " + " ".join(f"{a}:{(~hh[age == a]).mean():.4f}(n{(age == a).sum()})" for a in range(4) if (age == a).any()))
            print("  loss rate by L3 hits since insert: " + " ".join(
                f"{lo}-{hi - 1}:{(~hh[(nh >= lo) & (nh < hi)]).mean():.4f}(n{((nh >= lo) & (nh < hi)).sum()})"
                for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 10), (10, 10 ** 6)) if ((nh >= lo) & (nh < hi)).any()))
            print("  loss rate by steps since last access: " + " ".join(
                f"{lo}-{hi - 1}:{(~hh[(sl >= lo) & (sl < hi)]).mean():.4f}(n{((sl >= lo) & (sl < hi)).sum()})"
                for lo, hi in ((1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 10 ** 6)) if ((sl >= lo) & (sl < hi)).any()))


def main():
    if sys.argv[1] == "record":
        record(int(sys.argv[2]) if len(sys.argv) > 2 else 120, int(sys.argv[3]) if len(sys.argv) > 3 else 5)
    else:
        evaluate(sys.argv[2] if len(sys.argv) > 2 else "tl_long_follower.npz")


if __name__ == "__main__":
    main()
