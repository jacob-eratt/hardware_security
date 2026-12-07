"""Tiger Lake L3: direct keep/drop labels for follower-set castouts, under leader traffic that moves
the keep/drop mode (RESULTS 12-05 section 17; data for a learned keep/drop model).

Per program: 3 leader target sets (traffic as in tl_multiset_program.py: pool / new lines by phase,
28 pushers per step, a share `pfresh` of the leader pushers are new lines), 6 follower PROBE sets and
3 follower FILLER sets, all in distinct L2 sets. Each step is one target access + 28 pushers in its
L2 set (other L3 sets), which casts the target out of the L2.

Probe sets run chains: a new line X is accessed 2-5 times, a random gap (log-uniform 1-120 steps)
apart; nothing else enters X's L3 set during the chain, so the L3 cannot evict X by replacement:
  access k of X: hit  => the castout after access k-1 was KEPT
                 miss => it was DROPPED (X is fetched again: the next castout is again a new fetch)
The kind of castout tested follows from access k-1: a miss (new fetch), an L3 hit, or "double"
(X accessed twice back to back before the pushers: reused in the L2). Latency < 92: X was still in
the L2 (no label). Filler sets: ordinary reuse traffic (pool of 16) when no probe is due.

    python tl_keepdrop_program.py record [programs] [steps]
      env OUT=dir (default tl_keepdrop_raw), SEED=, PFRESH=list (default 0,0.1,0.2,0.3,0.35,0.4,0.45,0.5,0.6,0.75,1)
          PRELUDE=150 (first steps: no new leader pushers, leader probability 0.6, to start every
          program from keep mode), REPEAT=1 (run every program twice: lat_rep, lat2_rep = 2nd run),
          WIPE=P (before each run, in the same engine call: load P x 2 MiB pages then clflush them,
          emptying the L3 of lines not ours; tl_wipe_check.py; default 0 = off), FILL=1 (with WIPE:
          leave every set full of our own sweep lines instead of empty), NBFLUSH=1 (before each run,
          WBINVD through nanoBench: sudo -n /usr/local/sbin/nbflush, install_nbflush.sh; tl_wbinvd_check.py)
Half the programs keep one pfresh; the other half draw a new pfresh per phase (the mode moves both
ways). pf_step = pfresh in force at each step.
    python tl_keepdrop_program.py labels [dir]      quick summary of the labels
"""
import glob
import os
import sys

import numpy as np

THR, L2BAND = 160, 92
SAFE = (0x400, 0xC00)
NPUSH_PER = 28
OUT = os.environ.get("OUT", "tl_keepdrop_raw")
KIND_LEADER, KIND_FILLER, KIND_PROBE = 0, 1, 2


def record(nprog, steps):
    from cpl.data.l3_engine import L3Engine, set_of
    from tl_counter import A_SETS, REST
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(int(os.environ.get("SEED", "1206")))
    pfresh_list = [float(v) for v in os.environ.get("PFRESH", "0,0.1,0.2,0.3,0.35,0.4,0.45,0.5,0.6,0.75,1").split(",")]
    prelude = int(os.environ.get("PRELUDE", "150"))
    repeat = os.environ.get("REPEAT", "0") == "1"
    wipe = int(os.environ.get("WIPE", "0"))
    fill = os.environ.get("FILL", "0") == "1"
    nbflush = os.environ.get("NBFLUSH", "0") == "1"
    if nbflush:
        import subprocess
        flush_all = lambda: subprocess.run(["sudo", "-n", "/usr/local/sbin/nbflush"], check=True)
    else:
        flush_all = lambda: None
    if wipe:
        from tl_wipe_check import wipe_ops
        wipe_prog = wipe_ops(wipe, flush=not fill)
    with L3Engine(buf_mb=1024) as e:
        n = e.npages * 8
        for k in range(nprog):
            f = f"{OUT}/prog_{k:04d}.npz"
            if os.path.exists(f):
                continue
            while True:                                    # targets in distinct L2 sets
                tl = [int(x) for x in rng.choice(A_SETS, 3, replace=False)]
                tr = [int(x) for x in rng.choice(REST, 9, replace=False)]
                T = tl + tr
                if len({t & 0x3FF for t in T}) == len(T):
                    break
            tp, tf = tr[:6], tr[6:]
            info = {}
            for t in T:
                g = set_of(e.phys(t, np.arange(n)))
                g0 = int(g[int(rng.integers(n))])
                grp = rng.permutation(np.where(g == g0)[0])
                info[t] = {"g0": g0, "pool": [int(x) for x in grp[:16]], "fresh": [int(x) for x in grp[16:]],
                           "all": [int(x) for x in grp],
                           "push": {fl: [int(x) for x in rng.permutation(n)] for fl in SAFE},
                           "ppool": {fl: [int(x) for x in rng.choice(n, 64, replace=False)] for fl in SAFE},
                           "pset": {fl: set_of(e.phys(t ^ fl, np.arange(n))) for fl in SAFE}}
            pfresh = float(rng.choice(pfresh_list))
            varying = bool(rng.random() < 0.5)
            pfs = []
            prog = [("f", t, x) for t in tp for x in info[t]["all"]]          # probe lines start uncached
            # probe chain state per probe set
            chain = {t: {"x": None, "left": 0, "due": 0, "cid": -1, "ci": 0} for t in tp}
            ncid = 0
            rec = []        # (target, line, kind, leader, phase, double, chain id, index in chain)
            pushrec = []    # leader-target pushers: (step, set key, line id)
            s = 0
            while s < steps:
                pre = s < prelude
                phase = 0 if pre else int(rng.choice(3, p=[0.4, 0.4, 0.2]))
                pf = 0.0 if pre else (float(rng.choice(pfresh_list)) if varying else pfresh)
                for _ in range(prelude if pre else int(rng.integers(40, 151))):
                    if s >= steps:
                        break
                    dbl, cid, ci = 0, -1, -1
                    if rng.random() < (0.6 if pre else 0.3):   # leader step
                        t = int(rng.choice(tl)); kind = KIND_LEADER
                        new = phase == 1 or (phase == 2 and rng.random() < 0.5)
                        x = info[t]["fresh"].pop() if new else int(rng.choice(info[t]["pool"]))
                        prog.append(("a", t, x))
                    else:
                        due = [t for t in tp if chain[t]["due"] <= s]
                        if due:                            # probe access
                            t = int(rng.choice(due)); c = chain[t]; kind = KIND_PROBE
                            if c["left"] == 0:
                                c.update(x=info[t]["fresh"].pop(), left=int(rng.integers(2, 6)), cid=ncid, ci=0)
                                ncid += 1
                            x, cid, ci = c["x"], c["cid"], c["ci"]
                            dbl = int(rng.random() < 0.25)
                            prog.append(("a", t, x))
                            if dbl:
                                prog.append(("a", t, x))
                            c["left"] -= 1; c["ci"] += 1
                            c["due"] = s + int(np.exp(rng.uniform(0, np.log(120))))
                        else:                              # filler step
                            t = int(rng.choice(tf)); kind = KIND_FILLER
                            x = int(rng.choice(info[t]["pool"]))
                            prog.append(("a", t, x))
                    for _p in range(NPUSH_PER):
                        fl = int(rng.choice(SAFE))
                        if kind == KIND_LEADER and rng.random() >= pf:
                            y = int(rng.choice(info[t]["ppool"][fl]))
                            pushrec.append((s, int(info[t]["pset"][fl][y]), (t ^ fl) * 100000 + y))
                        else:
                            y = info[t]["push"][fl].pop()
                            if kind == KIND_LEADER:            # a new leader-set line
                                pushrec.append((s, int(info[t]["pset"][fl][y]), (t ^ fl) * 100000 + y))
                        prog.append(("l", t ^ fl, y))
                    rec.append((t, x, kind, int(kind == KIND_LEADER), phase, dbl, cid, ci))
                    pfs.append(pf)
                    s += 1
            used = list(dict.fromkeys((st, i) for op, st, i in prog if op != "f"))
            prog = [("f", st, i) for st, i in used] + prog                 # start from a flushed state
            if wipe:
                prog = wipe_prog + prog
            flush_all()
            lat_all = e.ops(prog, npush=0).astype(np.uint16)
            if repeat:
                flush_all()
            lat_all2 = e.ops(prog, npush=0).astype(np.uint16) if repeat else lat_all
            r = np.array(rec, dtype=np.int64)
            first = np.cumsum(np.concatenate([[0], 1 + r[:-1, 5]]))      # index of each step's first 'a'
            lat = lat_all[first]
            lat2 = np.where(r[:, 5] == 1, lat_all[np.minimum(first + 1, len(lat_all) - 1)], 0).astype(np.uint16)
            assert len(lat_all) == len(r) + int(r[:, 5].sum())
            extra = {}
            if repeat:
                extra = {"lat_rep": lat_all2[first],
                         "lat2_rep": np.where(r[:, 5] == 1, lat_all2[np.minimum(first + 1, len(lat_all2) - 1)], 0).astype(np.uint16)}
            pr = np.array(pushrec, dtype=np.int64).reshape(-1, 3)
            np.savez(f, target=r[:, 0], line=r[:, 1], kind=r[:, 2], leader=r[:, 3], phase=r[:, 4],
                     double=r[:, 5], chain=r[:, 6], cidx=r[:, 7], lat=lat, lat2=lat2,
                     gset=np.array([info[t]["g0"] for t in r[:, 0]]),
                     push_step=pr[:, 0], push_set=pr[:, 1], push_line=pr[:, 2], pfresh=pfresh,
                     probe_sets=np.array(tp), filler_sets=np.array(tf), leader_sets=np.array(tl),
                     pf_step=np.array(pfs, dtype=np.float32), varying=varying, prelude=prelude, wipe=wipe, fill=fill, nbflush=nbflush, **extra)
            lab = labels_of(np.load(f))
            kept = [lab["kept"][lab["prev"] == p].mean() if (lab["prev"] == p).any() else float("nan")
                    for p in range(3)]
            print(f"program {k}: pfresh {pfresh}, {len(lab['kept'])} labels, kept after new fetch {kept[0]:.3f} "
                  f"after L3 hit {kept[1]:.3f} after L2 reuse {kept[2]:.3f}; leader hit "
                  f"{(lat[r[:, 3] == 1] < THR).mean():.3f}", flush=True)


def labels_of(d):
    """Keep/drop labels: one per probe access k >= 1 whose previous access of the line was a clean
    L3 access (not an L2 hit). prev: 0 = new fetch (L3 miss), 1 = L3 hit, 2 = accessed twice (L2 reuse).
    Returns dict of arrays: step (of the probe), cast (step of the castout), prev, kept, gap."""
    kind, cid, ci, lat, dbl = d["kind"], d["chain"], d["cidx"], d["lat"], d["double"]
    out = {k: [] for k in ("step", "cast", "prev", "kept", "gap")}
    last = {}
    for s in np.where(kind == KIND_PROBE)[0]:
        c = int(cid[s])
        if c in last and ci[s] > 0:
            p = last[c]
            if lat[p] >= L2BAND and lat[s] >= L2BAND:
                prev = 2 if dbl[p] else (0 if lat[p] >= THR else 1)
                out["step"].append(s); out["cast"].append(p); out["prev"].append(prev)
                out["kept"].append(lat[s] < THR); out["gap"].append(s - p)
        last[c] = s
    return {k: np.array(v) for k, v in out.items()}


def summary(d_):
    files = sorted(glob.glob(f"{d_}/prog_*.npz"))
    tot = {p: [0, 0] for p in range(3)}
    bypf = {}
    first_miss = []
    l2band = []
    for f in files:
        d = np.load(f)
        lab = labels_of(d)
        for p in range(3):
            m = lab["prev"] == p
            tot[p][0] += int(lab["kept"][m].sum()); tot[p][1] += int(m.sum())
        pf = float(d["pfresh"])
        b = bypf.setdefault(pf, [0, 0]); m = lab["prev"] == 0
        b[0] += int(lab["kept"][m].sum()); b[1] += int(m.sum())
        pr = (d["kind"] == KIND_PROBE) & (d["cidx"] == 0)
        first_miss += list(d["lat"][pr] >= THR)
        l2band += list(d["lat"][d["kind"] == KIND_PROBE] < L2BAND)
    print(f"{len(files)} programs; first access of a probe line is a miss: {np.mean(first_miss):.4f}; "
          f"probe accesses in the L2 band: {np.mean(l2band):.4f}")
    for p, nm in enumerate(("new fetch", "L3 hit", "L2 reuse")):
        print(f"  kept after {nm:10s}: {tot[p][0] / max(tot[p][1], 1):.3f}  (n {tot[p][1]})")
    print("  kept after new fetch, by pfresh: " + "  ".join(f"{k:g}: {v[0] / max(v[1], 1):.3f}"
                                                         for k, v in sorted(bypf.items())))


if __name__ == "__main__":
    if sys.argv[1] == "record":
        record(int(sys.argv[2]) if len(sys.argv) > 2 else 100, int(sys.argv[3]) if len(sys.argv) > 3 else 800)
    else:
        summary(sys.argv[2] if len(sys.argv) > 2 else OUT)
