"""Tiger Lake L3: can we reset the cache well enough that repeated runs agree? (RESULTS 12-06)

The keep/drop recordings agree with their own repeat on 95.7% of labels (section 18). Before each
run we flush the program's own lines and run a 150-step keep-mode prelude, but other lines in the
sets (OS, earlier programs) and the hidden keep/drop mode are not reset. This script tests a fuller
reset.

  wipecheck  does the user-space wipe empty the L3? Marker lines are placed in leader and follower
             sets (after a keep-mode prelude, so follower sets store them), then timed: with no wipe,
             and after a wipe of P pages (load P x 2 MiB, then clflush all of it, in the same engine
             call). A good wipe leaves no marker resident in either kind of set.
  compare    run-to-run agreement of keep/drop recordings (tl_keepdrop_program.py, REPEAT=1), one
             directory per reset setting: keep/drop labels (same castout, same line type) and
             per-access hit/miss after the prelude, and whether run 2 differs systematically from
             run 1 (kept rate, hit rate).

    python tl_wipe_check.py wipecheck [reps]          (on the Tiger Lake, PYTHONPATH=py)
    python tl_wipe_check.py compare <dir> [<dir> ...]
"""
import glob
import sys

import numpy as np

THR = 160
SAFE = (0x400, 0xC00)
NPUSH = 28


def wipe_ops(pages, first_page=0, recover=400, chunk=2048, burst=10, split=True, flush=True):
    """User-space wipe of the L3: load every line of `pages` 2 MiB pages, then clflush them.
    A plain sweep (split=False) empties the leader sets but not the follower sets: a stream of new
    lines pushes the keep/drop mode to drop, and in drop mode follower sets store nothing, so their
    old lines stay (wipecheck: ~80% of follower markers survive). split=True (default):
      1. sweep the leader sets (always keep);
      2. `recover` steps of leader-set reuse (as the recorder's prelude) to bring the mode back to keep;
      3. sweep the follower sets in random order in chunks of `chunk` lines, each followed by `burst`
         keep steps, so the mode stays keep and the follower sets store the sweep (wipecheck: 0%
         of markers survive, mode probe ~95% keep after);
      4. flush everything loaded, the keep-step lines included.
    flush=False ("fill"): skip step 4 (and the flush of the leader sweep), so every set is left FULL
    of our own lines in a fixed order. An emptied set behaves differently: a missed line that finds
    an empty way is stored even in drop mode (12-06: after a wipe, new fetches were kept 87% vs 59%).
    Deterministic: the same ops every call."""
    from tl_counter import A_SETS
    lead = np.zeros(4096, bool); lead[A_SETS] = True
    pg = range(first_page, first_page + pages)
    L = [(s, p * 8 + h) for p in pg for h in range(8) for s in range(4096) if lead[s]]
    F = [(s, p * 8 + h) for p in pg for h in range(8) for s in range(4096) if not lead[s]]
    if not split:
        return [("l", s, i) for s, i in L + F] + [("f", s, i) for s, i in L + F]
    rng = np.random.default_rng(7)
    F = [F[i] for i in rng.permutation(len(F))]
    tl = [int(x) for x in A_SETS[:3]]
    lo = (first_page + pages) * 8                          # keep-step lines outside the swept pages
    pool = {t: [int(x) for x in rng.integers(lo, lo + 800, 16)] for t in tl}
    pp = {t: {fl: [int(x) for x in rng.integers(lo, lo + 800, 64)] for fl in SAFE} for t in tl}
    used = set()

    def keep_steps(k):
        out = []
        for _ in range(k):
            t = int(rng.choice(tl)); out.append(("l", t, int(rng.choice(pool[t]))))
            for _p in range(NPUSH):
                fl = int(rng.choice(SAFE)); out.append(("l", t ^ fl, int(rng.choice(pp[t][fl]))))
        used.update((s, i) for _, s, i in out)
        return out

    ops = [("l", s, i) for s, i in L] + ([("f", s, i) for s, i in L] if flush else []) + keep_steps(recover)
    for c in range(0, len(F), chunk):
        ops += [("l", s, i) for s, i in F[c:c + chunk]] + keep_steps(burst)
    if flush:
        ops += [("f", s, i) for s, i in F] + [("f", s, i) for s, i in sorted(used)]
    return ops


def wipecheck(reps):
    from cpl.data.l3_engine import L3Engine
    from tl_counter import A_SETS, REST
    rng = np.random.default_rng(1206)
    res = {}
    with L3Engine(buf_mb=1024) as e:
        n = e.npages * 8
        for r in range(reps):
            for cond in ("no wipe", "wipe 24 pages one pass", "wipe 24 pages split"):
                lead = [int(x) for x in rng.choice(A_SETS, 32, replace=False)]
                foll = [int(x) for x in rng.choice(REST, 200, replace=False)]
                tl = [int(x) for x in rng.choice(A_SETS, 3, replace=False)]
                pool = {t: [int(x) for x in rng.choice(n, 16, replace=False)] for t in tl}
                ppool = {t: {fl: [int(x) for x in rng.choice(n, 64, replace=False)] for fl in SAFE} for t in tl}
                prog = []
                for _ in range(300):                       # keep-mode prelude: leader reuse, repeated pushers
                    t = int(rng.choice(tl))
                    prog.append(("l", t, int(rng.choice(pool[t]))))
                    for _p in range(NPUSH):
                        fl = int(rng.choice(SAFE))
                        prog.append(("l", t ^ fl, int(rng.choice(ppool[t][fl]))))
                marks = []                                 # (set, line, leader); lines on pages 400-511
                for sets, ld in ((foll, 0), (lead, 1)):   # follower markers first, while in keep mode
                    for t in sets:
                        x = int(rng.integers(3200, 4096))
                        prog += [("f", t, x), ("l", t, x)]
                        # pushers in the same L2 set, other L3 sets (leader sets always keep, so the
                        # leader markers go last: their fresh pushers push the mode toward drop)
                        prog += [("l", t ^ int(fl), int(rng.integers(3200, 4096))) for fl in rng.choice(SAFE, NPUSH)]
                        marks.append((t, x, ld))
                if cond.startswith("wipe"):
                    prog += wipe_ops(int(cond.split()[1]), split=cond.endswith("split"))
                prog += [("a", t, x) for t, x, _ in marks]
                lat = e.ops(prog, npush=0)
                ld = np.array([m[2] for m in marks], bool)
                for nm, m in (("leader", ld), ("follower", ~ld)):
                    v = res.setdefault((cond, nm), []); v += list(lat[m] < THR)
            print(f"rep {r} done", flush=True)
    print("markers still in the L3 (timed < 160 cycles):")
    for (cond, nm), v in res.items():
        print(f"  {cond:24s} {nm:9s} {np.mean(v):.3f}  (n {len(v)})")


def compare(dirs):
    from tl_keepdrop_program import KIND_FILLER, KIND_LEADER, KIND_PROBE, labels_of
    print(f"{'setting':28s} {'progs':>5s} {'labels':>7s} {'label agree':>11s} {'new fetch':>9s} {'L2 reuse':>9s} "
          f"{'kept r1':>7s} {'kept r2':>7s} | {'access agree':>12s} {'leader':>7s} {'probe':>7s} {'filler':>7s} {'hit r1':>6s} {'hit r2':>6s}")
    for dd in dirs:
        files = sorted(glob.glob(f"{dd}/prog_*.npz"))
        a = {k: [] for k in ("agree", "prev", "k1", "k2")}
        acc = {k: [] for k in ("all", KIND_LEADER, KIND_PROBE, KIND_FILLER)}
        h1, h2 = [], []
        for f in files:
            d = dict(np.load(f)); pre = int(d["prelude"])
            l1 = labels_of(d)
            d2 = dict(d); d2["lat"], d2["lat2"] = d["lat_rep"], d["lat2_rep"]
            l2 = labels_of(d2)
            r2 = {(c, p): k for c, p, k in zip(l2["cast"], l2["prev"], l2["kept"])}
            for c, p, k in zip(l1["cast"], l1["prev"], l1["kept"]):
                if c >= pre and (c, p) in r2:
                    a["agree"].append(k == r2[(c, p)]); a["prev"].append(p); a["k1"].append(k); a["k2"].append(r2[(c, p)])
            s = np.arange(len(d["lat"])) >= pre
            y1, y2 = d["lat"] < THR, d["lat_rep"] < THR
            acc["all"] += list((y1 == y2)[s]); h1 += list(y1[s]); h2 += list(y2[s])
            for kd in (KIND_LEADER, KIND_PROBE, KIND_FILLER):
                m = s & (d["kind"] == kd)
                acc[kd] += list((y1 == y2)[m])
        A = {k: np.array(v) for k, v in a.items()}
        f_ = lambda p: f"{A['agree'][A['prev'] == p].mean():9.4f}" if (A["prev"] == p).any() else f"{'-':>9s}"
        print(f"{dd.rstrip('/').split('/')[-1]:28s} {len(files):5d} {len(A['agree']):7d} {A['agree'].mean():11.4f} {f_(0)} {f_(2)} "
              f"{A['k1'].mean():7.3f} {A['k2'].mean():7.3f} | {np.mean(acc['all']):12.4f} {np.mean(acc[KIND_LEADER]):7.4f} "
              f"{np.mean(acc[KIND_PROBE]):7.4f} {np.mean(acc[KIND_FILLER]):7.4f} {np.mean(h1):6.3f} {np.mean(h2):6.3f}")


if __name__ == "__main__":
    if sys.argv[1] == "wipecheck":
        wipecheck(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
    else:
        compare(sys.argv[2:])
