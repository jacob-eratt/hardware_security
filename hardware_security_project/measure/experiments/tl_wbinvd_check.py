"""Tiger Lake L3: does a real cache flush (WBINVD) make repeated runs agree? (RESULTS 12-06)

Run-to-run agreement of keep/drop labels stops at ~97% (tl_wipe_check.py: prelude 600, with or
without a user-space wipe+fill). Left over: the hidden keep/drop mode and whatever user-space
loads/clflush cannot reach. WBINVD (privileged; /usr/local/sbin/nbflush runs it through the
nanoBench module, install_nbflush.sh) writes back and empties every cache level.

  flushcheck [reps]  does nbflush empty the L3? Marker lines in 32 leader and 200 follower sets
                     (placed after a keep-mode prelude, as tl_wipe_check wipecheck), timed after
                     no flush / nbflush between two engine calls. Also times nbflush itself.
The agreement test itself is tl_keepdrop_program.py with NBFLUSH=1 (see _wbinvd_run.sh), scored
with `python tl_wipe_check.py compare <dirs>`.

    python tl_wbinvd_check.py flushcheck [reps]       (on the Tiger Lake, PYTHONPATH=py)
"""
import subprocess
import sys
import time

import numpy as np

THR = 160
SAFE = (0x400, 0xC00)
NPUSH = 28


def nbflush():
    t0 = time.perf_counter()
    subprocess.run(["sudo", "-n", "/usr/local/sbin/nbflush"], check=True)
    return time.perf_counter() - t0


def flushcheck(reps):
    from cpl.data.l3_engine import L3Engine
    from tl_counter import A_SETS, REST
    rng = np.random.default_rng(1207)
    res, secs = {}, []
    with L3Engine(buf_mb=1024) as e:
        n = e.npages * 8
        for r in range(reps):
            for cond in ("no flush", "nbflush"):
                lead = [int(x) for x in rng.choice(A_SETS, 32, replace=False)]
                foll = [int(x) for x in rng.choice(REST, 200, replace=False)]
                tl = [int(x) for x in rng.choice(A_SETS, 3, replace=False)]
                pool = {t: [int(x) for x in rng.choice(n, 16, replace=False)] for t in tl}
                ppool = {t: {fl: [int(x) for x in rng.choice(n, 64, replace=False)] for fl in SAFE} for t in tl}
                prog = []
                for _ in range(300):                       # keep-mode prelude
                    t = int(rng.choice(tl))
                    prog.append(("l", t, int(rng.choice(pool[t]))))
                    for _p in range(NPUSH):
                        fl = int(rng.choice(SAFE))
                        prog.append(("l", t ^ fl, int(rng.choice(ppool[t][fl]))))
                marks = []
                for sets, ld in ((foll, 0), (lead, 1)):
                    for t in sets:
                        x = int(rng.integers(3200, 4096))
                        prog += [("f", t, x), ("l", t, x)]
                        prog += [("l", t ^ int(fl), int(rng.integers(3200, 4096))) for fl in rng.choice(SAFE, NPUSH)]
                        marks.append((t, x, ld))
                e.ops(prog, npush=0)
                if cond == "nbflush":
                    secs.append(nbflush())
                lat = e.ops([("a", t, x) for t, x, _ in marks], npush=0)
                ld = np.array([m[2] for m in marks], bool)
                for nm, m in (("leader", ld), ("follower", ~ld)):
                    res.setdefault((cond, nm), []).extend(lat[m] < THR)
                    res.setdefault((cond, nm + " median"), []).append(float(np.median(lat[m])))
            print(f"rep {r} done", flush=True)
    print("markers still cached (timed < 160 cycles), and median latency:")
    for cond in ("no flush", "nbflush"):
        for nm in ("leader", "follower"):
            v = res[(cond, nm)]
            print(f"  {cond:9s} {nm:9s} {np.mean(v):.3f}  (n {len(v)})  median {np.median(res[(cond, nm + ' median')]):.0f}")
    print(f"nbflush call: {np.mean(secs) * 1000:.1f} ms on average (sudo + nanoBench + WBINVD)")


if __name__ == "__main__":
    if sys.argv[1] == "flushcheck":
        flushcheck(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
