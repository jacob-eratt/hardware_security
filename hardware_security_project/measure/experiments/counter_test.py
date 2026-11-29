"""Counter test (run as root on the Celeron): do a stream's L2 outcomes depend on how many
extra L2 misses happened just before it, in a repeating pattern?

One engine run (same physical set), 120 streams, each measured under 41 conditions:
miss:0, miss:1, ..., miss:39, miss:0 (exactly N extra L2 misses in other sets before
every repeat). Reports, per N: flip rate across repeats, and label distance to N=0; and
the mean label distance by lag |N - N'| (a counter of period P shows dips at P, 2P, ...).
"""
import subprocess
import sys

import numpy as np

EXE = "/home/hardwaresecurity/hw_two_level/hardware_security_project/measure/cacheprobe"
R, NS, SEED = 32, 120, 51
NMAX = 40
COND = [f"miss:{n}" for n in range(NMAX)] + ["miss:0"]
IN, OUT = "/tmp/ct_in.txt", "/tmp/ct_out.txt"
SET = sys.argv[1] if len(sys.argv) > 1 else "32"

rng = np.random.default_rng(SEED)
streams = [rng.integers(0, int(rng.integers(17, 25)), size=int(rng.integers(64, 97))).tolist() for _ in range(NS)]
with open(IN, "w") as f:
    f.write(f"{NS}\n" + "".join(f"{len(s)} " + " ".join(map(str, s)) + "\n" for s in streams))
r = subprocess.run([EXE, "--stream", "--tiers", "--set", SET, "--core", "0", "--ways", "16", "--pool", "24",
                    "--repeats", str(R), "--buf-mb", "128", "--l1-ways", "6", "--precond-cycle", ",".join(COND),
                    "--in", IN, "--out", OUT], capture_output=True, text=True)
fails = [l for l in r.stderr.splitlines() if l.startswith("[selftest]") and "FAIL" in l]
print(f"engine exit {r.returncode}; self-test failures: {len(fails)}", fails[:3])
if r.returncode != 0:
    raise SystemExit("engine refused to measure; NO RESULTS")
lines = open(OUT).read().splitlines()
C = len(COND)
assert len(lines) == NS * C

lab = np.zeros((C, 0), int).tolist()
tiers = [[] for _ in range(C)]
flips = np.zeros(C); tot = np.zeros(C)
for i in range(NS):
    for c in range(C):
        l1, hit = np.array([list(map(int, t.split(","))) for t in lines[i * C + c].split()]).T
        p1, p2, p3 = l1 / R, (hit - l1) / R, (R - hit) / R
        tiers[c].append(np.where(p1 > 0.5, 0, np.where(p2 > p3, 1, 2)))
        m = p1 <= 0.5
        q = p2[m] / np.maximum(1 - p1[m], 1e-9)
        flips[c] += ((q > 0.25) & (q < 0.75)).sum(); tot[c] += m.sum()
T = [np.concatenate(t) for t in tiers]


def dist(a, b):
    m = (a != 0) & (b != 0)
    return int(((a != b) & m).sum())


print(f"L1 misses per condition: {int(tot[0])}")
print(f"noise baseline, miss:0 measured first vs last: {dist(T[0], T[C - 1])} differing L2 labels")
print("\nN   flips-across-repeats   labels differing from N=0")
for c in range(NMAX):
    print(f"{c:2d}   {flips[c] / tot[c]:.4f}               {dist(T[c], T[0]):4d}")
print("\nmean label distance by lag |N-N'|:")
for lag in range(1, NMAX):
    d = [dist(T[a], T[a + lag]) for a in range(NMAX - lag)]
    print(f"  lag {lag:2d}: {np.mean(d):7.1f}")
