"""Experiment 2: is the slow, miss-driven state per set or global? (run as root on the Celeron).

Random measured streams M (as in training) are run in two variants -- M alone, and
M + 6000 random accesses to the set's own 24 lines (own-set thrashing, the positive
control) -- and each variant under three conditioning traffics in OTHER L2 sets, run by
the engine before every repeat (--precond-cycle; the traffic never touches the target
set's pages or the 16 lines below them, see cacheprobe.c precond_skip):
  none      no traffic
  thrash    4 passes over 1.5 x the L2 size in all other sets (about 98k misses)
  miss:4000 exactly 4000 fresh misses spread over other sets
A global state (e.g. a set-dueling counter driven by misses in leader sets) would make M's
labels change under 'thrash' / 'miss:4000'. A per-set state changes them only with own-set
thrashing.
Usage: global_vs_local.py <set: find|S> <out.json> [n=300]
"""
import json
import random
import subprocess
import sys

EXE = "/home/hardwaresecurity/hw_two_level/hardware_security_project/measure/cacheprobe"
SETARG, OUTJ = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 300
R, W, POOL = 32, 16, 24
CONDS = ["none", "thrash", "miss:4000"]
rng = random.Random(9)
items = []
for _ in range(N):
    p = rng.randint(8, POOL)
    m = [rng.randrange(p) for _ in range(rng.randint(32, 96))]
    items.append((m, [rng.randrange(POOL) for _ in range(6000)]))
streams = []
for m, junk in items:
    streams += [m, m + junk]
IN, OUT = f"/tmp/gl_in_{SETARG}.txt", f"/tmp/gl_out_{SETARG}.txt"
with open(IN, "w") as fh:
    fh.write(f"{len(streams)}\n" + "".join(f"{len(s)} " + " ".join(map(str, s)) + "\n" for s in streams))
cmd = [EXE, "--stream", "--tiers", "--core", "0", "--ways", str(W), "--pool", str(POOL), "--repeats", str(R),
       "--buf-mb", "256", "--l1-ways", "6", "--l1-fill", "32", "--min-detect", "0.6", "--reset", "sync",
       "--precond-cycle", ",".join(CONDS), "--in", IN, "--out", OUT]
if SETARG != "find":
    cmd += ["--set", SETARG]
r = subprocess.run(cmd, capture_output=True, text=True)
print("engine exit", r.returncode, [l for l in r.stderr.splitlines() if l.startswith(("[selftest]", "[err]", "[precond]"))])
if r.returncode != 0:
    print(r.stderr[-2000:]); sys.exit(1)
rows = [ln.split() for ln in open(OUT) if ln.strip()]
assert len(rows) == len(streams) * len(CONDS), (len(rows), len(streams))


def tiers(row, L):
    out = []
    for tok in row[:L]:
        n1, nh = map(int, tok.split(","))
        out.append(0 if n1 > R / 2 else 1 if nh > R / 2 else 2)
    return out


C = len(CONDS)
lab = {}                                                   # (variant, cond) -> list of tier lists
for i, (m, _) in enumerate(items):
    for v in range(2):
        for c in range(C):
            lab.setdefault((v, CONDS[c]), []).append(tiers(rows[(2 * i + v) * C + c], len(m)))


def compare(a, b):
    acc = sum(len(x) for x in a)
    d = sum(sum(p != q for p, q in zip(x, y)) for x, y in zip(a, b))
    s = sum(any(p != q for p, q in zip(x, y)) for x, y in zip(a, b))
    return {"streams_changed": round(s / len(a), 4), "accesses_changed": round(d / acc, 5)}


base = lab[(0, "none")]
out = {"set": SETARG, "streams": N, "R": R,
       "other-set thrash (global?)": compare(base, lab[(0, "thrash")]),
       "other-set miss:4000 (global?)": compare(base, lab[(0, "miss:4000")]),
       "own-set thrash (control)": compare(base, lab[(1, "none")]),
       "own-set thrash + other-set thrash": compare(lab[(1, "none")], lab[(1, "thrash")])}
json.dump(out, open(OUTJ, "w"), indent=1)
print(json.dumps(out, indent=1))
