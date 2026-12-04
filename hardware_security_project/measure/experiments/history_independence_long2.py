"""LONG-junk history-independence test, run time vs the set's own history:
  fit16x200 = 3200 accesses that never need an eviction; drainonly100 = 3200 loads to OTHER sets only. Derived from history_independence2.py.

Stricter history-independence test of a per-repeat reset (run as root on the Celeron).

Each measured stream M (random, 32-96 accesses, pool 8-24) is run alone and after each of
several KINDS of junk, chosen to leave the set's replacement state in very different
places. The junk is appended after M, so before every repeat's reset the last thing the
set saw was that junk. Only M's positions are compared, tier by tier (L1 / L2 / DRAM).
A valid reset gives identical labels for M after every kind of junk.
Junk kinds (D = drain L1, so the next access reaches L2):
  rand48     48 random accesses to the 24 pool lines
  rand200    200 random accesses
  drainrand  40 x (D, random line): every junk access reaches L2
  thrash     lines 0..23 in a cycle, 3 times (all L1 misses; many L2 evictions)
  hitfew     fill lines 0..15, then 30 x (D, one of lines 0..3): L2 hits on 4 lines only
Usage: history_independence2.py <reset> <set: find|S> <out.json> [n=1000]
"""
import json
import random
import subprocess
import sys

EXE = "/home/hardwaresecurity/hw_two_level/hardware_security_project/measure/cacheprobe"
RESET, SETARG, OUTJ = sys.argv[1], sys.argv[2], sys.argv[3]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
R, W, POOL, D = 64, 16, 24, -1
rng = random.Random(1000 + (0 if SETARG == "find" else int(SETARG)))
KINDS = {
    "rand3000": lambda: [rng.randrange(POOL) for _ in range(3000)],
    "rand6000": lambda: [rng.randrange(POOL) for _ in range(6000)],
    "fit16x200": lambda: [x for _ in range(200) for x in rng.sample(range(16), 16)],
    "drainonly100": lambda: [D] * 100,
    "loop24x125": lambda: list(range(POOL)) * 125,
}
items = []
for _ in range(N):
    p = rng.randint(8, POOL)
    m = [rng.randrange(p) for _ in range(rng.randint(32, 96))]
    items.append((m, {k: f() for k, f in KINDS.items()}))
streams = []
for m, junk in items:
    streams.append(m)
    streams += [m + junk[k] for k in KINDS]
IN, OUT = f"/tmp/hi4_in_{RESET}_{SETARG}.txt", f"/tmp/hi4_out_{RESET}_{SETARG}.txt"
with open(IN, "w") as f:
    f.write(f"{len(streams)}\n" + "".join(f"{len(s)} " + " ".join(map(str, s)) + "\n" for s in streams))
cmd = [EXE, "--stream", "--tiers", "--core", "0", "--ways", str(W), "--pool", str(POOL), "--repeats", str(R),
       "--buf-mb", "256", "--min-detect", "0.6", "--l1-fill", "32", "--l1-ways", "6", "--reset", RESET,
       "--in", IN, "--out", OUT]
if SETARG != "find":
    cmd += ["--set", SETARG]
r = subprocess.run(cmd, capture_output=True, text=True)
print("engine exit", r.returncode, [l for l in r.stderr.splitlines() if l.startswith(("[selftest]", "[err]"))])
if r.returncode != 0:
    print(r.stderr[-2000:]); sys.exit(1)
rows = [ln.split() for ln in open(OUT) if ln.strip()]
assert len(rows) == len(streams)


def tiers(row, L):
    out = []
    for tok in row[:L]:
        n1, nh = map(int, tok.split(","))
        out.append(0 if n1 > R / 2 else 1 if nh > R / 2 else 2)
    return out


K = len(KINDS) + 1
res = {"reset": RESET, "set": SETARG, "streams": N, "kinds": {}}
any_diff = 0; acc = 0
per = {k: [0, 0] for k in KINDS}                       # [accesses differing, streams differing]
for i, (m, _) in enumerate(items):
    L = len(m); acc += L
    base = tiers(rows[K * i], L)
    d_any = False
    for j, k in enumerate(KINDS):
        t = tiers(rows[K * i + 1 + j], L)
        d = sum(x != y for x, y in zip(base, t))
        per[k][0] += d; per[k][1] += d > 0; d_any |= d > 0
    any_diff += d_any
for k, (da, ds) in per.items():
    res["kinds"][k] = {"accesses_differing": da / acc, "streams_differing": ds / N}
res["streams_differing_after_any_junk"] = any_diff / N
res["accesses_compared_per_kind"] = acc
print(json.dumps(res, indent=1))
json.dump(res, open(OUTJ, "w"), indent=1)
