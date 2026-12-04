"""Experiment 1: does long thrashing of the set change its replacement behaviour, and how?
(run as root on the Celeron).

Crafted probes (family A of eviction_traces.py): fill lines 0..15 into the empty set, insert
j new lines (16..16+j-1), D (drain L1), probe line k -> is k still in L2? Each probe is run
under three conditions, the condition appended AFTER the probe so it precedes every
repeat's reset:
  none     nothing
  thrash   6000 random accesses to 48 lines of the set (about 4000 L2 misses)
  fit16    3200 accesses to 16 lines (fits: no evictions), same order of run time
If thrashing switches a mode that the reset does not clear, the survivors after j inserts
differ between 'none' and 'thrash' (e.g. a thrash-resistant mode evicts the NEW lines first).
Usage: thrash_mode_probes.py <set> <out.json> [reset=sync]
"""
import json
import random
import subprocess
import sys

EXE = "/home/hardwaresecurity/hw_two_level/hardware_security_project/measure/cacheprobe"
SET, OUTJ = sys.argv[1], sys.argv[2]
RESET = sys.argv[3] if len(sys.argv) > 3 else "sync"
R, W, POOL, D = 32, 16, 48, -1
rng = random.Random(7)
JUNK = {"none": lambda: [],
        "thrash": lambda: [rng.randrange(POOL) for _ in range(6000)],
        "fit16": lambda: [x for _ in range(200) for x in rng.sample(range(W), W)]}
probes = [(j, k) for j in range(1, 25) for k in range(40)]
streams, index = [], []
for j, k in probes:
    pre = list(range(W)) + list(range(W, W + j))
    for c, f in JUNK.items():
        index.append((j, k, c, len(pre) + 1))
        streams.append(pre + [D, k] + f())
IN, OUT = f"/tmp/tm_in_{SET}.txt", f"/tmp/tm_out_{SET}.txt"
with open(IN, "w") as fh:
    fh.write(f"{len(streams)}\n" + "".join(f"{len(s)} " + " ".join(map(str, s)) + "\n" for s in streams))
cmd = [EXE, "--stream", "--tiers", "--core", "0", "--ways", str(W), "--pool", str(POOL), "--repeats", str(R),
       "--buf-mb", "256", "--l1-ways", "6", "--l1-fill", "32", "--reset", RESET, "--in", IN, "--out", OUT]
if SET != "find":
    cmd += ["--set", SET]
r = subprocess.run(cmd, capture_output=True, text=True)
print("engine exit", r.returncode, [l for l in r.stderr.splitlines() if l.startswith(("[selftest]", "[err]", "[jit]"))])
if r.returncode != 0:
    print(r.stderr[-2000:]); sys.exit(1)
rows = [ln.split() for ln in open(OUT) if ln.strip()]
assert len(rows) == len(streams), (len(rows), len(streams))
res = {}                                                  # cond -> j -> list of k resident
counts = {}
for (j, k, c, pos), row in zip(index, rows):
    n1, nh = map(int, row[pos].split(","))
    resident = nh > R / 2
    res.setdefault(c, {}).setdefault(j, {})[k] = resident
    counts.setdefault(c, []).append(max(nh, R - nh) / R)


def sim(j, reset_all):                                     # bit-PLRU survivors after fill + j inserts
    line, bit = [None] * W, [1] * W
    for b in list(range(W)) + list(range(W, W + j)):
        i = line.index(None) if None in line else bit.index(1)
        line[i] = b; bit[i] = 0
        if 1 not in bit:
            bit = [1] * W
            if not reset_all:
                bit[i] = 0
    return set(line)


out = {"set": SET, "reset": RESET, "R": R, "survivors": {}, "agree_bitplru_all": {}, "agree_textbook": {},
       "mean_repeat_agreement": {}}
for c in JUNK:
    surv = {j: sorted(k for k, v in res[c][j].items() if v) for j in res[c]}
    out["survivors"][c] = surv
    for name, ra in (("agree_bitplru_all", True), ("agree_textbook", False)):
        ok = sum((k in sim(j, ra)) == v for j in res[c] for k, v in res[c][j].items())
        out[name][c] = ok / sum(len(res[c][j]) for j in res[c])
    out["mean_repeat_agreement"][c] = sum(counts[c]) / len(counts[c])
diff = {j: sorted(set(out["survivors"]["none"][j]) ^ set(out["survivors"]["thrash"][j])) for j in res["none"]}
out["lines_differing_none_vs_thrash"] = diff
json.dump(out, open(OUTJ, "w"), indent=1)
print("agreement with bit-PLRU (reset sets all bits):", {c: round(v, 4) for c, v in out["agree_bitplru_all"].items()})
print("agreement with textbook bit-PLRU:", {c: round(v, 4) for c, v in out["agree_textbook"].items()})
print("repeat agreement:", {c: round(v, 4) for c, v in out["mean_repeat_agreement"].items()})
for j in (1, 2, 4, 8, 12, 16, 20, 24):
    print(f"j={j:2d}  none  : {out['survivors']['none'][j]}")
    print(f"      thrash: {out['survivors']['thrash'][j]}")
    print(f"      fit16 : {out['survivors']['fit16'][j]}")
