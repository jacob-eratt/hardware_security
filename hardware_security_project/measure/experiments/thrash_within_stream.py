"""Experiment 1b: does the L2 set build up a mode WITHIN a stream (no reset in between)?
(run as root on the Celeron)

Each stream: T random accesses to lines 0..23 (thrashing, T in 0/100/500/2000), then 32
fresh lines 24..55, then (family 'ins') j fresh lines 56..56+j-1, or (family 'hit2') D,50,
D,51 (two L2 hits) and then the j fresh lines, then D and probe line k (k in 24..63).
Under bit-PLRU (reset sets all bits), 32 consecutive fresh misses leave a state that does
not depend on what came before, so the survivors must be the same for every T. A per-set
mode that builds up with misses (e.g. thrash detection that changes insertion or hit
promotion) shows up as survivors that depend on T.
Usage: thrash_within_stream.py <set> <out.json>
"""
import json
import random
import subprocess
import sys

EXE = "/home/hardwaresecurity/hw_two_level/hardware_security_project/measure/cacheprobe"
SET, OUTJ = sys.argv[1], sys.argv[2]
R, W, POOL, D = 32, 16, 64, -1
TS = (0, 100, 500, 2000)
rng = random.Random(11)
pre_thrash = {T: [rng.randrange(24) for _ in range(T)] for T in TS}
fams = {"ins": [], "hit2": [D, 50, D, 51]}
index, streams = [], []
for fam, mid in fams.items():
    for j in range(1, 9):
        for k in range(24, 24 + 40):
            for T in TS:
                pre = pre_thrash[T] + list(range(24, 56)) + mid + list(range(56, 56 + j))
                index.append((fam, j, k, T, len(pre) + 1))
                streams.append(pre + [D, k])
IN, OUT = f"/tmp/tw_in_{SET}.txt", f"/tmp/tw_out_{SET}.txt"
with open(IN, "w") as fh:
    fh.write(f"{len(streams)}\n" + "".join(f"{len(s)} " + " ".join(map(str, s)) + "\n" for s in streams))
cmd = [EXE, "--stream", "--tiers", "--core", "0", "--ways", str(W), "--pool", str(POOL), "--repeats", str(R),
       "--buf-mb", "256", "--l1-ways", "6", "--l1-fill", "32", "--reset", "sync", "--in", IN, "--out", OUT]
if SET != "find":
    cmd += ["--set", SET]
r = subprocess.run(cmd, capture_output=True, text=True)
print("engine exit", r.returncode, [l for l in r.stderr.splitlines() if l.startswith(("[selftest]", "[err]"))])
if r.returncode != 0:
    print(r.stderr[-2000:]); sys.exit(1)
rows = [ln.split() for ln in open(OUT) if ln.strip()]
assert len(rows) == len(streams)


def sim(seq):                                             # bit-PLRU (reset sets all bits), D dropped
    line, bit = [None] * W, [1] * W
    for b in seq:
        if b < 0:
            continue
        if b in line:
            i = line.index(b)
        else:
            i = line.index(None) if None in line else bit.index(1)
            line[i] = b
        bit[i] = 0
        if 1 not in bit:
            bit = [1] * W
    return set(line)


surv, agree, cons = {}, {}, {}
for (fam, j, k, T, pos), s, row in zip(index, streams, rows):
    n1, nh = map(int, row[pos].split(","))
    res = nh > R / 2
    surv.setdefault((fam, j, T), set())
    if res:
        surv[(fam, j, T)].add(k)
    want = k in sim(s[:pos - 1])
    agree.setdefault((fam, T), []).append(res == want)
    cons.setdefault(T, []).append(max(nh, R - nh) / R)
out = {"set": SET, "agree_bitplru_all": {f"{f}/T={T}": sum(v) / len(v) for (f, T), v in agree.items()},
       "repeat_agreement": {T: sum(v) / len(v) for T, v in cons.items()},
       "survivors": {f"{f}/j={j}/T={T}": sorted(v) for (f, j, T), v in surv.items()}}
same = {f"{f}/j={j}": all(surv[(f, j, T)] == surv[(f, j, 0)] for T in TS) for f in fams for j in range(1, 9)}
out["survivors_same_for_all_T"] = same
json.dump(out, open(OUTJ, "w"), indent=1)
print("agreement with bit-PLRU (reset all):", {k: round(v, 4) for k, v in out["agree_bitplru_all"].items()})
print("repeat agreement by T:", {k: round(v, 4) for k, v in out["repeat_agreement"].items()})
print("survivors identical for every thrash length T:", same)
for f in fams:
    for j in (1, 4, 8):
        print(f"{f} j={j}: " + " | ".join(f"T={T}: {surv[(f, j, T)]}" for T in TS))
