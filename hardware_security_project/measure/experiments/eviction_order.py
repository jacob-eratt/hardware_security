"""Eviction order of the Celeron L2, and whether it depends on the set's history
(run as root). nanoBench-style permutation measurement with one probe per stream:

  [history prefix] fill lines 0..15 in order, insert j new lines (16..16+j-1),
  drain L1 (D), access line k  ->  L2 hit = k still resident, DRAM = k was evicted

for every j = 1..16 and k = 0..15, so the j-th evicted line is E_j minus E_(j-1).
History prefix: 16 other lines of the SAME set (pool lines 32..47) accessed in a given
order and then all flushed, so the set is empty again but its replacement bookkeeping
was last updated by that order. If the eviction order changes with the prefix, the
set's leftover bookkeeping decides where new lines go -- state the model never sees.
"""
import subprocess
import sys

import numpy as np

EXE = "/home/hardwaresecurity/hw_two_level/hardware_security_project/measure/cacheprobe"
SET = sys.argv[1] if len(sys.argv) > 1 else "32"
R, W = 32, 16
rng = np.random.default_rng(1)
prefixes = {
    "none": None,
    "ascending": list(range(32, 48)),
    "descending": list(range(47, 31, -1)),
    "random1": list(rng.permutation(np.arange(32, 48))),
    "random2": list(rng.permutation(np.arange(32, 48))),
}
streams, keys = [], []
for name, P in prefixes.items():
    pre = [] if P is None else [int(p) for p in P] + [-3 - int(p) for p in P]
    for j in range(1, W + 1):
        for k in range(W):
            streams.append(pre + list(range(W)) + list(range(W, W + j)) + [-1, k])
            keys.append((name, j, k))
IN, OUT = "/tmp/eo_in.txt", "/tmp/eo_out.txt"
with open(IN, "w") as f:
    f.write(f"{len(streams)}\n" + "".join(f"{len(s)} " + " ".join(map(str, s)) + "\n" for s in streams))
r = subprocess.run([EXE, "--stream", "--tiers", "--set", SET, "--core", "0", "--ways", str(W), "--pool", "48",
                    "--repeats", str(R), "--buf-mb", "128", "--l1-ways", "6", "--in", IN, "--out", OUT],
                   capture_output=True, text=True)
print("engine exit", r.returncode, [l for l in r.stderr.splitlines() if l.startswith(("[selftest]", "[err]"))])
if r.returncode != 0:
    raise SystemExit("NO RESULTS")
res = {}
for key, line in zip(keys, open(OUT).read().splitlines()):
    l1, hit = map(int, line.split()[-1].split(","))
    res[key] = ("L1" if l1 > R / 2 else "L2" if hit - l1 > R - hit else "DRAM", min(hit - l1, R - hit))
for name in prefixes:
    prev, order, ok, unsure = set(), [], True, 0
    for j in range(1, W + 1):
        ev = {k for k in range(W) if res[(name, j, k)][0] == "DRAM"}
        unsure += sum(res[(name, j, k)][1] > R // 4 for k in range(W))
        new = ev - prev
        if len(ev) != j or not prev <= ev:
            ok = False
        order.append(sorted(new))
        prev = ev
    print(f"{name:10s} eviction order: {' '.join('/'.join(map(str, x)) if x else '-' for x in order)}"
          f"   {'(one new eviction per insert)' if ok else '(NOT one-per-insert)'}  unsure probes: {unsure}")
