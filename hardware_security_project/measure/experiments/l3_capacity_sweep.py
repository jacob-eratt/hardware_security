"""L3 effective capacity per set (Tiger Lake; measurement mode, `sudo hwsetup on`, prefetchers off).

Why: in l3_adaptive_test.py about half the sampled sets hit on ~100% of a 13-line cyclic loop,
which no single 12-way set can do (at most 12/13). This sweep runs cyclic loops of L lines that
the published slice hash puts in one L3 set and slice (same slots as l3_adaptive_test.py: same
--seed gives the same set indices and the same first lines), for several L, with no conditioning.
The largest L that still hits ~always is the set's effective capacity for these lines.

    python l3_capacity_sweep.py --exe ~/tl_measure/l3probe --sets 48 --out l3_capacity.json
"""
import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--exe", required=True)
ap.add_argument("--workdir", default=".")
ap.add_argument("--sets", type=int, default=48)
ap.add_argument("--seed", type=int, default=1, help="same as l3_adaptive_test.py -> same slots")
ap.add_argument("--thr", type=int, nargs=2, default=[90, 229], metavar=("L2L3", "L3DRAM"))
ap.add_argument("--sizes", default="6,8,10,11,12,13,14,16,18,20,24")
ap.add_argument("--rounds", type=int, default=16)
ap.add_argument("--repeats", type=int, default=4)
ap.add_argument("--out", required=True)
a = ap.parse_args()
sizes = [int(x) for x in a.sizes.split(",")]
nseq = max(sizes)
wd = Path(a.workdir).expanduser().resolve()
log = open(wd / "l3_capacity_engine.log", "w")
eng = subprocess.Popen([str(Path(a.exe).expanduser()), "--core", "0", "--buf-mb", "256", "--gb-page"],
                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)


def cmd(line):
    eng.stdin.write(line + "\n"); eng.stdin.flush()
    out = eng.stdout.readline()
    if not out:
        sys.exit(f"engine died on: {line} (see {wd / 'l3_capacity_engine.log'})")
    return json.loads(out)


assert json.loads(eng.stdout.readline()).get("ready"), "engine not ready"
info = cmd("info")
W = next(c["ways"] for c in info["caches"] if c["level"] == 3)
cmd(f"setthr {a.thr[0]} {a.thr[1]}"); cmd("setpush 2")
rng = random.Random(a.seed)
slots = []
for i in range(a.sets):            # same draws as l3_adaptive_test.py; the shuffle (same seed) keeps
    s = rng.randrange(4096)        # the first W+4 lines identical, later lines extend the list
    r = cmd(f"hset {s} {i % 4} {nseq} 24 40 {rng.randrange(1, 10 ** 9)}")
    if not r.get("ok"):
        sys.exit(f"hset {s}: {r}")
    slots.append(r)
seq_in, seq_out = wd / "l3_capacity_seq.txt", wd / "l3_capacity_seq.bin"
l3 = np.zeros((len(slots), len(sizes)))
dram = np.zeros_like(l3)
for j, L in enumerate(sizes):
    seq_in.write_text(f"1\n{L * a.rounds} " + " ".join(str(x % L) for x in range(L * a.rounds)) + "\n")
    for k, sl in enumerate(slots):
        cmd(f"seqs {sl['slot']} 4 {a.repeats} {seq_in} {seq_out}")
        t = np.fromfile(seq_out, np.uint16).reshape(a.repeats, a.rounds, L)[:, 1:, :].astype(int)
        l3[k, j] = ((t > a.thr[0]) & (t <= a.thr[1])).mean()
        dram[k, j] = (t > a.thr[1]).mean()
    print(f"L={L:2d}: mean L3 hit {l3[:, j].mean():.3f}  (sets >= 0.9: {(l3[:, j] >= 0.9).sum()}/{len(slots)})",
          flush=True)
eng.stdin.write("quit\n"); eng.stdin.flush()
try:
    eng.wait(timeout=30)
except subprocess.TimeoutExpired:
    eng.kill()
cap = [max([L for j, L in enumerate(sizes) if l3[k, j] >= 0.9], default=0) for k in range(len(slots))]
print(f"\nW = {W}. effective capacity = largest L with L3 hit >= 0.9 (rounds 2..):")
print(" set slc  cap   L3 hit at L=" + ",".join(map(str, sizes)))
for k, sl in enumerate(slots):
    print(f"{sl['set']:4d} {sl['rel']:>3}  {cap[k]:3d}   " + " ".join(f"{v:4.2f}" for v in l3[k]))
vals, cnt = np.unique(cap, return_counts=True)
print("capacity histogram:", dict(zip(vals.tolist(), cnt.tolist())))
Path(a.out).write_text(json.dumps({"info": info, "thr": a.thr, "sizes": sizes, "rounds": a.rounds,
                                   "repeats": a.repeats, "slots": slots, "l3_rate": l3.round(4).tolist(),
                                   "dram_rate": dram.round(4).tolist(), "capacity": cap}, indent=1))
print("saved", a.out)
