"""L3 set-dueling test (Tiger Lake; run in measurement mode, `sudo hwsetup on`, prefetchers off).

Question: does the L3 switch policy with recent traffic (set dueling: Qureshi et al., ISCA 2007;
method as Wong 2013 on Ivy Bridge), and do sets differ?

Per sampled L3 set and relative slice, l3probe takes congruent lines from the published slice hash
inside one 1 GiB page (`hset`; the timing search `--find search` gets stuck on this L3), and
`hcheck` first tests that grouping by eviction. The test
pattern is a cyclic loop over W+1 = 13 congruent lines for 16 rounds, each access pushed out of
L1/L2 so it is an L3 access. Under LRU-like insertion it gets ~0 hits after round 1; under
thrash-resistant insertion (new lines go where the next victim is) ~11 of 13 lines keep hitting.
The pattern is measured after each condition:
  none  no conditioning traffic
  A     l3probe `cond 1`: cyclic thrash over 1.5x the L3 (favours thrash-resistant insertion)
  B     l3probe `cond 2`: short-reuse stream (favours MRU insertion)
in the order none, A, B, A, B, none. A set whose hit rate follows A/B is a follower of an adaptive
policy; a set that never moves is a leader (fixed policy) or the cache is not adaptive.
By default the condition is re-run right before each set (`--recond set`), so the measuring traffic
of earlier sets cannot undo it. Each access is classed by its time: <= L2L3 is still in L2 (the
push did not clear it; not an L3 hit), <= L3DRAM is an L3 hit, above is DRAM. Raw timings are
saved next to --out as .npy [condition, set, repeat, round, line].

    python l3_adaptive_test.py --exe ~/tl_measure/l3probe --sets 48 --out l3_adaptive.json
"""
import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--exe", required=True)
ap.add_argument("--workdir", default=".")
ap.add_argument("--sets", type=int, default=48, help="L3 sets to sample (per-slice index < 2048)")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--thr", type=int, nargs=2, default=[90, 229], metavar=("L2L3", "L3DRAM"),
                help="tick cut-offs: <= L2L3 is L2, <= L3DRAM is an L3 hit (2026-11-29 calibration)")
ap.add_argument("--rounds", type=int, default=16)
ap.add_argument("--repeats", type=int, default=4)
ap.add_argument("--plan", default="none,A,B,A,B,none")
ap.add_argument("--passes-a", type=int, default=4)
ap.add_argument("--passes-b", type=int, default=2)
ap.add_argument("--find", choices=["hash", "search"], default="hash")
ap.add_argument("--recond", choices=["set", "once"], default="set",
                help="run the condition before each set (default) or once before all sets")
ap.add_argument("--check", type=int, default=-1, help="slots to run the hash check on (-1 = all)")
ap.add_argument("--check-trials", type=int, default=200)
ap.add_argument("--out", required=True)
a = ap.parse_args()
wd = Path(a.workdir).expanduser().resolve()
log = open(wd / "l3_adaptive_engine.log", "w")
eng = subprocess.Popen([str(Path(a.exe).expanduser()), "--core", "0", "--buf-mb", "256"]
                       + (["--gb-page"] if a.find == "hash" else []), stdin=subprocess.PIPE,
                       stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)


def cmd(line):
    eng.stdin.write(line + "\n"); eng.stdin.flush()
    out = eng.stdout.readline()
    if not out:
        sys.exit(f"engine died on: {line} (see {wd / 'l3_adaptive_engine.log'})")
    return json.loads(out)


assert json.loads(eng.stdout.readline()).get("ready"), "engine not ready"
info = cmd("info")
W = next(c["ways"] for c in info["caches"] if c["level"] == 3)
print(f"engine: {info['brand']}, L3 ways {W}, prefetchers disabled by engine: {info['prefetchers_disabled']}")
cmd(f"setthr {a.thr[0]} {a.thr[1]}"); cmd("setpush 2")

# sanity: the cut-offs against a fresh calibration
cal = wd / "l3_adaptive_calib.bin"; cmd(f"calib 4000 {cal}")
c = np.fromfile(cal, np.uint16).reshape(4, -1).astype(int)
print(f"calib: L2 <= {a.thr[0]}: {np.mean(c[1] <= a.thr[0]):.3%}  DRAM > {a.thr[1]}: {np.mean(c[3] > a.thr[1]):.3%}")

rng = random.Random(a.seed)
slots = []
t0 = time.time()
for i in range(a.sets):
    s = rng.randrange(4096)
    if a.find == "hash":            # congruent lines from the published slice hash (1 GiB page)
        r = cmd(f"hset {s} {i % 4} {W + 4} 24 40 {rng.randrange(1, 10 ** 9)}")
    else:                           # timing search (Vila et al.); fails on this L3 (2026-11-29)
        r = cmd(f"evset {s % 2048} 300 {W + 4} 24 40 {rng.randrange(1, 10 ** 9)}")
    if r.get("ok"):
        slots.append(r)
    else:
        print(f"  set {s}: {r.get('err')}")
print(f"{len(slots)} slots in {time.time() - t0:.0f} s")
res_check = []
n_check = len(slots) if a.check < 0 else a.check
if a.find == "hash" and n_check:    # does the formula's grouping evict, and the other slices not?
    print(f"hash check, eviction rate of the target ({a.check_trials} trials) after k lines:")
    for sl in slots[:n_check]:
        r = cmd(f"hcheck {sl['slot']} {a.check_trials}")
        res_check.append(r)
        if r.get("ok"):
            if len(res_check) == 1:
                print("  set slc  same set+slice, k=" + ",".join(map(str, r["k"])) + "   | other slices, max over k")
            print(f"  {sl['set']:4d} {sl['rel']:>2}  " + " ".join(f"{v:4.2f}" for v in r["congruent"])
                  + f"   | {max(r['other_slices']):.3f}", flush=True)

L = W + 1
seq_in = wd / "l3_adaptive_seq.txt"
seq_in.write_text(f"1\n{L * a.rounds} " + " ".join(str(j % L) for j in range(L * a.rounds)) + "\n")
seq_out = wd / "l3_adaptive_seq.bin"
plan = a.plan.split(",")
COND = {"A": f"cond 1 {a.passes_a}", "B": f"cond 2 {a.passes_b}", "none": None}
res = {"info": info, "thr": a.thr, "plan": plan, "rounds": a.rounds, "repeats": a.repeats, "loop_lines": L,
       "find": a.find, "recond": a.recond, "slots": slots, "hash_check": res_check,
       "l3_rate": [], "l2_rate": [], "dram_rate": [], "l3_by_round": []}
raw = np.zeros((len(plan), len(slots), a.repeats, a.rounds, L), np.uint16)
t0 = time.time()
for ci, cond in enumerate(plan):
    if COND[cond] and a.recond == "once":
        cmd(COND[cond])
    l3r, l2r, drr, l3br = [], [], [], []
    for k, sl in enumerate(slots):
        if COND[cond] and a.recond == "set":
            cmd(COND[cond])
        cmd(f"seqs {sl['slot']} 4 {a.repeats} {seq_in} {seq_out}")
        t = np.fromfile(seq_out, np.uint16).reshape(a.repeats, a.rounds, L)
        raw[ci, k] = t
        t = t.astype(int)
        in_l2, in_l3 = t <= a.thr[0], (t > a.thr[0]) & (t <= a.thr[1])
        l3br.append(in_l3.mean(axis=(0, 2)).round(3).tolist())           # per round
        l3r.append(float(in_l3[:, 1:, :].mean()))                        # rounds 2.. (round 1 starts cold)
        l2r.append(float(in_l2[:, 1:, :].mean()))
        drr.append(float((t[:, 1:, :] > a.thr[1]).mean()))
    res["l3_rate"].append(l3r); res["l2_rate"].append(l2r); res["dram_rate"].append(drr)
    res["l3_by_round"].append(l3br)
    print(f"[{ci}] {cond:4s}: loop accesses (rounds 2..)  L3 hit {np.mean(l3r):.3f}  still in L2 {np.mean(l2r):.3f}"
          f"  DRAM {np.mean(drr):.3f}   L3 per set min {min(l3r):.2f} max {max(l3r):.2f}"
          f"   ({time.time() - t0:.0f} s)", flush=True)
eng.stdin.write("quit\n"); eng.stdin.flush()      # the engine exits without a reply
try:
    eng.wait(timeout=30)
except subprocess.TimeoutExpired:
    eng.kill()
np.save(Path(a.out).with_suffix(".npy"), raw)
H = np.array(res["l3_rate"]); H2 = np.array(res["l2_rate"])           # [condition, set]
iA = [i for i, c in enumerate(plan) if c == "A"]; iB = [i for i, c in enumerate(plan) if c == "B"]
d = H[iA].mean(0) - H[iB].mean(0) if iA and iB else np.zeros(len(slots))
res["diff_A_minus_B"] = d.round(3).tolist()
if iA and iB:
    print(f"\nper set, L3 hit rate after A minus after B: median {np.median(d):+.3f}; "
          f"sets moving by > 0.2: {int((np.abs(d) > 0.2).sum())}/{len(d)}; by < 0.05: {int((np.abs(d) < 0.05).sum())}/{len(d)}")
kk = res_check[0]["k"] if res_check and res_check[0].get("ok") else []
ev = {k: kk.index(k) for k in (12, 16, 24) if k in kk}
print(" set slc  L3 hit: " + " ".join(f"{c:>5s}" for c in plan) + "    A-B   L2 left   evict@" + ",".join(map(str, ev)))
for k, sl in enumerate(slots):
    hc = res_check[k] if k < len(res_check) and res_check[k].get("ok") else None
    print(f"{sl['set']:4d} {sl.get('rel', '-'):>3}          " + " ".join(f"{H[i, k]:5.2f}" for i in range(len(plan)))
          + f"  {d[k]:+.2f}    {H2[:, k].mean():.2f}    "
          + (" ".join(f"{hc['congruent'][j]:.2f}" for j in ev.values()) if hc else "-"))
Path(a.out).write_text(json.dumps(res, indent=1))
print("saved", a.out, "and", Path(a.out).with_suffix(".npy"))
