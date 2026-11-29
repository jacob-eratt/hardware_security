"""Celeron L2 rules, nanoBench-style (run as root). One probe per stream:
  base: fill lines 0..15 in order (empty set after the reset)
  A) insert j new lines 16..16+j-1 (j = 1..24), drain L1, probe line k (k = 0..39)
  B) hit line h first ([D, h], so the hit reaches L2), then insert j lines, probe k (k = 0..15)
L2 hit = still resident; DRAM = evicted. Prints, per j, which probed lines are gone.
"""
import subprocess
import sys

EXE = "/home/hardwaresecurity/hw_two_level/hardware_security_project/measure/cacheprobe"
SET = sys.argv[1] if len(sys.argv) > 1 else "32"
R, W = 32, 16
streams, keys = [], []
for j in range(1, 25):                                      # A
    for k in range(40):
        if W <= k < W + j:
            pass                                            # inserted lines: probe them too
        streams.append(list(range(W)) + list(range(W, W + j)) + [-1, k]); keys.append(("A", None, j, k))
for h in (0, 5, 10, 15):                                    # B
    for j in range(1, W + 1):
        for k in range(W):
            streams.append(list(range(W)) + [-1, h] + list(range(W, W + j)) + [-1, k]); keys.append(("B", h, j, k))
IN, OUT = "/tmp/er_in.txt", "/tmp/er_out.txt"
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
    res[key] = "L1" if l1 > R / 2 else ("L2" if hit - l1 > R - hit else "DRAM")
    if min(hit - l1, R - hit) > R // 4:
        res[key] += "?"                                     # this probe flips across repeats

print("\nA) fill 0..15, insert 16..16+j-1; lines gone after j inserts (probed 0..39):")
for j in range(1, 25):
    gone = [k for k in range(40) if res[("A", None, j, k)].startswith("DRAM") and k < W + j]
    flip = [k for k in range(40) if res[("A", None, j, k)].endswith("?")]
    print(f"  j={j:2d}: gone {gone}" + (f"   flipping {flip}" if flip else ""))
for h in (0, 5, 10, 15):
    print(f"\nB) fill 0..15, HIT line {h}, then insert j lines; originals gone:")
    prev = set()
    seq = []
    for j in range(1, W + 1):
        gone = {k for k in range(W) if res[("B", h, j, k)].startswith("DRAM")}
        seq.append("/".join(map(str, sorted(gone - prev))) or "-")
        prev = gone
    print("   order of eviction:", " ".join(seq), f"   (line {h} evicted at insert #{next((i + 1 for i, s in enumerate(seq) if str(h) in s.split('/')), 'never')})")
