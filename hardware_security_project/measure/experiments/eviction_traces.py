"""Record L2 eviction traces for rule fitting (run as root on the Celeron).

Every probe is one stream: <prefix of accesses> then D (drain L1) then probe line k.
Saved per probe: the full access list (D = -1) and the probe's L1 / L2 / DRAM counts
over R repeats, so a candidate rule can be scored on exactly what was measured.
Families (fill = lines 0..15 into an empty set, in order):
  A  fill, insert j new (16..16+j-1)                         j = 1..24, k = 0..39
  B  fill, hit h, insert j                                   h in {0,5,10,15}, j = 1..16, k = 0..15
  C  fill, insert 8 new, hit new line 20, insert j more      j = 1..16, k = 0..31
  F  fill, hit 0,1,2,3, insert j                             j = 1..16, k = 0..15
  G  fill, hit 3 then 3 again, insert j                      j = 1..16, k = 0..15
Usage: eviction_traces.py <set> <out.json> [reset: l1 (default, as first recorded) | sync]
"""
import json
import subprocess
import sys

EXE = "/home/hardwaresecurity/hw_two_level/hardware_security_project/measure/cacheprobe"
SET, OUTJ = sys.argv[1], sys.argv[2]
RESET = sys.argv[3] if len(sys.argv) > 3 else "l1"
R, W = 32, 16
D = -1
fill = list(range(W))
fams = []
for j in range(1, 25):
    for k in range(40):
        fams.append(("A", f"j={j}", fill + list(range(W, W + j)), k))
for h in (0, 5, 10, 15):
    for j in range(1, W + 1):
        for k in range(W):
            fams.append(("B", f"h={h},j={j}", fill + [D, h] + list(range(W, W + j)), k))
for j in range(1, W + 1):
    for k in range(32):
        fams.append(("C", f"j={j}", fill + list(range(16, 24)) + [D, 20] + list(range(24, 24 + j)), k))
for j in range(1, W + 1):
    for k in range(W):
        fams.append(("F", f"j={j}", fill + [D, 0, D, 1, D, 2, D, 3] + list(range(W, W + j)), k))
        fams.append(("G", f"j={j}", fill + [D, 3, D, 3] + list(range(W, W + j)), k))
streams = [pre + [D, k] for _, _, pre, k in fams]
IN, OUT = "/tmp/et_in.txt", "/tmp/et_out.txt"
with open(IN, "w") as f:
    f.write(f"{len(streams)}\n" + "".join(f"{len(s)} " + " ".join(map(str, s)) + "\n" for s in streams))
r = subprocess.run([EXE, "--stream", "--tiers", "--set", SET, "--core", "0", "--ways", str(W), "--pool", "48",
                    "--repeats", str(R), "--buf-mb", "128", "--l1-ways", "6", "--reset", RESET, "--in", IN, "--out", OUT],
                   capture_output=True, text=True)
print("engine exit", r.returncode, [l for l in r.stderr.splitlines() if l.startswith(("[selftest]", "[err]"))])
if r.returncode != 0:
    raise SystemExit("NO RESULTS")
recs = []
for (fam, tag, pre, k), line in zip(fams, open(OUT).read().splitlines()):
    l1, hit = map(int, line.split()[-1].split(","))
    recs.append({"fam": fam, "tag": tag, "seq": pre, "probe": k, "l1": l1, "l2": hit - l1, "dram": R - hit})
json.dump({"set": int(SET), "R": R, "W": W, "reset": RESET, "probes": recs}, open(OUTJ, "w"))
print(f"saved {len(recs)} probes to {OUTJ}")
