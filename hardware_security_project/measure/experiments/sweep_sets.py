"""Sweep every L2 set of the Celeron with the same probe streams (run as root, detached).

For each set S: engine --set S (pool by address, capacity self-test per set), every probe
stream measured under each condition of COND (default "none,none": two independent
measurements of the same set, i.e. its own noise baseline). A set whose self-test fails
is retried; after 3 failures it is recorded as failed (never measured dirty).
Appends one JSON line per set to OUT, so an interrupted sweep keeps everything done.

    python sweep_sets.py OUT.jsonl [first_set] [last_set] [cond]
"""
import json
import subprocess
import sys
import time

import numpy as np

EXE = "/home/hardwaresecurity/hw_two_level/hardware_security_project/measure/cacheprobe"
OUT = sys.argv[1]
if len(sys.argv) > 2 and "," in sys.argv[2]:              # explicit list of sets: "5,67,..." (3rd arg ignored)
    SETS = [int(x) for x in sys.argv[2].split(",") if x]
    FIRST = SETS[0]
else:
    FIRST = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    LAST = int(sys.argv[3]) if len(sys.argv) > 3 else 1023
    SETS = list(range(FIRST, LAST + 1))
COND = sys.argv[4] if len(sys.argv) > 4 else "none,none"
R = 32

# Probe streams (identical for every set). Pool lines 0..23 all map to the set.
streams = {
    "cyc18x4": list(range(18)) * 4,                                   # thrash probe: 18 lines > 16 ways
    "reuse_scan": list(range(12)) * 2 + list(range(12, 24)) + list(range(12)),
}
rng = np.random.default_rng(77)
for j in range(6):
    p = int(rng.integers(17, 25))
    streams[f"rand{j}"] = rng.integers(0, p, size=80).tolist()
names = list(streams)
IN = f"/tmp/sweep_in_{FIRST}.txt"
with open(IN, "w") as f:
    f.write(f"{len(names)}\n" + "".join(f"{len(streams[n])} " + " ".join(map(str, streams[n])) + "\n" for n in names))

ncond = len(COND.split(","))
t0 = time.time()
for S in SETS:
    rec = {"set": S, "cond": COND, "R": R, "streams": names}
    for attempt in range(3):
        out = f"/tmp/sweep_out_{FIRST}.txt"
        r = subprocess.run([EXE, "--stream", "--tiers", "--set", str(S), "--core", "0", "--ways", "16", "--pool", "24",
                            "--repeats", str(R), "--buf-mb", "128", "--l1-ways", "6", "--precond-cycle", COND,
                            "--in", IN, "--out", out], capture_output=True, text=True)
        rec["selftest"] = [l.split("capacity: ")[1].split(" lines")[0] + (" (traffic)" if "traffic" in l else "")
                           for l in r.stderr.splitlines() if l.startswith("[selftest]")]
        rec["attempts"] = attempt + 1
        if r.returncode == 0:
            lines = open(out).read().splitlines()
            assert len(lines) == len(names) * ncond
            # counts[c][stream] = list of "nL1,nHit"
            rec["counts"] = [[lines[i * ncond + c] for i in range(len(names))] for c in range(ncond)]
            rec["ok"] = True
            break
        rec["ok"] = False
        rec["error"] = [l for l in r.stderr.splitlines() if l.startswith("[err]")][:1]
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")
    if S % 32 == 0:
        print(f"set {S}  ({time.time() - t0:.0f}s)", flush=True)
print("done", time.time() - t0)
