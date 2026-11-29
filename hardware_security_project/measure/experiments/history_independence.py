"""History-independence test of the per-repeat reset (run as root on the Celeron).

A reset is only valid if what ran BEFORE it cannot change what is measured after it.
Repeatability (all 64 repeats agree) does not show that: every repeat of a stream is
preceded by the same stream. Here each measured stream M is run in three variants:
  M          the stream alone
  M + JA     followed by junk JA (random accesses to the same pool lines)
  M + JB     followed by different junk JB
Before every repeat the engine runs the reset, so in the two junk variants the reset
always follows different junk. Only M's positions are compared: if the reset erases the
history, M's per-access tier labels (L1 / L2 / DRAM) are identical in all three variants.
Run once with each reset mode; the old "l1" reset is the control (it is expected to leak).

Usage: history_independence.py <reset: sync|l1> <out.json> [n=2000]
"""
import json
import random
import subprocess
import sys

EXE = "/home/hardwaresecurity/hw_two_level/hardware_security_project/measure/cacheprobe"
RESET, OUTJ = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
R, W, POOL = 64, 16, 24
rng = random.Random(41)
items = []
for i in range(N):
    p = rng.randint(8, POOL)
    m = [rng.randrange(p) for _ in range(rng.randint(32, 96))]
    ja = [rng.randrange(POOL) for _ in range(48)]
    jb = [rng.randrange(POOL) for _ in range(48)]
    items.append((m, ja, jb))
streams = []
for m, ja, jb in items:                      # interleaved, so slow drift hits all variants alike
    streams += [m, m + ja, m + jb]
IN, OUT = f"/tmp/hi_in_{RESET}.txt", f"/tmp/hi_out_{RESET}.txt"
with open(IN, "w") as f:
    f.write(f"{len(streams)}\n" + "".join(f"{len(s)} " + " ".join(map(str, s)) + "\n" for s in streams))
r = subprocess.run([EXE, "--stream", "--tiers", "--core", "0", "--ways", str(W), "--pool", str(POOL),
                    "--repeats", str(R), "--buf-mb", "256", "--min-detect", "0.6", "--l1-fill", "32",
                    "--l1-ways", "6", "--reset", RESET, "--in", IN, "--out", OUT],
                   capture_output=True, text=True)
print("engine exit", r.returncode, [l for l in r.stderr.splitlines() if l.startswith(("[selftest]", "[err]", "[calib3] L1|L2"))])
if r.returncode != 0:
    sys.exit(1)
rows = [ln.split() for ln in open(OUT) if ln.strip()]
assert len(rows) == len(streams)


def tiers(row, L):
    out = []
    for tok in row[:L]:
        n1, nh = map(int, tok.split(","))
        out.append(0 if n1 > R / 2 else 1 if nh > R / 2 else 2)   # 0 L1, 1 L2, 2 DRAM
    return out


acc = diff_a = diff_b = diff_ab = 0
l2acc = l2diff = 0
streams_diff = 0
for k, (m, _, _) in enumerate(items):
    L = len(m)
    t0, ta, tb = (tiers(rows[3 * k + j], L) for j in range(3))
    acc += L
    da = sum(x != y for x, y in zip(t0, ta)); db = sum(x != y for x, y in zip(t0, tb))
    dab = sum(x != y for x, y in zip(ta, tb))
    diff_a += da; diff_b += db; diff_ab += dab
    for x, y, z in zip(t0, ta, tb):
        if x != 0:                                                  # L1 miss in the base variant
            l2acc += 1; l2diff += (x != y) or (x != z)
    streams_diff += (da + db + dab) > 0
res = {"reset": RESET, "streams": N, "accesses": acc,
       "tier_differs_alone_vs_junkA": diff_a / acc, "tier_differs_alone_vs_junkB": diff_b / acc,
       "tier_differs_junkA_vs_junkB": diff_ab / acc,
       "L1-miss accesses whose tier differs in any variant": l2diff / max(l2acc, 1),
       "streams with any difference": streams_diff / N}
print(json.dumps(res, indent=1))
json.dump(res, open(OUTJ, "w"), indent=1)
