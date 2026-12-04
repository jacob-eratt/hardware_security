"""Global-state test v2 (run as root on the Celeron), with conditioning traffic that
provably avoids the target set (skip-whole-page rule; the engine's capacity self-test
runs under the traffic and the engine refuses to measure if it fails).

Same streams, same physical L2 set, measured under 4 conditions in one engine run:
  none, fit, none, fit
fit vs fit and none vs none are the noise baselines; none vs fit is the effect.
"""
import subprocess

import numpy as np

EXE = "/home/hardwaresecurity/hw_two_level/hardware_security_project/measure/cacheprobe"
R, N, SEED = 64, 200, 31
COND = ["none", "fit", "none", "fit"]
IN, OUT = "/tmp/gs2_in.txt", "/tmp/gs2_out.txt"

rng = np.random.default_rng(SEED)
streams = []
for _ in range(N):
    p = int(rng.integers(17, 25))
    streams.append(rng.integers(0, p, size=int(rng.integers(64, 97))).tolist())
with open(IN, "w") as f:
    f.write(f"{N}\n" + "".join(f"{len(s)} " + " ".join(map(str, s)) + "\n" for s in streams))

r = subprocess.run([EXE, "--stream", "--tiers", "--core", "0", "--ways", "16", "--pool", "24", "--repeats", str(R),
                    "--buf-mb", "256", "--l1-ways", "6", "--precond-cycle", ",".join(COND),
                    "--in", IN, "--out", OUT], capture_output=True, text=True)
print("engine exit", r.returncode)
print("\n".join(l for l in r.stderr.splitlines() if l.startswith(("[precond]", "[selftest]", "[calib3] L1|", "[err]", "[warn]"))))
if r.returncode != 0:
    raise SystemExit("engine refused to measure; NO RESULTS")
lines = open(OUT).read().splitlines()
assert len(lines) == N * len(COND), len(lines)

tiers, amb = [[None] * N for _ in COND], [[0, 0] for _ in COND]
for i in range(N):
    for c in range(len(COND)):
        l1, hit = np.array([list(map(int, tok.split(","))) for tok in lines[i * len(COND) + c].split()]).T
        p1, p2, p3 = l1 / R, (hit - l1) / R, (R - hit) / R
        tiers[c][i] = np.where(p1 > 0.5, 0, np.where(p2 > p3, 1, 2))
        m = p1 <= 0.5
        q = p2[m] / np.maximum(1 - p1[m], 1e-9)
        amb[c][0] += int(((q > 0.25) & (q < 0.75)).sum()); amb[c][1] += int(m.sum())


def compare(a, b):
    ta, tb = np.concatenate(tiers[a]), np.concatenate(tiers[b])
    both_miss = (ta != 0) & (tb != 0)
    return {"L1 label differs": int(((ta == 0) != (tb == 0)).sum()),
            "L2-vs-DRAM differs (of L1 misses)": f"{int((ta[both_miss] != tb[both_miss]).sum())}"
                                                 f"/{int(both_miss.sum())} = {float((ta[both_miss] != tb[both_miss]).mean()):.4f}",
            "streams with any difference": f"{sum(int((tiers[a][i] != tiers[b][i]).any()) for i in range(N))}/{N}"}


for name, a, b in (("noise baseline: none vs none", 0, 2), ("noise baseline: fit vs fit", 1, 3),
                   ("EFFECT: none vs fit (pair 1)", 0, 1), ("EFFECT: none vs fit (pair 2)", 2, 3)):
    print(f"== {name}: {compare(a, b)}")
print("L2 hit rate on L1 misses, and accesses that flip across the 64 repeats, per condition:")
for c, name in enumerate(COND):
    t = np.concatenate(tiers[c])
    print(f"  {c}:{name:5s} L2|miss hit rate {float((t[t != 0] == 1).mean()):.4f}   flips {amb[c][0]}/{amb[c][1]} = {amb[c][0] / amb[c][1]:.4f}")
