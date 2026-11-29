"""Same capacity streams through the old C loop (--no-jit) and the generated code."""
import subprocess, sys
EXE = "/home/hardwaresecurity/hw_two_level/hardware_security_project/measure/cacheprobe"
R = 64
tests = {f"L1: {k+1} distinct, reuse first": list(range(k + 1)) + [0] for k in (4, 5, 6)}
tests.update({f"L2: {k+1} distinct, D, reuse first": list(range(k + 1)) + [-1, 0] for k in (15, 16)})
X = 0; hot = []
for a in range(1, 24): hot += [X, a]
tests["inclusion T1: X hot in L1, 23 new, D, X"] = hot + [X, -1, X]
tests["inclusion T3: X, 8 new, D, X"] = [X] + list(range(1, 9)) + [-1, X]
with open("/tmp/cap2_in.txt", "w") as f:
    f.write(f"{len(tests)}\n")
    for s in tests.values():
        f.write(f"{len(s)} " + " ".join(map(str, s)) + "\n")
for mode in (["--no-jit"], []):
    r = subprocess.run([EXE, "--stream", "--tiers", "--core", "0", "--ways", "16", "--pool", "24", "--repeats", str(R),
                        "--buf-mb", "256", "--l1-fill", "32", "--in", "/tmp/cap2_in.txt", "--out", "/tmp/cap2_out.txt"] + mode,
                       capture_output=True, text=True)
    print(f"=== {'OLD C loop (--no-jit)' if mode else 'GENERATED CODE'}   exit={r.returncode}")
    print("\n".join(l for l in r.stderr.splitlines() if l.startswith(("[selftest]", "[calib3] L1|"))))
    for name, line in zip(tests, open("/tmp/cap2_out.txt").read().splitlines()):
        l1, hit = map(int, line.split()[-1].split(","))
        print(f"  {name:42s} last access: L1={l1:2d} L2={hit - l1:2d} DRAM={R - hit:2d}")
