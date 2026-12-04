"""Run crafted streams through the probe (--tiers) and print each access's L1/L2/DRAM counts.
Usage (as root): crafted.py   -- streams are defined below; D = drain L1 (-1)."""
import subprocess
EXE = "/home/hardwaresecurity/hw_two_level/hardware_security_project/measure/cacheprobe"
R = 64
X = 0
hot = []
for a in range(1, 24): hot += [X, a]
tests = {
    "T1 X kept hot in L1 while A1..A23 stream through, then D, then X": hot + [X, -1, X],
    "T2 control: X once, A1..A23, then D, then X":                   [X] + list(range(1, 24)) + [-1, X],
    "T3 control: X once, A1..A8 (fits L2), then D, then X":          [X] + list(range(1, 9)) + [-1, X],
}
with open("/tmp/crafted_in.txt", "w") as f:
    f.write(f"{len(tests)}\n")
    for s in tests.values():
        f.write(f"{len(s)} " + " ".join(map(str, s)) + "\n")
r = subprocess.run([EXE, "--stream", "--tiers", "--core", "0", "--ways", "16", "--pool", "24",
                    "--repeats", str(R), "--buf-mb", "256", "--l1-fill", "32",
                    "--in", "/tmp/crafted_in.txt", "--out", "/tmp/crafted_out.txt"],
                   capture_output=True, text=True, check=True)
print("\n".join(l for l in r.stderr.splitlines() if "cut=" in l))
for (name, s), line in zip(tests.items(), open("/tmp/crafted_out.txt").read().splitlines()):
    toks = line.split()
    print(f"\n{name}")
    def lab(i):
        if toks[i] == "D":
            return "  D (drain L1)"
        l1, hit = map(int, toks[i].split(","))
        return f"  L1={l1:2d} L2={hit - l1:2d} DRAM={R - hit:2d}"
    xs = [i for i, b in enumerate(s) if b == X]
    print("  X accesses before the end, all L1?",
          all(toks[i] != "D" and int(toks[i].split(",")[0]) >= R - 2 for i in xs[1:-1]) if len(xs) > 2 else "n/a")
    for i in range(len(s) - 3, len(s)):
        tag = "D" if s[i] == -1 else ("X" if s[i] == X else f"A{s[i]}")
        print(f"  pos {i:2d} {tag:3s}{lab(i)}")
