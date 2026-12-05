"""Tiger Lake: does heavy memory traffic from ANOTHER process turn L3 keeping back on?

A new engine process starts with keeping on; idle time does not bring it back. Starting a process
also zeroes 256 MB, so this tests whether bulk traffic (not the process itself) resets a global
keep/drop predictor. One engine process (core 2) runs throughout; between groups of samples a
helper on core 0 does one of:
  idle  : sleep 2 s
  alloc : allocate and fill 256 MB (page zeroing + writes)
  read  : allocate 256 MB, then read it 4 times (one fill, mostly reads)
Per sample: fraction of L3 candidates kept (< 120 TSC), plus L2 / DRAM reference medians.
"""
import subprocess
import sys

import numpy as np

from cpl.data.l3_engine import THR_L3_DRAM, L3Engine

BASE = [100 + 37 * k for k in range(16)]
FLIPS = (0x400, 0x800, 0xC00)
PY = sys.executable
HELP = {
    "idle": "import time; time.sleep(2)",
    "alloc": "import numpy as np; a=np.ones(1<<25); print(int(a.sum()))",
    "read": "import numpy as np; a=np.ones(1<<25); s=sum(float(a.sum()) for _ in range(4)); print(int(s))",
}


class Sampler:
    def __init__(self, e, rng):
        n = e.npages * 8
        self.e, self.rng = e, rng
        self.tgt = {s: list(rng.permutation(n)) for s in BASE}
        self.psh = {s: [(s ^ f, int(i)) for f in FLIPS for i in rng.permutation(n)] for s in BASE}
        for s in BASE:
            rng.shuffle(self.psh[s])

    def sample(self, per=2):
        prog, kinds = [], []
        for s in BASE:
            for _ in range(per):
                for kind in self.rng.permutation(["L2", "DRAM", "L3?"]):
                    x = int(self.tgt[s].pop())
                    if kind == "DRAM":
                        prog += [("f", s, x), ("a", s, x)]
                    elif kind == "L2":
                        prog += [("f", s, x), ("l", s, x), ("a", s, x)]
                    else:
                        prog += [("f", s, x), ("l", s, x)]
                        prog += [("l", ps, i) for ps, i in (self.psh[s].pop() for _ in range(28))]
                        prog += [("a", s, x)]
                    kinds.append(kind)
        t = self.e.ops(prog, npush=1).astype(int)
        kinds = np.array(kinds)
        l3 = t[kinds == "L3?"]
        return (f"kept {float((l3 <= THR_L3_DRAM).mean()):.2f}  L3? med {int(np.median(l3)):3d}  "
                f"L2 {int(np.median(t[kinds == 'L2'])):3d}  DRAM {int(np.median(t[kinds == 'DRAM'])):3d}")


def main():
    plan = sys.argv[1:] or ["idle", "alloc", "idle", "read", "idle", "alloc"]
    with L3Engine() as e:
        sm = Sampler(e, np.random.default_rng(9))
        print("start:", " | ".join(sm.sample() for _ in range(3)), flush=True)
        for h in plan:
            subprocess.run(["taskset", "-c", "0", PY, "-c", HELP[h]], check=True, capture_output=True)
            print(f"after {h:5s}:", " | ".join(sm.sample() for _ in range(3)), flush=True)


if __name__ == "__main__":
    main()
