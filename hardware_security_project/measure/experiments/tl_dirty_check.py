"""Tiger Lake L3: are CLEAN L2 victims dropped while DIRTY ones are kept?

Per sample: flush x, then either load it (clean) or store to it (dirty), push it out of L2,
re-read it timed (> 120 TSC = from DRAM = the L3 did not keep it). Clean and dirty samples are
interleaved, sampled about once a second for a while, from a fresh engine process."""
import json
import sys
import time

import numpy as np

from cpl.data.l3_engine import THR_L3_DRAM, L3Engine


def main():
    secs = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    rng = np.random.default_rng(5)
    sets = (100, 517, 1500, 2000)
    with L3Engine() as e:
        t0 = time.time()
        while time.time() - t0 < secs:
            prog, kind = [], []
            for s in sets:
                for x in rng.choice(e.npages * 8, 32, replace=False):
                    k = "w" if rng.random() < 0.5 else "l"
                    prog += [("f", s, int(x)), (k, s, int(x)), ("a", s, int(x))]; kind.append(k)
            t = e.ops(prog)
            kind = np.array(kind)
            miss = t > THR_L3_DRAM
            print(f"t={time.time() - t0:4.0f}s  clean miss {miss[kind == 'l'].mean():.2f}  "
                  f"dirty miss {miss[kind == 'w'].mean():.2f}  "
                  f"median cycles clean {int(np.median(t[kind == 'l']))} dirty {int(np.median(t[kind == 'w']))}",
                  flush=True)
            time.sleep(1)


if __name__ == "__main__":
    main()
