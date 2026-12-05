"""Tiger Lake: do the L2 eviction counters show the L3 keep/drop decision directly?

Counts core 2 (the engine's core) with perf around each engine call (needs
kernel.perf_event_paranoid <= 0):
  l2_lines_out.silent      clean lines dropped by L2 without telling the L3
  l2_lines_out.non_silent  lines sent out of L2 (to the L3)
  l2_lines_in.all          L2 fills
Each call is a stream of follower trials (dead lines), either alone (keep) or with fresh loads in
leader sets interleaved (drop). If silent / (silent + non_silent) tracks the timing-based drop rate,
the counters read the mode without timing.
"""
import signal
import subprocess
import time

import numpy as np

from cpl.data.l3_engine import L3Engine
from tl_counter import THR, Prog

EVENTS = ["l2_lines_out.silent", "l2_lines_out.non_silent", "l2_lines_in.all"]


class Perf:
    def __init__(self, core=2):
        self.core = core

    def __enter__(self):
        self.p = subprocess.Popen(["perf", "stat", "-C", str(self.core), "-x", ",", "-e", ",".join(EVENTS)],
                                  stderr=subprocess.PIPE, text=True)
        time.sleep(0.2)
        return self

    def __exit__(self, *a):
        self.p.send_signal(signal.SIGINT)
        err = self.p.communicate()[1]
        self.counts = {}
        for line in err.splitlines():
            f = line.split(",")
            if len(f) > 2 and f[2] in EVENTS:
                self.counts[f[2]] = int(f[0]) if f[0].isdigit() else -1


def main():
    rng = np.random.default_rng(81)
    with L3Engine() as e:
        n = e.npages * 8
        for rep in range(4):
            for mode in ("keep", "drop", "keep", "drop"):
                p = Prog(rng, n)
                prog = p.ftrials(48, timed=False)
                for _ in range(30):
                    prog += p.ftrials(32)
                    if mode == "drop":
                        prog += p.fresh(4 * 29, "conc")
                with Perf() as pf:
                    t = e.ops(prog, npush=1)
                c = pf.counts
                drop = float((t >= THR).mean())
                s, ns, fin = c.get(EVENTS[0], -1), c.get(EVENTS[1], -1), c.get(EVENTS[2], -1)
                trials = len(t)
                print(f"rep {rep} {mode}: timing drop {drop:.2f} | per trial: silent {s / trials:6.1f}  "
                      f"non_silent {ns / trials:6.1f}  l2_in {fin / trials:6.1f}  silent frac {s / max(s + ns, 1):.2f}",
                      flush=True)


if __name__ == "__main__":
    main()
