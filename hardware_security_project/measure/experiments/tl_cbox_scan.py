"""Tiger Lake: find an L3 (CBox) counter event that separates storing an L2 victim from dropping it.

The core's L2 sends ~all victims out in both modes (tl_pmc_trial.py), so the L3 decides. Client
CBox events have no names in perf here, so raw (event, umask) codes are scanned. Two engine calls
with the same traffic: 30 blocks of 32 follower trials + 4 items of 29 fresh loads, the items in
leader sets (-> drop mode) or in ordinary sets (-> keep mode). perf counts all 4 CBoxes system-wide
around each call. Candidates whose count per trial differs between the modes are printed.
Needs kernel.perf_event_paranoid <= 0.

    python tl_cbox_scan.py
"""
import signal
import subprocess
import time

import numpy as np

from cpl.data.l3_engine import L3Engine
from tl_counter import THR, Prog, REST

CANDIDATES = [(0x34, u) for u in (0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x11, 0x21, 0x41, 0x81,
                                   0x12, 0x14, 0x18, 0x28, 0x48, 0x88, 0x1F, 0x2F, 0x8F, 0xF1, 0xF2, 0xF4,
                                   0xF8, 0xFF)] + \
             [(0x22, u) for u in (0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0xFF)] + \
             [(e, 0x01) for e in (0x80, 0x81, 0x84, 0x35, 0x36, 0x37, 0x31, 0x32, 0x33, 0x23, 0x24)]


def counted_call(e, prog, ev, um):
    spec = ",".join(f"uncore_cbox_{b}/event={ev:#x},umask={um:#x}/" for b in range(4))
    pp = subprocess.Popen(["perf", "stat", "-a", "-x", ",", "-e", spec], stderr=subprocess.PIPE, text=True)
    time.sleep(0.15)
    t = e.ops(prog, npush=1)
    pp.send_signal(signal.SIGINT)
    err = pp.communicate()[1]
    tot = 0
    for line in err.splitlines():
        f = line.split(",")
        if f and f[0].isdigit():
            tot += int(f[0])
        elif f and f[0].startswith("<not"):
            return t, None
    return t, tot


def program(rng, n, mode):
    p = Prog(rng, n)
    prog = p.ftrials(48, timed=False)
    for _ in range(30):
        prog += p.ftrials(32)
        if mode == "drop":
            prog += p.fresh(4 * 29, "conc")
        else:
            for _ in range(4):
                s = int(rng.choice(REST))
                prog += [("l", s, int(x)) for x in rng.integers(n, size=29)]
    return prog


def main():
    rng = np.random.default_rng(101)
    with L3Engine() as e:
        n = e.npages * 8
        for ev, um in CANDIDATES:
            vals = {"keep": [], "drop": []}
            tdrop = {"keep": [], "drop": []}
            for rep in range(2):
                for mode in ("keep", "drop"):
                    t, c = counted_call(e, program(rng, n, mode), ev, um)
                    if c is None:
                        break
                    vals[mode].append(c / len(t)); tdrop[mode].append(float((t >= THR).mean()))
            if not vals["drop"]:
                print(f"ev {ev:#04x} um {um:#04x}: not supported", flush=True)
                continue
            k, d = np.mean(vals["keep"]), np.mean(vals["drop"])
            flag = "  <==" if abs(d - k) > 5 and abs(d - k) > 0.25 * max(k, d) else ""
            print(f"ev {ev:#04x} um {um:#04x}: per trial keep {k:8.1f}  drop {d:8.1f}   "
                  f"(timing drop {np.mean(tdrop['keep']):.2f} / {np.mean(tdrop['drop']):.2f}){flag}", flush=True)


if __name__ == "__main__":
    main()
