"""Tiger Lake: is the L2 set index just PA bits 6-15?

tl_l2_push.py: even 128 pushers that share PA bits 6-15 with x leave x an L2 hit ~50-75% of the time.
If L2 used plain bits 6-15 that is impossible for a 20-way L2. Pusher sets that share bits 6-15 with x:
  samepage : same 2 MiB page as x (PA bits 21+ equal), all (h, flip) combos except x: 31 lines
  sameh    : random pages, same h as x (PA bits 18-20 equal), flips 0x400/0x800/0xC00
  samepg_h : same page AND same h, flips 0x400/0x800/0xC00 only: 3 lines (control)
  random   : random pages and h, flips 0x400/0x800/0xC00 (as before)
P pushers each (cycled if the set is small). Prints how often x is still an L2 hit (<80).

    python tl_l2_index.py [trials]
"""
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine
from tl_counter import THR, REST


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    rng = np.random.default_rng(291)
    with L3Engine() as e:
        n = e.npages * 8
        FL = (0x400, 0x800, 0xC00)
        for P in (31, 64):
            for kind in ("samepage", "sameh", "samepg_h", "random"):
                prog = []
                for _ in range(trials):
                    s = int(rng.choice(REST)) & 0x3FF
                    x = int(rng.integers(n))
                    pg, h = x // 8, x % 8
                    if kind == "samepage":
                        pool = [(s ^ f, pg * 8 + hh) for f in (0,) + FL for hh in range(8) if not (f == 0 and hh == h)]
                    elif kind == "samepg_h":
                        pool = [(s ^ f, x) for f in FL]
                    else:
                        pool = None
                    lines = []
                    for j in range(P):
                        if pool is not None:
                            lines.append(pool[j % len(pool)])
                        elif kind == "sameh":
                            lines.append((s ^ int(rng.choice(FL)), int(rng.integers(e.npages)) * 8 + h))
                        else:
                            lines.append((s ^ int(rng.choice(FL)), int(rng.integers(n))))
                    prog += [("f", s, x), ("l", s, x)] + [("l", a, b) for a, b in lines] + [("a", s, x)]
                v = e.ops(prog, npush=1).astype(int)
                print(f"P={P} {kind:8s}: x still in L2 {(v < 80).mean():.2f}   80-159 {((v >= 80) & (v < THR)).mean():.2f}   >=160 {(v >= THR).mean():.2f}", flush=True)


if __name__ == "__main__":
    main()
