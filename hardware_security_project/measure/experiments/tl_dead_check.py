"""Tiger Lake: are only 'dead' L2 victims dropped?

Intel (Skylake-SP BIOS option 'LLC dead line alloc'): when lines leave the MLC (L2), the core can
flag them 'dead' (not likely to be read again), and the LLC may drop dead lines instead of filling
them. Our targets are loaded once and never hit in L2: textbook dead lines. Test, in drop mode
(leader-set fresh loads interleaved) and in keep mode (followers only):
  dead : load x, 16 pushers (x leaves L1, stays in L2), 28 more pushers (x leaves L2), timed re-read
  live : load x, 16 pushers, load x again (an L2 hit), 28 more pushers, timed re-read
  live2: as live, with two L2 hits
`python tl_dead_check.py series`: long single-call streams, per-block dead vs live drop rate.
Pushers: x's L2 set (so also its L1 set), bit 16/17 flipped (other L3 set).
"""
import numpy as np

from cpl.data.l3_engine import L3Engine
from tl_counter import THR, Prog, FLIPS, REST


def trial(rng, n, kind):
    s, x = int(rng.choice(REST)), int(rng.integers(n))
    ps = [("l", s ^ int(rng.choice(FLIPS)), int(i)) for i in rng.integers(n, size=16 + 16 + 28)]
    p = [("f", s, x), ("l", s, x)] + ps[:16]
    if kind in ("live", "live2"):
        p += [("l", s, x)]
    if kind == "live2":
        p += ps[16:32] + [("l", s, x)]
    return p + ps[32:] + [("a", s, x)]


def series(e, rng, n, blocks=60, drive_every=0):
    """Per-block drop rate of dead and live lines in one long call (drive: A-set fresh loads)."""
    p = Prog(rng, n)
    prog, kinds = p.ftrials(48, timed=False), []
    for b in range(blocks):
        for k in rng.permutation(["dead", "live"] * 12):
            prog += trial(rng, n, k); kinds.append(k)
        if drive_every and b % drive_every == 0:
            prog += p.fresh(4 * 29, "conc")
    d = (e.ops(prog, npush=1) >= THR).reshape(blocks, 24)
    kinds = np.array(kinds).reshape(blocks, 24)
    return [(d[i][kinds[i] == "dead"].mean(), d[i][kinds[i] == "live"].mean()) for i in range(blocks)]


def main_series():
    rng = np.random.default_rng(72)
    sym = lambda v: " .:-=+*#%@"[min(9, int(v * 10))] if v > 0.04 else " "
    with L3Engine() as e:
        n = e.npages * 8
        for rep in range(4):
            for drive in (0, 6):
                r = series(e, rng, n, drive_every=drive)
                print(f"rep {rep} drive/{drive or '-'}  dead [{''.join(sym(a) for a, _ in r)}]", flush=True)
                print(f"               live [{''.join(sym(b) for _, b in r)}]", flush=True)


def main():
    rng = np.random.default_rng(71)
    with L3Engine() as e:
        n = e.npages * 8
        for rep in range(3):
            for mode in ("drop", "keep"):
                p = Prog(rng, n)
                prog, kinds = p.ftrials(48, timed=False), []
                for blk in range(40):
                    for k in rng.permutation(["dead", "live", "live2"] * 8):
                        prog += trial(rng, n, k); kinds.append(k)
                    if mode == "drop":
                        prog += p.fresh(4 * 29, "conc")
                t = e.ops(prog, npush=1)
                kinds = np.array(kinds)
                d = t >= THR
                row = "  ".join(f"{k} {d[kinds == k][len(kinds) // 6:].mean():.2f}" for k in ("dead", "live", "live2"))
                print(f"rep {rep} {mode} mode: dropped  {row}", flush=True)


if __name__ == "__main__":
    import sys
    main_series() if "series" in sys.argv else main()
