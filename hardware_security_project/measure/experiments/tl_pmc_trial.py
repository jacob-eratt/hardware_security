"""Tiger Lake: per-trial L2 eviction counters vs the timing-based keep/drop outcome.

Each follower trial: c, flush x, load x, 28 fresh pushers (x's L2 set, other L3 set), c, timed re-read.
The counter deltas between the two c ops count, for this trial's push-out, the L2 victims dropped
silently vs sent out (to the L3), and the L2 fills. Streams in keep mode (followers only) and drop
mode (fresh leader-set loads interleaved). If the counters show the decision, silent should be
near 0 in keep mode and near the number of evictions in drop mode, and match the timed outcome.
"""
import numpy as np

from cpl.data.l3_engine import L3Engine
from tl_counter import THR, FLIPS, REST, Prog


def stream(e, rng, n, mode, blocks=30):
    p = Prog(rng, n)
    prog = p.ftrials(48, timed=False)
    for _ in range(blocks):
        for s in rng.choice(REST, 32):
            s, x = int(s), int(rng.integers(n))
            prog += [("c", 0, 0), ("f", s, x), ("l", s, x)]
            prog += [("l", s ^ int(rng.choice(FLIPS)), int(i)) for i in rng.integers(n, size=28)]
            prog += [("c", 0, 0), ("a", s, x)]
        if mode == "drop":
            prog += p.fresh(4 * 29, "conc")
    t, pm = e.ops_pmc(prog, npush=1)
    dl = (pm[1::2].astype(np.int64) - pm[0::2].astype(np.int64))
    return t >= THR, dl


def main():
    rng = np.random.default_rng(91)
    with L3Engine() as e:
        n = e.npages * 8
        allx, alld = [], []
        for rep in range(3):
            for mode in ("keep", "drop"):
                drop, dl = stream(e, rng, n, mode)
                allx.append(dl); alld.append(drop)
                kept, dr = ~drop, drop
                f = lambda m, j: dl[m, j].mean() if m.any() else float("nan")
                print(f"rep {rep} {mode}: timing drop {drop.mean():.2f} | mean per trial  "
                      f"silent {dl[:, 0].mean():5.1f}  non_silent {dl[:, 1].mean():5.1f}  l2_in {dl[:, 2].mean():5.1f}"
                      f"  || silent when kept {f(kept, 0):5.1f}, when dropped {f(dr, 0):5.1f}", flush=True)
        x, d = np.concatenate(allx), np.concatenate(alld)
        frac = x[:, 0] / np.maximum(x[:, 0] + x[:, 1], 1)
        print("silent fraction histogram (kept trials):   ", np.histogram(frac[~d], bins=np.linspace(0, 1, 11))[0])
        print("silent fraction histogram (dropped trials):", np.histogram(frac[d], bins=np.linspace(0, 1, 11))[0])
        np.savez("tl_pmc_trial.npz", deltas=x, drop=d)


if __name__ == "__main__":
    main()
