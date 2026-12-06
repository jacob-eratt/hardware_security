"""Tiger Lake L3: fit the keep/drop mode counter of the follower sets from adaptive recordings.

Hand-written model of a follower stream (cpl.data.tl_l3_stream_dataset record-adaptive raw chunks):
  - one shared counter c in [0, 1]; per follower step, before the access:
        c += up * drv_hits - down * drv_fresh          (clamped to [0, 1])
    drv_hits = leader lines hit for the first time since they came from DRAM (keep evidence),
    drv_fresh = new leader lines loaded (drop evidence)
  - mode: keep once c >= hi, drop once c <= lo (hysteresis; lo = hi: a plain threshold)
  - follower set: the in-set rule (tl_policy_model.L3Set); a hit updates the age; a miss inserts the
    line in keep mode and does not store it in drop mode
The counter runs on across streams in recording order (it is global and the recorder does not reset
it). Prints the accuracy of the best parameters on the fit chunks and on held-out chunks.

    python tl_counter_fit.py <raw dir> [fit chunks] [eval raw dir]
"""
import glob
import itertools
import sys

import numpy as np

from tl_policy_model import L3Set

THR = 160


def load(raw, nmax=None):
    """Streams in recording order: (accesses, hits, drv_fresh, drv_hits, phase) per stream."""
    out = []
    for f in sorted(glob.glob(f"{raw}/chunk_*.npz"))[:nmax]:
        d = np.load(f)
        acc, hit = d["accesses"], d["lat"][0] < THR
        fr, hi, ph = d["drv_fresh"], d["drv_hits"], d["phase"]
        o = 0
        for L in d["lens"]:
            out.append((acc[o:o + L], hit[o:o + L], fr[o:o + L], hi[o:o + L], ph[o:o + L]))
            o += L
    return out


def run(streams, up, down, lo, hi, c0=0.5, collect=False, preds=None, lag=0):
    c, keep = c0, c0 >= hi
    ok = n = 0
    modes = [] if collect else None
    pend = 0                                   # lag=1: reused lines count when they leave L2 (next step)
    for acc, hit, fr, hh, _ in streams:
        S = L3Set("tl")
        for a, h, f, k in zip(acc, hit, fr, hh):
            if lag:
                k, pend = pend, k
            c = min(1.0, max(0.0, c + up * k - down * f))
            if c >= hi:
                keep = True
            elif c <= lo:
                keep = False
            p = S.lookup(int(a))
            if not p and keep:
                S.access(int(a))
            ok += p == h; n += 1
            if preds is not None:
                preds.append(p)
            if collect:
                modes.append(keep)
    return (ok / n, modes) if collect else ok / n


def run_feedback(streams, up, down, lo, hi, c0=0.5, margin=0.05, fix_state=True, fix_mode=False, preds=None, lag=0):
    """As run(), but after each access the measured outcome is known (online prediction): the set
    state is corrected (a line found missing is dropped; a line found present is put in the place
    the rule would evict next) and the mode is resynced from what follower lines reveal (a line
    stored after a miss -> keep; a line inserted in keep mode but missing at its next access -> drop)."""
    c = c0
    keep_prev = c0 >= hi
    ok = n = 0
    pend = 0
    for acc, hit, fr, hh, _ in streams:
        S = L3Set("tl")
        stored_at_miss = {}                     # line -> mode the model assumed when it last missed
        for a, h, f, k in zip(acc, hit, fr, hh):
            a = int(a)
            if lag:
                k, pend = pend, k
            c = min(1.0, max(0.0, c + up * k - down * f))
            p = a in S
            ok += p == h; n += 1
            if preds is not None:
                preds.append(p)
            if fix_mode and a in stored_at_miss:
                was_keep = stored_at_miss.pop(a)
                if h and not was_keep and c < hi:           # it was stored: the mode was keep
                    c = hi + margin
                elif not h and was_keep and c > lo:         # not stored: the mode was drop
                    c = lo - margin
            keep = c >= hi if c >= hi or c <= lo else keep_prev
            keep_prev = keep
            if h:
                if not p and fix_state:                     # present though the model lost it
                    if None not in S.tag:
                        while not any(x is not None and g == 3 for x, g in zip(S.tag, S.age)):
                            S.age = [min(3, g + 1) for g in S.age]
                        i = S.age.index(3)
                    else:
                        i = S.tag.index(None)
                    S.tag[i] = a; S.age[i] = 2
                S.lookup(a)
            else:
                if p and fix_state:                         # gone though the model kept it
                    i = S.tag.index(a); S.tag[i] = None; S.age[i] = 0
                stored_at_miss[a] = keep
                if keep:
                    S.access(a)
    return ok / n


BEST = (0.012, 0.012 / 16, 0.5, 0.5)    # up, down, lo, hi (fit on tl_l3_adapt2_raw, 2026-12-05)


def main():
    raw = sys.argv[1]
    nfit = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    streams = load(raw, nfit)
    print(f"{len(streams)} fit streams, {sum(len(s[0]) for s in streams)} accesses", flush=True)
    for k in ("always keep", "always drop"):
        print(f"  {k}: {run(streams, 0, 0, 0.5, 0.5, c0=1.0 if k == 'always keep' else 0.0):.4f}", flush=True)
    res = []
    ups = [0.005, 0.0065, 0.008, 0.01, 0.012]
    ratios = [10, 12, 14, 16, 20, 24]                # up / down
    gaps = [0.0, 0.1]
    for up, r, gap in itertools.product(ups, ratios, gaps):
        down = up / r
        lo, hi = 0.5 - gap / 2, 0.5 + gap / 2
        acc = run(streams, up, down, lo, hi)
        res.append((acc, up, down, lo, hi))
        print(f"  up {up:.4f} down {down:.5f} (ratio {r}) lo {lo:.1f} hi {hi:.1f}: {acc:.4f}", flush=True)
    res.sort(reverse=True)
    best = res[0]
    print(f"best on fit: {best[0]:.4f}  up {best[1]} down {best[2]} lo {best[3]} hi {best[4]}")
    if len(sys.argv) > 3:
        ev = load(sys.argv[3])
        print(f"held-out {sys.argv[3]}: {run(ev, *best[1:]):.4f}  ({sum(len(s[0]) for s in ev)} accesses)")
        for fs, fm in ((True, False), (False, True), (True, True)):
            print(f"held-out with past outcomes (fix state {fs}, fix mode {fm}): "
                  f"{run_feedback(ev, *best[1:], fix_state=fs, fix_mode=fm):.4f}", flush=True)


if __name__ == "__main__":
    main()
