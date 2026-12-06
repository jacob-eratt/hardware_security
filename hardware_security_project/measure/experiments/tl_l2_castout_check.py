"""Tiger Lake: do the follower-set losses line up with L2 castouts? (RESULTS 12-05 section 17)

Replays the many-set programs (tl_multiset_program.py recordings) through
  - the L2, per target L2 set: target access, then its 28 pushers (same L2 set, other L3 sets),
    policy QLRU_H00_M1_R0_U1 20-way (measured, section 16; nanoBench's simulator class);
  - the L3, per target set: target accesses only, rule "tl2" (tl_policy_model).
Leader-step pushers are in the recording (push_line); follower-step pushers are fresh lines, unique.

Reports
  1. L2: predicted L2 hits vs the L2 latency band; how often a target line survives its own step.
  2. Follower sets: tl2 errors split into "lost" (rule says L3 hit, measured miss) and "extra"
     (rule says miss, measured hit), by the line's previous outcome, by the gap since its previous
     access, by L2 survival, and by drop pressure: new leader-set lines among the pushers in the
     WIN steps before the line's previous access (when its castout happened).

    python tl_l2_castout_check.py <recording dir> [max programs]
    env
        WIN=120 (steps of drop pressure)
"""
import collections
import glob
import os
import sys

import numpy as np

from tl_policy_model import L3Set

class L2POL:
    """nanoBench cacheSim QLRUSim with H00, M1, R0, U1 (copied: nanoBench's cacheLib refuses to
    import without root). 2-bit ages, empty ways start at 3; hit -> age 0; miss -> first empty way,
    else the leftmost age-3 way, new age 1; then the other ways age until one of them is 3."""

    def __init__(self, assoc):
        self.blocks = [None] * assoc
        self.bits = [3] * assoc

    def acc(self, block):
        hit = block in self.blocks
        if hit:
            i = self.blocks.index(block); self.bits[i] = 0
        else:
            i = self.blocks.index(None) if None in self.blocks else self.bits.index(3)
            self.blocks[i] = block; self.bits[i] = 1
        m = max(self.bits[:i] + self.bits[i + 1:])
        self.bits = [b + (3 - m) if j != i else b for j, b in enumerate(self.bits)]
        return hit
THR, L2BAND = 160, 92            # L3 hit < 160 cycles; L2 hit < 92 (histogram gap 90-95)
WIN = int(os.environ.get("WIN", "120"))
NPUSH = 28


def program(f):
    d = np.load(f)
    tg, ln, ld, lat = d["target"], d["line"], d["leader"].astype(bool), d["lat"]
    n = len(tg)
    pushers = collections.defaultdict(list)
    for s, x in zip(d["push_step"], d["push_line"]):
        pushers[int(s)].append(("P", int(x)))
    seen_push, newlead = set(), np.zeros(n)
    for s in range(n):
        for _, x in pushers.get(s, []):
            if x not in seen_push:
                newlead[s] += 1; seen_push.add(x)
    cum_new = np.concatenate([[0], np.cumsum(newlead)])
    l2 = collections.defaultdict(lambda: L2POL(20))
    l3 = collections.defaultdict(lambda: L3Set("tl2"))
    last = {}                                      # (t, x) -> (step, l3 hit, l2 hit, survived)
    rows = []
    for s in range(n):
        t, x, lead = int(tg[s]), int(ln[s]), bool(ld[s])
        c2 = l2[t & 0x3FF]
        l2pred = c2.acc(("T", t, x))
        S = l3[t]
        pred = S.lookup(x)
        if not pred:
            S.access(x)
        meas = lat[s] < THR
        ps = pushers.get(s, []) if lead else [("F", s, k) for k in range(NPUSH)]
        if lead and len(ps) != NPUSH:
            ps = ps + [("F", s, k) for k in range(NPUSH - len(ps))]
        for p in ps:
            c2.acc(p)
        surv = ("T", t, x) in c2.blocks
        prev = last.get((t, x))
        if not lead and prev is not None:
            ps_, phit, pl2, psurv = prev
            press = cum_new[ps_] - cum_new[max(0, ps_ - WIN)]
            rows.append((pred, meas, phit, pl2, psurv, s - ps_, press))
        last[(t, x)] = (s, meas, lat[s] < L2BAND, surv)
        yield ("l2", l2pred, lat[s] < L2BAND, surv, lead)
    yield ("rows", rows)


def main():
    rec = sys.argv[1]
    files = sorted(glob.glob(f"{rec}/prog_*.npz"))[: int(sys.argv[2]) if len(sys.argv) > 2 else None]
    l2c = collections.Counter(); rows = []
    for f in files:
        for r in program(f):
            if r[0] == "l2":
                _, pr, ms, sv, lead = r
                l2c[(pr, ms)] += 1; l2c[("surv", sv)] += 1
            else:
                rows += r[1]
    tot = l2c[(True, True)] + l2c[(True, False)] + l2c[(False, True)] + l2c[(False, False)]
    print(f"{len(files)} programs, {tot} target accesses")
    print(f"L2 (sim QLRU_H00_M1_R0_U1 vs latency < {L2BAND}): both hit {l2c[(True, True)]}, sim only "
          f"{l2c[(True, False)]}, measured only {l2c[(False, True)]}; target still in L2 after its "
          f"own pushers: {l2c[('surv', True)] / tot:.4f}")
    R = np.array(rows, dtype=float)
    pred, meas, phit, pl2, psurv, gap, press = R.T
    pred, meas, phit, pl2, psurv = (v > 0 for v in (pred, meas, phit, pl2, psurv))
    lost, extra = pred & ~meas, ~pred & meas
    print(f"\nfollower re-accesses: {len(R)}; tl2 right {np.mean(pred == meas):.4f}; "
          f"lost (rule hit, measured miss) {lost.mean():.4f}; extra (rule miss, measured hit) {extra.mean():.4f}")

    def table(name, groups):
        print(f"\n{name:34s} {'n':>7s} {'rule-hit':>9s} {'lost|rule-hit':>14s} {'extra|rule-miss':>16s}")
        for lab, m in groups:
            if m.sum() == 0:
                continue
            rh = pred & m
            print(f"{lab:34s} {int(m.sum()):7d} {rh.sum() / m.sum():9.3f} "
                  f"{(lost & m).sum() / max(rh.sum(), 1):14.3f} {(extra & m).sum() / max((~pred & m).sum(), 1):16.3f}")

    table("previous access of the line", [("L3 miss", ~phit), ("L3 hit (L3 band)", phit & ~pl2), ("L2 hit", pl2)])
    table("line still in L2 after prev step", [("no (cast out)", ~psurv), ("yes", psurv)])
    gb = [1, 5, 10, 20, 40, 80, 160, 10 ** 9]
    table("steps since previous access", [(f"{a}-{b - 1}", (gap >= a) & (gap < b)) for a, b in zip(gb[:-1], gb[1:])])
    q = np.quantile(press, [0, 0.25, 0.5, 0.75, 1.0])
    table(f"new leader lines, {WIN} steps before prev access",
          [(f"{q[i]:.0f}-{q[i + 1]:.0f}", (press >= q[i]) & ((press < q[i + 1]) if i < 3 else (press <= q[i + 1])))
           for i in range(4)])
    table("prev L3 miss x pressure (low/high half)",
          [("prev miss, low pressure", ~phit & (press <= q[2])), ("prev miss, high pressure", ~phit & (press > q[2])),
           ("prev hit, low pressure", phit & (press <= q[2])), ("prev hit, high pressure", phit & (press > q[2]))])


if __name__ == "__main__":
    main()
