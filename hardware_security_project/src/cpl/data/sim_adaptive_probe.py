"""probe_victims on the simulated set-dueling cache WHILE THE POLICY ADAPTS (mode switches).

cpl.data.sim_probe_victims holds the followers in one mode. Here the measured streams make
PSEL cross its threshold several times, so a follower set switches between its two
insertion modes mid-stream, and the probe pipeline (cpl.data.probe_victims.run, unchanged)
measures every victim through those switches.

Only what hardware gives is used (cpl.data.sim_hardware: run -> hit/miss, flush), plus the
set sweep's leader map (cpl.data.set_sweep) and a one-time BLACK-BOX CALIBRATION:
  * throttled side: the leader side whose sets show a 1-in-P insertion throttle
    (cpl.data.counter_sync calibrates in one set of each side; P found on exactly one side).
  * direction: flooding the OTHER side's leaders with misses must put the followers in the
    throttled mode, flooding the throttled side must take them out of it (checked).
  * midpoint and range: after saturating low (many throttled-side misses), the smallest
    number k of other-side misses that puts the followers in the throttled mode is the
    selector's midpoint; from saturated high, the smallest number of throttled-side misses
    that takes them out gives the top. Each test is "does a counter sync with period P work
    in a scratch follower" (it does only in the throttled mode), which leaves PSEL alone.
  It assumes a saturating selector that moves by one per leader miss; every replay checks it
  (a wrong model of the selector would make replays differ from the first measurement).

Stream tokens in the full stream (int8): >= 0 target-set line, -1 drain marker, -2 UP event
(a miss on a fresh line in an other-side leader: selector + 1), -3 DOWN event (fresh line in
a throttled-side leader: selector - 1, and one throttled insertion), and a header -60 + d as
first element: the stream starts with the selector at midpoint + d. Events and the header
are reported as L1 tokens, so the driver's target sub-stream holds the target accesses only.

Before every run (base and replay) the experimenter puts the hidden state in a known place:
  selector above the stream's start -> DOWN misses to it; counter sync in a reserved
  throttled-side leader (its misses lower the selector, counted); UP misses back to the start
  (they do not touch the throttle counter, so its phase stays 0). The selector is tracked
  exactly from the observed leader misses (all leader accesses are fresh lines); it is
  re-saturated at the start of every batch.

Extra columns: psel0, psel (selector before each target access, from the experimenter's own
bookkeeping), ev_dn (DOWN events since the previous target access: throttled insertions the
target set does not see), set, mode="adaptive"; key_* = simulator answer key, GRADING ONLY
(key_filled_way, key_psel before each target access).

    PYTHONPATH=src python -m cpl.data.sim_adaptive_probe --sweep ../cache-policy-learning/runs/sim_set_sweep_chip1.json \\
        --set 100 --n-streams 800 --families uniform loop hotcold --pools $(seq -s ' ' 17 32) \\
        --len-min 400 --len-max 1600 --seed 7001 --split train --out data/processed/simadapt_train_c1
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pyarrow as pa

from cpl.data.counter_sync import CounterSync
from cpl.data.probe_victims import build_parser, run
from cpl.data.sim_hardware import SimHardware

log = logging.getLogger("cpl.sim_adaptive_probe")
UP, DOWN, DRAIN, HDR0 = -2, -3, -1, -60
# Fresh-line tag ranges, one per kind of traffic, far apart: a fresh line must never be one
# another kind of traffic left in the cache (a chunk makes ~10^7 sync lines).
TAG_EVENTS, TAG_SYNC, TAG_CAL, TAG_CAL_SYNC, TAG_TEST = 10 ** 9, 2 * 10 ** 9, 3 * 10 ** 9, 4 * 10 ** 9, 5 * 10 ** 9
D_MAX = 16          # start offset range: selector starts at mid + d, |d| <= D_MAX
SPAN = 40           # events keep the selector within mid +- SPAN


class LeaderTraffic:
    """Fresh-line misses in a side's leader sets (round robin), returning the hit flags."""

    def __init__(self, hw: SimHardware, sides: dict[str, list[int]], tag0: int = TAG_EVENTS):
        self.hw, self.sides, self.tag = hw, sides, tag0
        self.k = {s: 0 for s in sides}

    def lines(self, side: str, n: int) -> list[tuple[int, int]]:
        sets = self.sides[side]; out = []
        for _ in range(n):
            out.append((sets[self.k[side] % len(sets)], self.tag)); self.k[side] += 1; self.tag += 1
        return out

    def miss(self, side: str, n: int) -> None:
        if n <= 0:
            return
        h = self.hw.run(self.lines(side, n))
        if h.any():
            raise RuntimeError("a fresh leader line hit")


def followers_throttled(hw, scratch: int, P: int) -> bool:
    """True if a counter sync with period P works in a scratch follower (throttled mode)."""
    cs = CounterSync(hw, scratch, hw.W, tag0=int(TAG_TEST + 10 * hw.accesses))
    return cs.calibrate(candidates=(P,), repeats=1) == P


def calibrate_selector(hw, labels: list[str], scratch_follower: int, big: int = 8192) -> dict:
    """Black-box: throttled side, period, direction, selector midpoint and top (see module doc)."""
    sides = {"A": [s for s, r in enumerate(labels) if r == "leader_A"],
             "B": [s for s, r in enumerate(labels) if r == "leader_B"]}
    per = {}
    for side, sets in sides.items():
        cs = CounterSync(hw, sets[0], hw.W, tag0=int(TAG_CAL_SYNC + 10 ** 8 * len(per)))
        per[side] = cs.calibrate()
    thr = [s for s, p in per.items() if p]
    if len(thr) != 1:
        raise RuntimeError(f"expected exactly one throttled leader side, got periods {per}")
    T = thr[0]; N = "B" if T == "A" else "A"; P = per[T]
    lt = LeaderTraffic(hw, {"T": sides[T], "N": sides[N]}, tag0=TAG_CAL)

    def test_up(k):                         # saturated low, then k UP misses: throttled?
        lt.miss("T", big); lt.miss("N", k); return followers_throttled(hw, scratch_follower, P)

    def test_down(k):                       # saturated high, then k DOWN misses: still throttled?
        lt.miss("N", big); lt.miss("T", k); return followers_throttled(hw, scratch_follower, P)

    if not test_up(big) or test_down(big):
        raise RuntimeError("flooding the leaders does not move the followers as a selector would")

    def smallest(pred, lo, hi):             # smallest k in [lo, hi] with pred(k), pred monotone
        while lo < hi:
            m = (lo + hi) // 2
            if pred(m):
                hi = m
            else:
                lo = m + 1
        return lo

    mid = smallest(test_up, 0, big)
    k_down = smallest(lambda k: not test_down(k), 0, big)
    top = mid + k_down - 1
    return {"throttled_side": T, "other_side": N, "period": P, "psel_mid": mid, "psel_max": top,
            "sides": {"T": sides[T], "N": sides[N]}}


class AdaptiveSimEngine:
    def __init__(self, hw: SimHardware, cal: dict, target: int, repeats: int, sync_set: int):
        self.hw, self.cal, self.target, self.R = hw, cal, target, repeats
        self.mid, self.top = cal["psel_mid"], cal["psel_max"]
        ev_sides = {"T": [s for s in cal["sides"]["T"] if s != sync_set], "N": cal["sides"]["N"]}
        self.lt = LeaderTraffic(hw, ev_sides)
        self.sync = CounterSync(hw, sync_set, hw.W, tag0=TAG_SYNC)
        self.sync.period = cal["period"]
        self.p: int | None = None                  # the experimenter's exact selector value
        self.held: set[int] = set()
        self.key_ways: dict[int, list[int]] = {}
        self.key_psel: dict[int, list[int]] = {}
        self.stats = {"batches": 0, "stream_runs": 0, "saturations": 0, "leader_misses": 0,
                      "key_reset_ok": 0, "key_reset_bad": 0, "key_psel_track_bad": 0}

    # ---- selector bookkeeping (experimenter side: observed leader misses only) ----
    def _down(self, n):
        self.lt.miss("T", n); self.p = max(self.p - n, 0); self.stats["leader_misses"] += max(n, 0)

    def _up(self, n):
        self.lt.miss("N", n); self.p = min(self.p + n, self.top); self.stats["leader_misses"] += max(n, 0)

    def _saturate(self):
        self.p = self.top
        self._down(self.top + 64)                  # far more than the range: certainly at 0
        self.p = 0; self.stats["saturations"] += 1

    def _reset_state(self, v0: int):
        if self.p is None:
            self._saturate()
        if self.p > v0:
            self._down(self.p - v0)
        ins0 = self.sync.stats["insertions"]
        self.sync.sync()                           # its misses are throttled-side leader misses
        self.p = max(self.p - (self.sync.stats["insertions"] - ins0), 0)
        self._up(v0 - self.p)
        c = self.hw._c                             # answer key, grading only
        ok = c.psel == v0 and c.brrip_inserts % self.cal["period"] == 0
        self.stats["key_reset_ok" if ok else "key_reset_bad"] += 1

    # ---- streams ----
    def decorate(self, rng, s: list[int]) -> list[int]:
        """Header + target stream with bursts of leader events that move the selector across
        its midpoint several times (the experimenter plans them from the calibration)."""
        d = int(rng.integers(-D_MAX, D_MAX + 1)); p = self.mid + d
        out = [HDR0 + d]
        nxt = int(rng.integers(20, 150))
        for t, x in enumerate(s):
            if t == nxt:
                above = p >= self.mid
                if rng.random() < 0.65:            # cross the midpoint
                    k = (p - self.mid + 1 if above else self.mid - p) + int(rng.integers(0, 16))
                    up = not above
                else:                              # stay on this side
                    k = int(rng.integers(1, 9))
                    up = above
                    if abs(p - self.mid) + k > SPAN:
                        up = not up; k = min(k, abs(p - self.mid) - (0 if above else 1))
                k = max(0, min(k, SPAN + D_MAX))
                out += [UP if up else DOWN] * k
                p += k if up else -k
                nxt += int(rng.integers(20, 150))
            out.append(x)
        return out

    def _one(self, s: list[int], key_w: list | None, key_p: list | None) -> list[str]:
        v0 = self.mid + (s[0] - HDR0)
        kinds, acc = [], []
        for x in s[1:]:
            if x >= 0:
                kinds.append("t"); acc.append(None)
            elif x == UP:
                kinds.append("u"); acc.append(None)
            elif x == DOWN:
                kinds.append("d"); acc.append(None)
            elif x == DRAIN:
                kinds.append("D"); acc.append(None)
            else:
                raise ValueError(f"unexpected token {x}")
        tgt = [i for i, k in enumerate(kinds) if k == "t"]
        nhit = np.zeros(len(tgt), int)
        lines = {x for x in s[1:] if x >= 0}
        for r in range(self.R):
            self._reset_state(v0)
            self.held |= lines
            self.hw.flush([(self.target, t) for t in self.held])
            seq = []
            for i, x in enumerate(s[1:]):
                k = kinds[i]
                if k == "t":
                    seq.append((self.target, x))
                elif k == "u":
                    seq.append(self.lt.lines("N", 1)[0])
                elif k == "d":
                    seq.append(self.lt.lines("T", 1)[0])
            keyed = key_w is not None and r == 0
            if keyed:                              # step one access at a time: answer key per access
                hs = []
                for (st, tag), k in zip(seq, [k for k in kinds if k != "D"]):
                    if k == "t":
                        key_p.append(self.hw._c.psel)
                    hs.append(bool(self.hw.run([(st, tag)], key_ways=key_w)[0]))
                h = np.array(hs, bool)
            else:
                h = self.hw.run(seq)
            j = 0; ti = 0
            for k in kinds:
                if k == "D":
                    continue
                if k == "t":
                    nhit[ti] += int(h[j]); ti += 1
                else:
                    if h[j]:
                        raise RuntimeError("a fresh leader line hit")
                    if k == "u":
                        self.p = min(self.p + 1, self.top)
                    else:
                        self.p = max(self.p - 1, 0)
                    self.stats["leader_misses"] += 1
                j += 1
            if keyed:                              # keep only the target accesses' key ways
                seq_k = [k for k in kinds if k != "D"]
                kw = [w for w, k in zip(key_w, seq_k) if k == "t"]
                key_w[:] = kw
                track = self._track(s)
                self.stats["key_psel_track_bad"] += int(track != key_p)
        self.stats["stream_runs"] += self.R
        R = self.R
        tok = [f"{R},{R}"]                         # header: never reaches the target set
        ti = 0
        for k in kinds:
            if k == "t":
                tok.append(f"0,{int(nhit[ti])}"); ti += 1
            elif k == "D":
                tok.append("D")
            else:
                tok.append(f"{R},{R}")
        return tok

    def _track(self, s: list[int]) -> list[int]:
        """Selector before each target access, from the header and the events (experimenter)."""
        p = self.mid + (s[0] - HDR0); out = []
        for x in s[1:]:
            if x == UP:
                p = min(p + 1, self.top)
            elif x == DOWN:
                p = max(p - 1, 0)
            elif x >= 0:
                out.append(p)
        return out

    def measure(self, streams: list[list[int]], tag: str) -> list[list[str]]:
        base = tag == "base"
        self.stats["batches"] += 1
        self._saturate()
        rows = []
        for i, s in enumerate(streams):
            kw, kp = ([], []) if base else (None, None)
            rows.append(self._one(s, kw, kp))
            if base:
                self.key_ways[i], self.key_psel[i] = kw, kp
        return rows

    def meta(self) -> dict:
        return {"engine": "sim_adaptive", "sim_set": self.target, "calibration":
                {k: v for k, v in self.cal.items() if k != "sides"}, "engine_stats": self.stats,
                "counter_sync": {"scratch_set": self.sync.s, "period": self.sync.period, **self.sync.stats}}

    def extra_columns(self, ok, lst) -> dict:
        n = len(ok)
        ps, ed, p0 = [], [], []
        for s in ok:
            full = s.full; p = self.mid + (full[0] - HDR0); p0.append(p)
            a, b, c = [], [], 0
            for x in full[1:]:
                if x == UP:
                    p = min(p + 1, self.top)
                elif x == DOWN:
                    p = max(p - 1, 0); c += 1
                elif x >= 0:
                    a.append(p); b.append(c); c = 0
            if len(a) != len(s.a):
                raise RuntimeError("target sub-stream and stream tokens disagree")
            ps.append(a); ed.append(b)
        return {
            "set": pa.array(np.full(n, self.target, np.int16)),
            "mode": pa.array(["adaptive"] * n, pa.string()),
            "psel0": pa.array(np.array(p0, np.int16)),
            "psel": lst(ps, (np.int16, pa.int16())),
            "ev_dn": lst(ed, (np.int16, pa.int16())),
            "key_filled_way": lst([self.key_ways[s.sid] for s in ok], (np.int8, pa.int8())),
            "key_psel": lst([self.key_psel[s.sid] for s in ok], (np.int16, pa.int16())),
        }


def main(argv=None):
    ap = build_parser(__doc__, config_required=False)
    ap.add_argument("--sweep", required=True, help="set_sweep output JSON (same simulated chip)")
    ap.set_defaults(repeats=1, set=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if not a.out or a.set is None:
        ap.error("--out and --set are required")
    t0 = time.perf_counter()
    sw_res = json.loads(Path(a.sweep).read_text(encoding="utf-8"))
    sa = sw_res["args"]; labels = sw_res["labels"]
    hw = SimHardware(seed=sa["seed"], noise=sa["noise"], n_leaders=sa.get("leaders", 32))   # the same chip
    if labels[a.set] != "follower":
        raise SystemExit(f"set {a.set} is labelled {labels[a.set]} by the sweep")
    scratch = next(s % hw.S for s in range(a.set + 1, a.set + hw.S) if labels[s % hw.S] == "follower")
    cal = calibrate_selector(hw, labels, scratch)
    log.info("selector calibration: %s", {k: v for k, v in cal.items() if k != "sides"})
    sync_set = cal["sides"]["T"][-1]
    eng = AdaptiveSimEngine(hw, cal, a.set, a.repeats, sync_set)
    meta = run(a, eng, hw.W, a.repeats, Path(a.out), t0)
    meta_path = Path(a.out) / "meta.json"
    m = json.loads(meta_path.read_text(encoding="utf-8"))
    m.update({"sweep": str(a.sweep), "noise": sa["noise"], "chip_seed": sa["seed"],
              "psel_mid": cal["psel_mid"], "psel_max": cal["psel_max"], "throttle_period": cal["period"]})
    meta_path.write_text(json.dumps(m, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    main()
