"""Measured victims in one Tiger Lake L3 LEADER set (i7-1185G7), with the Celeron probe recorder.

cpl.data.probe_victims does the bookkeeping, the checks and the output (samples.parquet with
filled_way, so cpl.train_hindsight --victim-labels can supervise every eviction); this module is
its engine for the Tiger Lake L3 (cpl.data.l3_engine, run as root through sudo -n):

  * one exact L3 set: a leader set index (always keeps L2 victims, so no keep/drop mode) and one
    slice, i.e. candidates that share the global set (set_of); pool lines and 24 filler lines are
    fixed for the whole run;
  * every access: a timed load of the pool line, then 28 loads in the same L2 set but other L3 sets
    (index ^ 0x400 / ^ 0xC00), which push it out of the 20-way L2, so the next access to it is
    answered by the L3 or by memory;
  * before every repeat: flush the pool lines, load the 24 fillers (pushing foreign lines out of the
    set), flush the fillers: the set starts empty and the start state is the same every time;
  * probes (after the recorder's drain marker -1): timed loads of the candidate lines with no
    pushers (a hit moves the line to the L2; 12 probes fit in the 20-way L2 set, so probing does
    not evict anything from the L3 set);
  * tiers per access: < 92 cycles L1/L2 (should not happen: counted as "L1", which the recorder
    rejects in probes), < 160 L3 hit, else memory.

    sudo-free (the engine itself is the passwordless /usr/local/bin/l3probe):
    PYTHONPATH=pyv python -m cpl.data.tl_probe_victims --tl-set 0 --pools 13 16 20 24 \\
        --n-streams 20 --families uniform loop hotcold --len-min 120 --len-max 240 \\
        --repeats 4 --split val --seed 1 --out tl_probe_pilot
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from cpl.data.l3_engine import L3Engine, set_of
from cpl.data.probe_victims import build_parser, run

log = logging.getLogger("cpl.tl_probe_victims")
W = 12
SAFE = (0x400, 0xC00)
NPUSH = 28
THR_L2, THR_L3 = 92, 160
MAX_OPS = 40_000_000
S = np.arange(4096)
A_SETS = S[(((S >> 5) & 31) == (S & 31)) & ((S & 2) == 0)]       # leader set indexes (64)


class TLLeaderEngine:
    def __init__(self, set_index: int, pool: int, R: int, seed: int, buf_mb: int = 1024, core: int = 2):
        self.T, self.R = int(set_index), R
        self.rng = np.random.default_rng(seed + 7919)
        self.core = core
        self.cm = L3Engine(core=core, buf_mb=buf_mb)
        self.e = self.cm.__enter__()
        self.n = self.e.npages * 8
        pa = self.e.phys(self.T, np.arange(self.n)).astype(np.uint64)
        # PA bit 34 also selects the set (12-06: buffers above 16 GB; set_of's hash was fitted on
        # buffers where bit 34 never varied, and groups mixing both values hold ~24 lines)
        g = set_of(pa) * 2 + ((pa >> np.uint64(34)) & np.uint64(1)).astype(np.int64)
        self.g0 = int(g[int(self.rng.integers(self.n))])
        same = self.rng.permutation(np.where(g == self.g0)[0])
        if len(same) < pool + 24:
            raise RuntimeError(f"only {len(same)} lines in global set {self.g0}")
        self.lines = [int(x) for x in same[:pool]]
        self.fill = [int(x) for x in same[pool:pool + 24]]
        self.calls = 0; self.ops_total = 0; self.fast = 0
        log.info("leader set index %d, global set %d, %d candidate lines", self.T, self.g0, len(same))
        self.selftest = self._capacity_selftest(pool)

    def _capacity_selftest(self, pool):
        """The pool must behave like ONE 12-way set: a cyclic loop over 16 lines must mostly miss and
        a loop over 11 must always hit (after the first round). Refuses to record otherwise."""
        res = {}
        for k in (11, 16):
            if k > pool:
                continue
            s = [i % k for i in range(8 * k)]
            r = self.measure([s], "selftest")[0]
            h = np.array([int(t.split(",")[1]) for t in r])[2 * k:] / self.R
            res[k] = float(h.mean())
        log.info("capacity self-test (hit rate of a cyclic loop over k lines): %s", res)
        if res.get(11, 1.0) < 0.95 or res.get(16, 0.0) > 0.6:
            raise RuntimeError(f"pool does not behave like one 12-way set: {res}")
        return res

    def close(self):
        self.cm.__exit__(None, None, None)

    def _push(self):
        T, n = self.T, self.n
        return [("l", T ^ int(f), int(i)) for f, i in zip(self.rng.choice(SAFE, NPUSH), self.rng.integers(n, size=NPUSH))]

    def _repeat_ops(self, s):
        T = self.T
        ops = [("f", T, x) for x in self.lines]
        for z in self.fill:
            ops.append(("l", T, z)); ops += self._push()
        ops += [("f", T, z) for z in self.fill]
        probing = False
        for x in s:
            if x == -1:
                probing = True; continue
            ops.append(("a", T, self.lines[x]))
            if not probing:
                ops += self._push()
        return ops

    def measure(self, streams: list[list[int]], tag: str) -> list[list[str]]:
        rows = [None] * len(streams)
        i = 0
        while i < len(streams):                     # chunk engine calls under MAX_OPS
            prog, spans, j = [], [], i
            while j < len(streams):
                est = self.R * (len(streams[j]) * (NPUSH + 1) + 24 * (NPUSH + 2) + len(self.lines))
                if prog and len(prog) + est > MAX_OPS:
                    break
                for _ in range(self.R):
                    prog += self._repeat_ops(streams[j])
                spans.append(j); j += 1
            lat = self.e.ops(prog, npush=0)
            self.calls += 1; self.ops_total += len(prog)
            k = 0
            for jj in spans:
                s = streams[jj]
                na = sum(1 for x in s if x != -1)
                L = np.asarray(lat[k:k + self.R * na]).reshape(self.R, na); k += self.R * na
                a = (L < THR_L2).sum(0); h = (L < THR_L3).sum(0)
                self.fast += int(a.sum())
                toks, c = [], 0
                for x in s:
                    if x == -1:
                        toks.append("D")
                    else:
                        toks.append(f"{int(a[c])},{int(h[c])}"); c += 1
                rows[jj] = toks
            if k != len(lat):
                raise RuntimeError(f"engine returned {len(lat)} timings, expected {k}")
            i = j
        return rows

    def meta(self) -> dict:
        return {"engine": "tigerlake_l3_leader", "core": self.core, "tl_set_index": self.T, "global_set": self.g0,
                "pool_lines": self.lines, "filler_lines": self.fill, "pushers": NPUSH,
                "thresholds": [THR_L2, THR_L3], "engine_calls": self.calls, "engine_ops": self.ops_total,
                "accesses_faster_than_l3": self.fast, "capacity_selftest": self.selftest,
                "set_key": "set_of(pa) * 2 + PA bit 34"}


def main(argv=None):
    ap = build_parser(__doc__, config_required=False)
    ap.add_argument("--tl-set", type=int, default=0, help="which leader set index (0..63 into A_SETS)")
    ap.add_argument("--buf-mb", type=int, default=1024)
    ap.add_argument("--core", type=int, default=2, help="core the engine runs on")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if not a.out:
        ap.error("--out is required")
    t0 = time.perf_counter()
    a.set = int(A_SETS[a.tl_set])
    eng = TLLeaderEngine(a.set, max(a.pools), a.repeats, a.seed, a.buf_mb, a.core)
    try:
        run(a, eng, W, a.repeats, Path(a.out), t0)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
