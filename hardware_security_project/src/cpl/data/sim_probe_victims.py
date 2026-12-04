"""probe_victims on the simulated set-dueling cache: the hardware data method, rehearsed.

Same driver as the hardware (cpl.data.probe_victims.run: base measurements, proofs, replay +
probe, clean-replay acceptance), with ``SimEngine`` in place of the cacheprobe engine. The
engine only uses what hardware gives (cpl.data.sim_hardware: run -> hit/miss, flush), plus
the output of a set sweep (cpl.data.set_sweep): its conditioning holds the followers in one
mode: before every batch the reference sets are checked (conditioning is re-applied only if
the mode is not there), and after it (else the batch is measured again).

Tokens are the engine's: "nL1,nHit" over the repeats, "D" for the drain marker (a no-op here:
the simulated cache has one level, so a hit is tier L2 and a miss tier DRAM).

Extra columns: ``set``, ``mode`` (the condition the experimenter held: A or B) and ``role``
(the sweep's label for the set) are known to the experimenter. ``key_*`` columns are the
simulator's answer key (true way per access in the first base measurement, true mode) and
are for GRADING ONLY.

    PYTHONPATH=src python -m cpl.data.set_sweep --seed 1 --out runs/set_sweep_seed1.json
    PYTHONPATH=src python -m cpl.data.sim_probe_victims --sweep runs/set_sweep_seed1.json \\
        --mode A --set 100 --n-streams 50 --families uniform loop hotcold --len-min 400 \\
        --len-max 1600 --pools 17 20 24 28 32 --split train --out data/processed/simprobe_A_s100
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
from cpl.data.set_sweep import Sweeper, establish, refs_hold
from cpl.data.sim_hardware import SimHardware

log = logging.getLogger("cpl.sim_probe_victims")


class SimEngine:
    def __init__(self, hw: SimHardware, sweeper: Sweeper, plan: dict, mode: str, target: int,
                 repeats: int, retries: int = 3, sync: CounterSync | None = None):
        if target in plan["ref_sets"]:
            raise ValueError(f"set {target} is a reference set of the sweep; pick another")
        self.hw, self.sw, self.plan, self.mode, self.target = hw, sweeper, plan, mode, target
        self.R, self.retries = repeats, retries
        self.key_ways: dict[int, list[int]] = {}       # base stream index -> true ways (answer key)
        self.key_mode: dict[int, str] = {}
        self.held: set[int] = set()                    # every stream line the target set has held
        self.sync = sync                               # counter sync reset before every stream run
        self.key_sync_phase: dict[int, int] = {}       # answer key: throttle phase after each sync
        self.stats = {"batches": 0, "batches_redone": 0, "establish_rounds": 0, "stream_runs": 0}

    def _reset(self, lines: set[int]) -> None:
        """Sync reset: flush every line the target set has ever held (all streams' lines and the
        sweep's), as the hardware reset flushes the whole pool, not just this stream's lines."""
        self.held |= lines
        self.hw.flush([(self.target, t) for t in self.held | self.sw.used.get(self.target, set())])

    def _one(self, s: list[int], key: list | None) -> list[str]:
        pos = [i for i, x in enumerate(s) if x >= 0]
        acc = [(self.target, s[i]) for i in pos]
        lines = {x for x in s if x >= 0}
        nhit = np.zeros(len(pos), int)
        for r in range(self.R):
            if self.sync is not None:
                self.sync.sync()
                ph = self.hw._c.brrip_inserts % 32                   # answer key (grading)
                self.key_sync_phase[ph] = self.key_sync_phase.get(ph, 0) + 1
            self._reset(lines)
            nhit += self.hw.run(acc, key_ways=key if (key is not None and r == 0) else None)
        self.stats["stream_runs"] += self.R
        tok = ["D"] * len(s)
        for j, i in enumerate(pos):
            tok[i] = f"0,{int(nhit[j])}"
        return tok

    def measure(self, streams: list[list[int]], tag: str) -> list[list[str]]:
        base = tag == "base"
        for _ in range(self.retries + 1):
            self.stats["batches"] += 1
            if not refs_hold(self.sw, self.plan, self.mode):  # check; condition only when needed
                self.stats["establish_rounds"] += establish(self.sw, self.plan, self.mode)
            if base:
                self.key_ways, self.key_mode = {}, {}
                true_mode = self.hw._c.mode(self.target)          # answer key
            rows = []
            for i, s in enumerate(streams):
                key = [] if base else None
                rows.append(self._one(s, key))
                if base:
                    self.key_ways[i], self.key_mode[i] = key, true_mode
            if refs_hold(self.sw, self.plan, self.mode):
                return rows
            self.stats["batches_redone"] += 1
        raise RuntimeError(f"mode {self.mode} did not hold through a batch after {self.retries} retries")

    def meta(self) -> dict:
        m = {"engine": "sim", "sim_set": self.target, "sim_mode": self.mode, "engine_stats": self.stats}
        if self.sync is not None:
            m["counter_sync"] = {"scratch_set": self.sync.s, "period": self.sync.period, **self.sync.stats,
                                 "key_phase_after_sync": {str(k): v for k, v in self.key_sync_phase.items()}}
        return m

    def extra_columns(self, ok, lst) -> dict:
        n = len(ok)
        return {
            "set": pa.array(np.full(n, self.target, np.int16)),
            "mode": pa.array([self.mode] * n, pa.string()),
            "key_filled_way": lst([self.key_ways[s.sid] for s in ok], (np.int8, pa.int8())),
            "key_mode": pa.array([self.key_mode[s.sid] for s in ok], pa.string()),
        }


def main(argv=None):
    ap = build_parser(__doc__, config_required=False)
    ap.add_argument("--sweep", required=True, help="set_sweep output JSON (same simulated chip)")
    ap.add_argument("--mode", required=True, choices=["A", "B"], help="condition to hold the followers in")
    ap.add_argument("--noise", type=float, default=None, help="label noise (default: the sweep's)")
    ap.add_argument("--allow-leader", action="store_true", help="measure a set the sweep labelled a leader")
    ap.add_argument("--counter-sync", action="store_true",
                    help="calibrate and sync a global insertion-throttle counter before every stream run "
                         "(cpl.data.counter_sync), in a scratch follower set")
    ap.set_defaults(repeats=1, set=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if not a.out or a.set is None:
        ap.error("--out and --set are required")
    t0 = time.perf_counter()
    sw_res = json.loads(Path(a.sweep).read_text(encoding="utf-8"))
    sa = sw_res["args"]
    noise = sa["noise"] if a.noise is None else a.noise
    hw = SimHardware(seed=sa["seed"], noise=noise, n_leaders=sa.get("leaders", 32))   # the same chip
    role = sw_res["labels"][a.set]
    if role != "follower" and not a.allow_leader:
        raise SystemExit(f"set {a.set} is labelled {role} by the sweep (use --allow-leader)")
    sweeper = Sweeper(hw, np.random.default_rng(a.seed + 7))
    plan = sw_res["plan"]
    sync = None
    if a.counter_sync:
        establish(sweeper, plan, a.mode)
        scratch = next(s for s in range(a.set + 1, a.set + hw.S)
                       if sw_res["labels"][s % hw.S] == "follower" and s % hw.S not in plan["ref_sets"]) % hw.S
        sync = CounterSync(hw, scratch, hw.W)
        P = sync.calibrate()
        if P is None:
            raise SystemExit(f"mode {a.mode}: no periodic insertion throttle found; nothing to sync")
        log.info("counter sync: period %d (scratch set %d)", P, scratch)
    eng = SimEngine(hw, sweeper, plan, a.mode, a.set, a.repeats, a.retries, sync)
    meta = run(a, eng, hw.W, a.repeats, Path(a.out), t0)
    meta_path = Path(a.out) / "meta.json"
    m = json.loads(meta_path.read_text(encoding="utf-8"))
    m.update({"sweep": str(a.sweep), "sweep_role": role, "noise": noise, "chip_seed": sa["seed"]})
    meta_path.write_text(json.dumps(m, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    main()
