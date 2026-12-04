"""probe_victims on the simulated set-dueling cache (cpl.data.sim_probe_victims).

With the followers held in SRRIP mode (deterministic), every probed or proven victim must equal
the simulator's true way, across several streams in one batch (the sync reset must flush the
lines of earlier, larger streams too).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cpl.data.probe_victims import build_parser, run
from cpl.data.set_sweep import Sweeper, calibrate, classify, search, sweep
from cpl.data.sim_hardware import SimHardware
from cpl.data.sim_probe_victims import SimEngine


def test_probed_victims_equal_answer_key(tmp_path: Path):
    hw = SimHardware(S=256, W=16, n_leaders=8, seed=0)
    sw = Sweeper(hw, np.random.default_rng(0))
    plan = calibrate(sw, search(sw))
    labels = classify(plan, sweep(sw, plan))
    # the mode in which followers are SRRIP: the side whose leader group is the SRRIP leaders
    roles = hw.answer_key()["roles"]
    srrip_side = "A" if (roles[labels == "leader_A"] == 1).all() else "B"
    target = next(s for s in range(256) if labels[s] == "follower" and s not in plan["ref_sets"])
    a = build_parser(config_required=False).parse_args(
        ["--pools", "32", "17", "24", "--n-per-pool", "1", "--families", "uniform", "loop",
         "--len-min", "150", "--len-max", "250", "--validate-pools", "17", "--seed", "3"])
    eng = SimEngine(hw, sw, plan, srrip_side, target, repeats=1)
    meta = run(a, eng, 16, 1, tmp_path, time.perf_counter())
    assert meta["status"] == {"done": 3}
    df = pd.read_parquet(tmp_path / "samples.parquet")
    for f, k in zip(df.filled_way, df.key_filled_way):
        assert np.array_equal(np.asarray(f), np.asarray(k))
    assert meta["checks"]["validated"] > 0 and meta["checks"]["validated"] == meta["checks"]["validated_agree"]
    assert json.loads((tmp_path / "meta.json").read_text())["engine"] == "sim"


def _chip():
    hw = SimHardware(S=256, W=16, n_leaders=8, seed=0)
    sw = Sweeper(hw, np.random.default_rng(0))
    plan = calibrate(sw, search(sw))
    labels = classify(plan, sweep(sw, plan))
    roles = hw.answer_key()["roles"]
    brrip_side = "A" if (roles[labels == "leader_A"] == 2).all() else "B"
    free = [s for s in range(256) if labels[s] == "follower" and s not in plan["ref_sets"]]
    return hw, sw, plan, brrip_side, free


def test_counter_sync_finds_period_and_phase():
    from cpl.data.counter_sync import CounterSync
    from cpl.data.set_sweep import establish
    hw, sw, plan, brrip_side, free = _chip()
    srrip_side = "B" if brrip_side == "A" else "A"
    establish(sw, plan, srrip_side)
    assert CounterSync(hw, free[1], 16).calibrate() is None           # SRRIP followers: no throttle
    establish(sw, plan, brrip_side)
    cs = CounterSync(hw, free[1], 16)
    assert cs.calibrate() == 32
    for _ in range(5):
        sw.condition(plan[f"cond_{brrip_side}"])                       # moves the counter
        cs.sync()
        assert hw._c.brrip_inserts % 32 == 0                           # answer key


def test_brrip_mode_reproduces_with_counter_sync(tmp_path: Path):
    from cpl.data.counter_sync import CounterSync
    from cpl.data.set_sweep import establish
    hw, sw, plan, brrip_side, free = _chip()
    establish(sw, plan, brrip_side)
    cs = CounterSync(hw, free[1], 16); assert cs.calibrate() == 32
    a = build_parser(config_required=False).parse_args(
        ["--pools", "32", "17", "24", "--n-per-pool", "1", "--families", "uniform", "hotcold",
         "--len-min", "150", "--len-max", "250", "--validate-pools", "17", "--seed", "4"])
    meta = run(a, SimEngine(hw, sw, plan, brrip_side, free[0], repeats=1, sync=cs), 16, 1, tmp_path,
               time.perf_counter())
    assert meta["status"] == {"done": 3} and meta["checks"]["prefix_mismatch"] == 0
    df = pd.read_parquet(tmp_path / "samples.parquet")
    assert (df.key_mode == "brrip").all()
    for f, k in zip(df.filled_way, df.key_filled_way):
        assert np.array_equal(np.asarray(f), np.asarray(k))
