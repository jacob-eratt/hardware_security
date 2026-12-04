"""Adaptive probe data (cpl.data.sim_adaptive_probe): the selector calibration is found black-box,
and every measured victim and selector value equals the simulator's answer key while the follower
set switches mode mid-stream."""
import json

import numpy as np
import pandas as pd

from cpl.data import sim_adaptive_probe
from cpl.policies.multiset import BRRIP_LEADER, SRRIP_LEADER, leader_roles


def _sweep_file(tmp_path, seed=3, S=1024, leaders=32):
    # The leader map a sweep would produce (cpl.data.set_sweep finds it black-box; tested there).
    roles = leader_roles(S, leaders)
    lab = ["leader_A" if r == BRRIP_LEADER else "leader_B" if r == SRRIP_LEADER else "follower" for r in roles]
    p = tmp_path / "sweep.json"
    p.write_text(json.dumps({"args": {"seed": seed, "noise": 0.0, "leaders": leaders}, "labels": lab}))
    return p, lab


def test_adaptive_probe_matches_answer_key(tmp_path):
    sweep, lab = _sweep_file(tmp_path)
    target = next(s for s in range(100, 1024) if lab[s] == "follower")
    out = tmp_path / "d"
    meta = sim_adaptive_probe.main(["--sweep", str(sweep), "--set", str(target), "--n-streams", "6",
                                    "--families", "uniform", "loop", "--pools", "18", "24", "30",
                                    "--len-min", "300", "--len-max", "500", "--seed", "5",
                                    "--split", "val", "--out", str(out)])
    m = json.loads((out / "meta.json").read_text())
    assert (m["psel_mid"], m["psel_max"], m["throttle_period"]) == (512, 1023, 32)
    assert meta["status"] == {"done": 6}
    assert meta["checks"]["prefix_mismatch"] == 0
    st = meta["engine_stats"]
    assert st["key_reset_bad"] == 0 and st["key_psel_track_bad"] == 0
    df = pd.read_parquet(out / "samples.parquet")
    for fw, kw, ps, kp in zip(df.filled_way, df.key_filled_way, df.psel, df.key_psel):
        assert np.array_equal(fw, kw)
        assert np.array_equal(ps, kp)
    switches = [int((np.diff((np.asarray(p) >= 512).astype(int)) != 0).sum()) for p in df.psel]
    assert min(switches) >= 1
