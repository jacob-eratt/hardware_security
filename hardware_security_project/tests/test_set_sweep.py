"""Simulated hardware harness and the black-box set sweep (cpl.data.sim_hardware, cpl.data.set_sweep).

  1. invalidate empties exactly one way and keeps all other state.
  2. SimHardware state persists between runs; flush makes a line miss again.
  3. The sweep finds every leader of a small DRRIP cache, with the right grouping, and
     never reads the answer key (answer_key raises while the sweep runs).
"""
from __future__ import annotations

import numpy as np
import pytest

from cpl.data.set_sweep import Sweeper, calibrate, classify, grade, search, sweep
from cpl.data.sim_hardware import SimHardware
from cpl.policies.multiset import DRRIPCache


def test_invalidate_empties_one_way_only():
    c = DRRIPCache(64, 4, n_leaders=8, psel_init=100)
    for b in range(4):
        c.access(5, b)
    psel, state = c.psel, c.state(5).copy()
    assert c.invalidate(5, 2) is True
    assert c.resident(5) == [0, 1, None, 3]
    assert c.psel == psel and c.state(5)[[0, 1, 3]].tolist() == state[[0, 1, 3]].tolist()
    assert c.invalidate(5, 2) is False
    hit, ev, w = c.access(5, 9)                  # refills the emptied way, evicts nothing
    assert (hit, ev, w) == (False, None, 2)


def test_state_persists_and_flush_misses():
    hw = SimHardware(S=64, W=4, n_leaders=8, seed=0)
    assert hw.run([(3, 1), (3, 2)]).tolist() == [False, False]
    assert hw.run([(3, 1), (3, 2)]).tolist() == [True, True]      # persisted
    hw.flush([(3, 1)])
    assert hw.run([(3, 1), (3, 2)]).tolist() == [False, True]
    assert hw.accesses == 6


@pytest.mark.parametrize("seed", [0, 1])
def test_sweep_finds_leaders_without_answer_key(seed, monkeypatch):
    hw = SimHardware(S=256, W=16, n_leaders=8, seed=seed)
    roles = hw.answer_key()["roles"]
    monkeypatch.setattr(hw, "answer_key", lambda: (_ for _ in ()).throw(AssertionError("answer key read")))
    sw = Sweeper(hw, np.random.default_rng(seed))
    plan = calibrate(sw, search(sw))
    r = sweep(sw, plan, batch=64)
    labels = classify(plan, r)
    g = grade(labels, roles)
    assert g["leaders_found"] == 16 and g["false_leaders"] == 0
    # each leader group is one true role
    for lab in ("leader_A", "leader_B"):
        got = {k: v for k, v in g["confusion"][lab].items() if v}
        assert len(got) == 1 and sum(got.values()) == 8
