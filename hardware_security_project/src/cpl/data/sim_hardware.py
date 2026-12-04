"""A simulated cache that is only used the way the hardware engine is used.

Purpose: rehearse the hardware method (set sweep -> leader map -> measured data -> training)
on a policy whose answer key is known, before running it on a real CPU (the Tiger Lake L3).
Everything a method may use is what the measurement engine gives on hardware:

  run(stream)  -> hit/miss per access     (engine: one measured stream)
  flush(lines) -> nothing observable      (engine: clflush of those lines)

State PERSISTS between calls, as on hardware: one run's traffic affects the next (that is
what conditioning traffic relies on). The global state's starting value is drawn from the
seed and is not exposed. A line is (set, tag); tags are any non-negative ints, distinct
tags in one set are distinct lines.

``answer_key()`` returns the hidden truth (set roles, PSEL). It exists for GRADING ONLY:
no step of a method may call it.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

from cpl.policies.multiset import DRRIPCache


class SimHardware:
    def __init__(self, S: int = 1024, W: int = 16, seed: int = 0, n_leaders: int = 32,
                 psel_bits: int = 10, bimodal: str = "counter", noise: float = 0.0) -> None:
        rng = np.random.default_rng(seed)
        psel0 = int(rng.integers(0, 1 << psel_bits))        # unknown start state
        self._c = DRRIPCache(S, W, n_leaders=n_leaders, psel_bits=psel_bits, psel_init=psel0,
                             bimodal=bimodal, seed=seed)
        self._noise, self._rng = noise, rng
        self.S, self.W = S, W
        self.accesses = 0                                    # cost, like engine time

    def run(self, stream: Iterable[tuple[int, int]], key_ways: list | None = None) -> np.ndarray:
        """Access each (set, tag) in order; returns hit (True) / miss per access.
        ``noise`` flips each reported label with that probability (measurement noise only:
        the cache itself is not affected). ``key_ways``, if a list, receives the way each
        access hit or filled: ANSWER KEY, for grading only."""
        out = []
        for s, tag in stream:
            hit, _, w = self._c.access(int(s), int(tag))
            out.append(hit)
            if key_ways is not None:
                key_ways.append(w)
        self.accesses += len(out)
        h = np.array(out, bool)
        if self._noise:
            h ^= self._rng.random(len(h)) < self._noise
        return h

    def flush(self, lines: Iterable[tuple[int, int]]) -> None:
        for s, tag in lines:
            self._c.invalidate(int(s), int(tag))

    # ---- grading only -------------------------------------------------------
    def answer_key(self) -> dict:
        return {"roles": self._c.roles.copy(), "psel": self._c.psel, "psel_mid": self._c.psel_mid}
