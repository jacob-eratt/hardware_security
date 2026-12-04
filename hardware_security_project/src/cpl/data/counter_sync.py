"""Counter sync reset: put a hidden global insertion-throttle counter in a known phase.

Some policies keep only every P-th inserted line "longer" (BRRIP: 1 in 32 insertions at
RRPV 2 instead of 3), counted by ONE counter shared by all sets. Traffic in other sets moves
it, so identical replays of a stream start in different phases and do not reproduce; replay +
probe then fails. This module synchronizes it before every measurement, with only run/flush:

  DETECT (in a scratch set, followers in the throttled mode): fill the set with fresh lines
     (they are inserted "short", the first to go), then repeat  X, Y, X  with fresh X, Y.
     If X was inserted short, Y evicts it and the second X misses; if X was KEPT, Y evicts an
     older line instead and the second X hits. The first X hit marks a kept insertion; one
     insertion (Y) has happened since.
  PAD: insert fresh lines until a whole number of periods has passed since the kept insertion.
     The counter is then in phase 0: the next kept insertion is the P-th from now.
  PERIOD: not assumed. ``calibrate`` tries P = 2, 4, ..., 256: sync, then predict for a few
     insertion positions whether they are kept, positives AND negatives, and keeps the smallest
     P whose predictions all hold. No P holding = no periodic throttle (random, or none).

Hit/miss tell which accesses were insertions (misses), so every insertion is counted.
"""
from __future__ import annotations

import numpy as np


class CounterSync:
    def __init__(self, hw, scratch_set: int, W: int, tag0: int = 3_000_000):
        self.hw, self.s, self.W = hw, scratch_set, W
        self.tag, self.held = tag0, set()
        self.period: int | None = None
        self.stats = {"syncs": 0, "detect_iterations": 0, "insertions": 0}

    def _fresh(self, n: int = 1) -> list[int]:
        t = list(range(self.tag, self.tag + n)); self.tag += n; self.held.update(t)
        return t

    def _run(self, tags: list[int]) -> np.ndarray:
        h = self.hw.run([(self.s, t) for t in tags])
        self.stats["insertions"] += int((~h).sum())
        return h

    def _prepare(self) -> None:
        self.hw.flush([(self.s, t) for t in self.held]); self.held.clear()
        self._run(self._fresh(self.W))

    def detect(self, max_iter: int = 400) -> int:
        """Return the number of insertions since the detected kept insertion (always 1: Y)."""
        self._prepare()
        for _ in range(max_iter):
            self.stats["detect_iterations"] += 1
            x, y = self._fresh(2)
            h = self._run([x, y, x])
            if h[0] or h[1]:
                raise RuntimeError("fresh lines hit: the scratch set is not empty of them")
            if h[2]:
                return 1
        raise RuntimeError(f"no kept insertion seen in {max_iter} tries (no throttle in this mode?)")

    def sync(self, P: int | None = None) -> None:
        P = P or self.period
        c = self.detect()
        pad = (-c) % P
        if pad:
            h = self._run(self._fresh(pad))
            if h.any():
                raise RuntimeError("pad lines hit")
        self.stats["syncs"] += 1

    def kept_at(self, j: int) -> bool:
        """Right after a sync: is the insertion at position j (0 = the next one) kept?"""
        if j:
            if self._run(self._fresh(j)).any():
                raise RuntimeError("filler lines hit")
        x, y = self._fresh(2)
        return bool(self._run([x, y, x])[2])

    def calibrate(self, candidates=(2, 4, 8, 16, 32, 64, 128, 256), repeats: int = 2) -> int | None:
        """Smallest P whose predictions hold: kept at P-1 and 2P-1, not kept at P-2 and
        P+P/2-1, each after its own sync, ``repeats`` times. None if no candidate holds."""
        for P in candidates:
            checks = [(P - 1, True), (2 * P - 1, True), (P - 2, False), (P + P // 2 - 1, False)]
            ok = True
            for _ in range(repeats):
                for j, want in checks:
                    try:
                        self.sync(P)
                    except RuntimeError:
                        return None
                    if self.kept_at(j) != want:
                        ok = False; break
                if not ok:
                    break
            if ok:
                self.period = P
                return P
        return None
