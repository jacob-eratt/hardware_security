"""Set sweep: find sets that do not follow the majority (set-dueling leaders), black-box.

Works on any engine with ``run(stream) -> hit/miss``, ``flush(lines)``, ``S`` and ``W``
(cpl.data.sim_hardware.SimHardware today; a hardware engine wrapper later). It uses no
knowledge of the policy:

  1. SEARCH. Try generic conditioning traffic families (loops, uniform pools, scans) over
     all sets, then measure a random sample of sets with generic test streams. Keep the two
     conditionings A, B and the test stream T for which the sample's typical result differs
     most. If no pair differs, the majority of sets does not switch: report that and stop.
  1b. CALIBRATE. Time every candidate conditioning for each side from deep in the opposite
     state (rounds until the reference sets switch) and keep the fastest.
  2. SWEEP. For each condition and each batch of sets: condition all sets until reference
     sets (sample sets that switched with the majority) confirm the condition holds, measure
     the batch with T (each measurement starts from a flushed set: the sync reset), check the
     reference sets again and redo the batch if the condition did not hold throughout. How
     much conditioning is needed depends on hidden quantities, so it is measured.
  3. CLASSIFY each set by which typical result (A's or B's) it is closer to, under A and
     under B:
        (A, B) follower: switches with the majority
        (A, A) constant, behaves like the majority under A  -> leader group "A"
        (B, B) constant, behaves like the majority under B  -> leader group "B"
        (B, A) unclear

``grade()`` compares the labels with a simulator's answer key; the sweep never sees it.

    PYTHONPATH=src python -m cpl.data.set_sweep --seed 1 --out runs/set_sweep_seed1.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

COND_TAG0 = 1_000_000      # conditioning lines' tags; test lines use 0..; scans count up from 2_000_000


class Sweeper:
    def __init__(self, hw, rng: np.random.Generator):
        self.hw, self.rng, self.W = hw, rng, hw.W
        self.used: dict[int, set[int]] = {}        # tags ever placed in each set (for the reset)
        self.scan_tag = 2_000_000

    # ---- traffic ----------------------------------------------------------------
    def _lines(self, s, tags):
        self.used.setdefault(s, set()).update(tags)
        return [(s, t) for t in tags]

    def pattern(self, s: int, kind: tuple, base: int) -> list[tuple[int, int]]:
        """Generic access patterns in set s:
          ("loop", L, rounds)          cycle the same L lines
          ("uniform", P, n)            n draws from the same P lines
          ("scan", n)                  n fresh lines, never reused
          ("phases", L, rounds, k)     k phases, each a FRESH set of L lines looped `rounds` times
                                       (a working set that changes over time)"""
        if kind[0] == "loop":
            _, L, R = kind
            return self._lines(s, [base + i for _ in range(R) for i in range(L)])
        if kind[0] == "uniform":
            _, P, n = kind
            return self._lines(s, [base + int(x) for x in self.rng.integers(0, P, n)])
        if kind[0] == "scan":
            _, n = kind
            tags = list(range(self.scan_tag, self.scan_tag + n)); self.scan_tag += n
            return self._lines(s, tags)
        if kind[0] == "phases":
            _, L, R, k = kind
            tags = []
            for _ in range(k):
                ph = list(range(self.scan_tag, self.scan_tag + L)); self.scan_tag += L
                tags += ph * R
            return self._lines(s, tags)
        raise ValueError(kind)

    def condition(self, kind: tuple, rounds: int = 2) -> None:
        """Apply conditioning traffic to every set (leaders are unknown, so all of them)."""
        for _ in range(rounds):
            stream = []
            for s in self.rng.permutation(self.hw.S):
                stream += self.pattern(int(s), kind, COND_TAG0)
            self.hw.run(stream)

    def measure(self, s: int, test: tuple) -> int:
        """Sync reset (flush every line ever used in s), then run the test stream; hits."""
        self.hw.flush([(s, t) for t in self.used.get(s, ())])
        return int(self.hw.run(self.pattern(s, test, 0)).sum())


def default_families(W: int):
    conds = [("loop", W + 2, 4), ("loop", 2 * W, 4), ("uniform", W + W // 2, 4 * W),
             ("uniform", 3 * W, 4 * W), ("scan", 4 * W), ("loop", W, 4),
             ("phases", W, 4, 2), ("phases", W // 2, 4, 4)]
    tests = [("loop", W + 2, 4), ("loop", W + W // 2, 4), ("uniform", W + W // 2, 4 * W)]
    return conds, tests


def search(sw: Sweeper, n_sample: int = 48, max_rounds: int = 20, settle: int = 3, tol: float = 2.0,
           min_score: float = 4.0) -> dict:
    """Raises if no pair of conditionings moves the sample's typical result by at least
    ``min_score`` times its spread: then the majority does not switch (no dueling seen)."""
    conds, tests = default_families(sw.W)
    sample = [int(s) for s in sw.rng.choice(sw.hw.S, n_sample, replace=False)]
    res = {}                                       # (cond, test) -> results on the sample
    for c in conds:
        for t in tests:                            # re-condition before each test: tests perturb state
            hist = []                              # condition until the sample's typical result
            for _ in range(max_rounds):            # is unchanged for `settle` rounds in a row
                sw.condition(c)
                cur = np.array([sw.measure(s, t) for s in sample])
                hist.append(float(np.median(cur)))
                if len(hist) >= settle and max(hist[-settle:]) - min(hist[-settle:]) <= tol:
                    break
            res[(c, t)] = cur
    best = None
    for t in tests:
        for a, b in itertools.combinations(conds, 2):
            ra, rb = res[(a, t)], res[(b, t)]
            gap = abs(np.median(ra) - np.median(rb))
            spread = max(np.median(np.abs(ra - np.median(ra))), np.median(np.abs(rb - np.median(rb))), 0.5)
            score = gap / spread
            if best is None or score > best[0]:
                best = (score, a, b, t)
    score, a, b, t = best
    if score < min_score:
        raise RuntimeError(f"no conditioning pair switches the majority (best score {score:.1f})")
    ra, rb = res[(a, t)], res[(b, t)]
    # reference sets: sample sets that switched with the majority
    ma, mb = np.median(ra), np.median(rb)
    ref = [s for s, x, y in zip(sample, ra, rb) if abs(x - ma) < abs(x - mb) and abs(y - mb) < abs(y - ma)][:8]
    return {"cond_A": a, "cond_B": b, "test": t, "score": float(score), "median_A": float(ma),
            "median_B": float(mb), "sample": sample, "ref_sets": ref,
            "table": {f"{c}|{tt}": r.tolist() for (c, tt), r in res.items()}}


def calibrate(sw: Sweeper, plan: dict, deep: int = 5, max_rounds: int = 60) -> dict:
    """Pick, for each side, the conditioning that switches the reference sets FASTEST from
    deep in the other side's state. A result seen in the search can be an artefact of the
    traffic that ran before it (a pattern that stops missing stops moving the state), so each
    candidate is timed from the same, opposite starting point. Candidates: every conditioning
    whose settled search result matches that side."""
    conds, _ = default_families(sw.W)
    t = plan["test"]; ma, mb = plan["median_A"], plan["median_B"]

    def side(name):
        m, mo = (ma, mb) if name == "A" else (mb, ma)
        return [c for c in conds if abs(np.median(plan["table"][f"{c}|{t}"]) - m)
                < abs(np.median(plan["table"][f"{c}|{t}"]) - mo)]

    def reach(name):                                          # any candidate that gets there
        for c in side(name):
            for _ in range(max_rounds // 3):
                sw.condition(c)
                if refs_hold(sw, plan, name):
                    for _ in range(deep):                     # and go deep into it
                        sw.condition(c)
                    return
        raise RuntimeError(f"no conditioning reaches {name}")

    speed = {}
    for name, other in (("A", "B"), ("B", "A")):
        cands = side(name)
        times = {}
        for c in cands:
            reach(other)
            for k in range(1, max_rounds + 1):
                sw.condition(c)
                if refs_hold(sw, plan, name):
                    times[str(c)] = k; break
            else:
                times[str(c)] = None
        ok = {c: k for c, k in times.items() if k is not None}
        if not ok:
            raise RuntimeError(f"no conditioning switches to {name} within {max_rounds} rounds")
        best = min(ok, key=ok.get)
        plan[f"cond_{name}"] = next(c for c in cands if str(c) == best)
        speed[name] = times
    plan["switch_rounds"] = speed
    return plan


def refs_hold(sw: Sweeper, plan: dict, name: str) -> bool:
    """Do all reference sets show condition ``name``'s typical result? (They switched with
    the majority in the search, so measuring them does not move the global state.)"""
    m = plan[f"median_{name}"]; m_other = plan["median_B" if name == "A" else "median_A"]
    return all(abs(x - m) < abs(x - m_other) for x in (sw.measure(s, plan["test"]) for s in plan["ref_sets"]))


def establish(sw: Sweeper, plan: dict, name: str, max_rounds: int = 60) -> int:
    """Condition until the reference sets confirm the condition holds; returns rounds used.
    How much traffic is needed depends on hidden quantities (counter width, number of
    leaders), so it is measured, not assumed."""
    for k in range(1, max_rounds + 1):
        sw.condition(plan[f"cond_{name}"])
        if refs_hold(sw, plan, name):
            return k
    raise RuntimeError(f"condition {name} not established after {max_rounds} rounds")


def sweep(sw: Sweeper, plan: dict, batch: int = 64, retries: int = 3) -> dict:
    """Each batch: establish the condition (checked), measure the batch, check again; a batch
    whose after-check fails is measured again (up to ``retries``), otherwise it is marked -1."""
    S, t = sw.hw.S, plan["test"]
    out, log = {}, {}
    for name in ("A", "B"):
        r = np.full(S, -1)
        lg = {"rounds": [], "redone_batches": 0, "failed_batches": 0}
        for i in range(0, S, batch):
            for attempt in range(retries + 1):
                lg["rounds"].append(establish(sw, plan, name))
                vals = [sw.measure(s, t) for s in range(i, min(i + batch, S))]
                if refs_hold(sw, plan, name):
                    r[i:i + len(vals)] = vals
                    break
                lg["redone_batches"] += 1
            else:
                lg["failed_batches"] += 1
        out[name], log[name] = r, lg
    return {"A": out["A"], "B": out["B"], "log": log}


def classify(plan: dict, r: dict) -> np.ndarray:
    ma, mb = plan["median_A"], plan["median_B"]
    near_a = lambda x: np.abs(x - ma) < np.abs(x - mb)
    a_like_A, a_like_B = near_a(r["A"]), near_a(r["B"])
    lab = np.full(len(r["A"]), "unclear", object)
    lab[a_like_A & ~a_like_B] = "follower"
    lab[a_like_A & a_like_B] = "leader_A"
    lab[~a_like_A & ~a_like_B] = "leader_B"
    return lab


def grade(labels: np.ndarray, roles: np.ndarray) -> dict:
    """Confusion table: sweep label x true role (0 follower, 1 SRRIP leader, 2 BRRIP leader)."""
    names = {0: "follower", 1: "srrip_leader", 2: "brrip_leader"}
    tab = {lab: {names[k]: int(((labels == lab) & (roles == k)).sum()) for k in names}
           for lab in ("follower", "leader_A", "leader_B", "unclear")}
    lead = labels != "follower"
    true_lead = roles != 0
    return {"confusion": tab, "leaders_found": int((lead & true_lead).sum()),
            "true_leaders": int(true_lead.sum()), "false_leaders": int((lead & ~true_lead).sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1, help="simulated chip (hidden PSEL start) and sweep RNG")
    ap.add_argument("--noise", type=float, default=0.0, help="label flip probability of the simulated engine")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--leaders", type=int, default=32, help="simulated chip: leader sets of each kind")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from cpl.data.sim_hardware import SimHardware
    hw = SimHardware(seed=a.seed, noise=a.noise, n_leaders=a.leaders)
    sw = Sweeper(hw, np.random.default_rng(a.seed + 1000))
    t0 = time.time()
    plan = calibrate(sw, search(sw))
    print(f"[calibrate] rounds to switch: {plan['switch_rounds']}")
    print(f"[search] A={plan['cond_A']} B={plan['cond_B']} test={plan['test']} "
          f"medians {plan['median_A']} vs {plan['median_B']} score {plan['score']:.1f} "
          f"refs {len(plan['ref_sets'])}  ({time.time() - t0:.0f}s)")
    r = sweep(sw, plan, a.batch)
    labels = classify(plan, r)
    print(f"[sweep] labels: { {k: int((labels == k).sum()) for k in ('follower', 'leader_A', 'leader_B', 'unclear')} }"
          f" rounds A {max(r['log']['A']['rounds'])} max, B {max(r['log']['B']['rounds'])} max;"
          f" redone {r['log']['A']['redone_batches']}+{r['log']['B']['redone_batches']},"
          f" failed {r['log']['A']['failed_batches']}+{r['log']['B']['failed_batches']}  accesses {hw.accesses:,}  ({time.time() - t0:.0f}s)")
    g = grade(labels, hw.answer_key()["roles"])                    # grading only
    print(f"[grade] {json.dumps(g['confusion'])}")
    print(f"[grade] leaders found {g['leaders_found']}/{g['true_leaders']}, false leaders {g['false_leaders']}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    plan_j = {k: (list(v) if isinstance(v, tuple) else v) for k, v in plan.items()}
    json.dump({"args": vars(a), "plan": plan_j, "A": r["A"].tolist(), "B": r["B"].tolist(),
               "log": r["log"], "labels": labels.tolist(), "grade": g,
               "accesses": hw.accesses}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
