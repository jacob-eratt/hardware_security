"""Tiger Lake L3: infer the real victim at each miss of the long programs (tl_long_follower.py).

Per program (leader runs; follower runs give the same outcomes), outcomes where all runs agree are the
observations. Starting from the rule (tl_rule_search.Rule), greedily find, for the first access the rule
gets wrong, the single different victim choice at an earlier miss that lets the rule run longest
without an error; fix it and repeat. Each fix = one "deviation": the rule's victim vs the real one.
Prints the deviations' features, to find what decides the real victim.

    python tl_victim_infer.py <long npz> [max programs]
"""
import copy
import sys

import numpy as np

from tl_rule_search import Rule

THR = 160
W = 12


class DRule(Rule):
    """Rule with forced victims: force[step] = way to evict at that step's miss."""

    def __init__(self, force, **kw):
        super().__init__(**kw)
        self.force = force
        self.step = -1
        self.log = {}

    def access(self, x):
        if x in self.tag:
            return
        if None not in self.tag:
            aged = False
            while self._noM():
                self.age = [min(self.M, a + 1) for a in self.age]
                aged = True
            cand = [j for j in range(W) if self.age[j] == self.M]
            rule_i = cand[0]
            fv = self.force.get(self.step)
            i = fv[1] if fv and fv[0] == "v" else rule_i
            self.log[self.step] = dict(rule=rule_i, real=i, age=list(self.age), last=[self.t - v for v in self.last],
                                       tin=[self.t - v for v in self.tin], tag=list(self.tag), cand=cand)
            self.t += 1
            self.tag[i] = x
            self.last[i] = self.tin[i] = self.t
            self.age[i] = self.M - 1
            if aged or self._noM():
                self.age[i] = self.M - 2
            self.log[self.step]["ins"] = self.age[i]
            if fv and fv[0] == "i":
                self.age[i] = fv[1]
        else:
            super().access(x)
            fv = self.force.get(self.step)
            self.log[self.step] = dict(rule=None, real=None, age=list(self.age), last=[self.t - v for v in self.last],
                                       tin=[self.t - v for v in self.tin], tag=list(self.tag), cand=[], ins=self.age[self.tag.index(x)])
            if fv and fv[0] == "i":
                self.age[self.tag.index(x)] = fv[1]

    def lookup(self, x):
        p = super().lookup(x)
        fv = self.force.get(self.step)
        if p:
            i = self.tag.index(x)
            self.log[self.step] = dict(hit=True, hitage=self.age[i], age=list(self.age), tag=list(self.tag),
                                       last=[self.t - v for v in self.last], tin=[self.t - v for v in self.tin])
            if fv and fv[0] == "h":
                self.age[i] = fv[1]
        return p


def first_error(seq, obs, force):
    S = DRule(force)
    for t, x in enumerate(seq):
        S.step = t
        p = x in S
        if obs[t] is not None and p != obs[t]:
            return t, S
        if not S.lookup(x):
            S.access(x)
    return len(seq), S


def alternatives(g, kinds):
    if "hit" in g:
        return [("h", a) for a in range(4) if a != g["hitage"]] if "h" in kinds else []
    out = []
    if "v" in kinds and g.get("rule") is not None:
        out += [("v", i) for i in range(W) if i != g["rule"]]
    if "i" in kinds:
        out += [("i", a) for a in range(4) if a != g["ins"]]
    return out


def infer(seq, obs, kinds="v", maxdev=12):
    force = {}
    t_err, S = first_error(seq, obs, force)
    while t_err < len(seq) and len(force) < maxdev:
        best = None
        for m in sorted(S.log, reverse=True):      # earlier steps, latest first
            if m >= t_err or m in force:
                continue
            for i in alternatives(S.log[m], kinds):
                f2 = dict(force); f2[m] = i
                te, _ = first_error(seq, obs, f2)
                if best is None or te > best[0]:
                    best = (te, m, i)
            if best and best[0] == len(seq):
                break
        if best is None or best[0] <= t_err:
            break
        force[best[1]] = best[2]
        t_err, S = first_error(seq, obs, force)
    return force, S, t_err


def main():
    d = np.load(sys.argv[1])
    nmax = int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 9
    kinds = sys.argv[3] if len(sys.argv) > 3 else "v"
    devs = []
    done = ok = 0
    for s, lat, fol in zip(d["seq"], d["lat"], d["follower"]):
        if fol or done >= nmax:
            continue
        done += 1
        maj = (lat < THR).mean(0)
        obs = [True if v == 1 else False if v == 0 else None for v in maj]
        seq = [int(x) for x in s]
        force, S, t_err = infer(seq, obs, kinds)
        ok += t_err == len(seq)
        for m, fv in force.items():
            g = dict(S.log[m]); g["force"] = fv; g["step"] = m
            devs.append(g)
    print(f"{done} programs, kinds {kinds}: fully explained {ok}; deviations {len(devs)}; by kind "
          + str({k: sum(g['force'][0] == k for g in devs) for k in 'vih'}))
    if kinds != "v":
        for g in devs[:30]:
            fv = g["force"]
            if fv[0] == "i":
                print(f"  step {g['step']}: insert age {g['ins']} -> {fv[1]}; set ages before {g['age']}")
            elif fv[0] == "h":
                print(f"  step {g['step']}: hit age {g['hitage']}... -> {fv[1]}; ages {g['age']}")
            else:
                print(f"  step {g['step']}: victim way {g['rule']} -> {fv[1]}; ages {g['age']}")
        return
    devs = [g for g in devs if g["force"][0] == "v"]
    for g in devs:
        g["real"] = g["force"][1]
    # features of the rule's victim vs the real one
    f = lambda g, k, i: g[k][i]
    rows = []
    for g in devs:
        r, q = g["rule"], g["real"]
        rows.append((g["age"][q], q > r, g["last"][q] > g["last"][r], g["tin"][q] > g["tin"][r],
                     g["last"][q] == max(g["last"][j] for j in g["cand"]) if g["age"][q] == 3 else None,
                     g["last"][q] == max(g["last"]), len(g["cand"])))
    R = np.array([[x if x is not None else -1 for x in r] for r in rows], dtype=float)
    print("real victim age distribution: " + " ".join(f"{a}:{(R[:, 0] == a).mean():.2f}" for a in range(4)))
    print(f"real victim right of the rule's: {R[:, 1].mean():.2f}")
    print(f"real victim untouched longer than the rule's: {R[:, 2].mean():.2f}; inserted earlier: {R[:, 3].mean():.2f}")
    m3 = R[:, 4] >= 0
    print(f"real victim (age 3) = least recently touched age-3 line: {R[m3, 4].mean():.2f} (n {m3.sum()})")
    print(f"real victim = least recently touched line of the set: {R[:, 5].mean():.2f}")
    print(f"number of age-3 candidates at those misses: mean {R[:, 6].mean():.1f}")
    for g in devs[:12]:
        r, q = g["rule"], g["real"]
        print(f"  rule way {r} (age {g['age'][r]}, untouched {g['last'][r]}, inserted {g['tin'][r]} ago)  "
              f"real way {q} (age {g['age'][q]}, untouched {g['last'][q]}, inserted {g['tin'][q]} ago)  ages {g['age']}")


if __name__ == "__main__":
    main()
