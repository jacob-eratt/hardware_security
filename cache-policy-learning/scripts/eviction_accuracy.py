"""How often does the L2 model evict the right line? VALIDATION split only.

The true cache contents at every access come from the fitted rule (scripts/qlru_reference.py,
QLRU_H00_M0_R1_U3, 100% on every measured stream). The rule is used ONLY to grade; the
model never sees it. Streams where the rule disagrees with a hardware label are dropped and
counted. Streams touching exactly W+1 lines are also reported on their own: there the victims
are measured directly (scripts/exact_victims.py), not inferred.

Two measures, both per eviction decision (a miss in a full set):
  given true state   the model is run along the TRUE history: at each decision its pick
                     (argmax score) is recorded, then the true victim is applied. "If it
                     knows the cache exactly so far, does it pick the right line?"
                     Baselines on the same true state: LRU, bit-PLRU (reset-all, bits
                     tracked on the true history), random (1/W).
  free-running       the model alone, as in use: its contents vs the true contents after
                     every access; the first decision where they differ is its first wrong
                     eviction. Reports streams with no wrong eviction and the depth of the
                     first one.

--truth measured (RULE-FREE): the true way of every access is the dataset's filled_way column,
measured on the hardware (probe datasets, cpl.data.probe_victims: method 1 = proven by hit/miss,
2 = probed); the true contents are the replay of those ways. No rule is used anywhere, so this is
the grading that carries over to a CPU whose policy nobody knows. Age diagnostics are skipped
(ages are a rule concept); results are also split by pool size and by how the victim was known.

    PYTHONPATH=src python scripts/eviction_accuracy.py --ckpt runs/x/best.pt --data-dir D1 [D2 ...]
    PYTHONPATH=src python scripts/eviction_accuracy.py --ckpt runs/x/best.pt --data-dir PROBE --truth measured
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from cpl.model.slot_cache import slot_from_ckpt
from cpl.train_hits import iterate, load_streams

BK = (0, 10, 30, 100, 300, 10 ** 9)


def rule_history(a, W):
    """Per access: (hit, way used, contents after) under QLRU_H00_M0_R1_U3, empty ways keep ages."""
    age = [3] + [0] * (W - 1); line = [None] * W; pos = {}
    hit = np.zeros(len(a), bool); way = np.zeros(len(a), np.int64); cont = np.full((len(a), W), -1, np.int64)
    ages = np.zeros((len(a), W), np.int64)
    for t, b in enumerate(a):
        ages[t] = age
        if b in pos:
            hit[t] = True; w = pos[b]
        else:
            w = line.index(None) if None in line else next((j for j in range(W) if age[j] == 3), 0)
            if line[w] is not None:
                del pos[line[w]]
            line[w] = b; pos[b] = w
        age[w] = 0
        if not any(x == 3 for x in age):
            for j in range(W):
                if j != w:
                    age[j] = min(3, age[j] + 1)
        way[t] = w
        cont[t] = [-1 if x is None else x for x in line]
    return hit, way, cont, ages


def measured_history(a, hit_lab, fw, W):
    """Per access, from MEASURED data only (no rule): way used = measured filled_way, contents
    after = replay of those ways. Returns (hit, way, cont, ok); ok is False if the measured
    ways contradict the measured hit/miss (a hit must be on the way holding the line)."""
    line = [None] * W; pos = {}; ok = True
    way = np.asarray(fw[: len(a)], np.int64); cont = np.full((len(a), W), -1, np.int64)
    for t, b in enumerate(a):
        w = int(way[t])
        if b in pos:
            ok &= bool(hit_lab[t]) and pos[b] == w
        else:
            ok &= not bool(hit_lab[t]) and 0 <= w < W
            if line[w] is not None:
                del pos[line[w]]
            line[w] = b; pos[b] = w
        cont[t] = [-1 if x is None else x for x in line]
    return np.asarray(hit_lab[: len(a)], bool), way, cont, ok


def throttle_info(a, h, way, W, P, psel=None, ev_dn=None, mid=0):
    """Per eviction decision (miss in a full set), from measured hit/miss only, for a policy with
    a 1-in-P insertion throttle synced to phase 0 at stream start (throttled insertion m is kept
    iff m % P == P - 1): (inserts until the next kept one, is a kept-and-not-yet-hit line
    resident, mode, accesses since the last mode switch). Adaptive data (psel, ev_dn, mid): only
    misses while psel >= mid are throttled, and ev_dn leader insertions advance the counter."""
    kept = [False] * W; full = [False] * W; m = 0; out = []; last_sw = 0
    for t in range(len(a)):
        w = int(way[t])
        thr = True if psel is None else psel[t] >= mid
        if psel is not None:
            m += int(ev_dn[t])
            if t and (psel[t] >= mid) != (psel[t - 1] >= mid):
                last_sw = t
        if h[t]:
            kept[w] = False
        else:
            if all(full):
                out.append(((P - 1 - m) % P, any(kept), "brrip" if thr else "srrip", t - last_sw))
            kept[w] = thr and m % P == P - 1; full[w] = True; m += int(thr)
    return out


def load_col(data_dir, split, col):
    import pandas as pd
    from pathlib import Path
    df = pd.read_parquet(Path(data_dir) / "samples.parquet", columns=[col, "split"])
    return df[df["split"] == split][col].reset_index(drop=True)


class TrueStateChooser:
    """Applies the true way at every access; records the model's pick at eviction decisions."""

    def __init__(self, A, M, true_way, N, W, rec, keep, ages, seen=None, method=None):
        self.A, self.M, self.F, self.N, self.W, self.rec, self.keep = A, M, true_way, N, W, rec, keep
        self.ages, self.seen, self.method = ages, seen, method      # ages None = measured truth
        B = A.shape[0]
        self.k = np.zeros(B, np.int64)
        self.last = np.full((B, W), -1, np.int64)            # last use per way (true history)
        self.cand = np.ones((B, W), bool)                     # bit-PLRU reset-all bits
        self.rng = np.random.default_rng(0)

    def __call__(self, t, way_lines, score):
        lines = way_lines.cpu().numpy(); sc = score.detach().cpu().numpy()
        B, W = sc.shape
        v = np.zeros((B, W), np.float32); ph = np.zeros(B, np.float32)
        for i in range(B):
            if not self.M[i, t] or not self.keep[i]:
                continue
            b = int(self.A[i, t]); w = int(self.F[i, t])
            if (lines[i] == b).any():
                ph[i] = 1.0
            else:
                if not (lines[i] == self.N).any():            # eviction decision
                    c = self.cand[i]; pk = int(np.argmax(sc[i]))
                    ag = None if self.ages is None else self.ages[i, t]
                    self.rec.append(dict(pick_age=None if ag is None else int(ag[pk]), pick_right=pk > w,
                                         n_old=None if ag is None else int((ag == 3).sum()),
                                         seen=None if self.seen is None or ag is None
                                         else bytes(ag.astype(np.uint8)) in self.seen,
                                         method=None if self.method is None else int(self.method[i, t]),
                                         row=i, k=int(self.k[i]),
                                         gru=int(np.argmax(sc[i])) == w,
                                         lru=int(np.argmin(self.last[i])) == w,
                                         plru=(int(np.argmax(c)) if c.any() else 0) == w,
                                         top2=w in np.argsort(-sc[i])[:2]))
                    self.k[i] += 1
                v[i, w] = 1.0
            self.last[i, w] = t
            self.cand[i, w] = False
            if not self.cand[i].any():
                self.cand[i] = True
        dev = score.device
        return torch.from_numpy(v).to(dev), torch.from_numpy(ph).to(dev)


def bucket(k):
    for lo, hi in zip(BK[:-1], BK[1:]):
        if lo <= k < hi:
            return f"{lo}-{hi if hi < 10 ** 9 else 'end'}"


def summarise(recs, W):
    out = {"decisions": len(recs)}
    if not recs:
        return out
    for key in ("gru", "lru", "plru", "top2"):
        out[key] = float(np.mean([r[key] for r in recs]))
    out["random"] = 1 / W
    if recs[0].get("seen") is not None:
        sn = [r for r in recs if r["seen"]]; un = [r for r in recs if not r["seen"]]
        out["state_seen_in_training"] = {"share_of_decisions": len(sn) / len(recs),
                                         "gru_when_seen": float(np.mean([r["gru"] for r in sn])) if sn else None,
                                         "gru_when_unseen": float(np.mean([r["gru"] for r in un])) if un else None}
    wr = [r for r in recs if not r["gru"]]
    if wr and wr[0]["pick_age"] is None:
        out["wrong_picks"] = {"n": len(wr), "pick_right_of_victim": sum(r["pick_right"] for r in wr)}
    elif wr:
        out["wrong_picks"] = {"n": len(wr),
                              "pick_age": dict(sorted(Counter(r["pick_age"] for r in wr).items())),
                              "pick_was_old_but_right_of_victim": sum(r["pick_age"] == 3 and r["pick_right"] for r in wr),
                              "pick_was_old_left_of_victim": sum(r["pick_age"] == 3 and not r["pick_right"] for r in wr),
                              "old_lines_when_wrong": dict(sorted(Counter(r["n_old"] for r in wr).items()))}
    by = {}
    for r in recs:
        by.setdefault(bucket(r["k"]), []).append(r)
    out["by_depth"] = {b: {"n": len(rs), **{k: round(float(np.mean([r[k] for r in rs])), 4)
                                             for k in ("gru", "lru", "plru")}}
                       for b, rs in sorted(by.items(), key=lambda x: int(x[0].split("-")[0]))}
    for key, name in (("pool", "by_pool"), ("method", "by_method"), ("kept_resident", "by_kept_resident"),
                      ("mode", "by_mode"), ("since_switch", "by_accesses_since_switch")):
        if recs[0].get(key) is not None:
            g = {}
            for r in recs:
                g.setdefault(r[key], []).append(r)
            out[name] = {str(p): {"n": len(rs), **{k: round(float(np.mean([r[k] for r in rs])), 4)
                                                   for k in ("gru", "top2", "lru", "plru")}}
                         for p, rs in sorted(g.items())}
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", nargs="+", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--train-dir", default=None,
                    help="also mark each decision whose exact age state (rule) occurs at a decision in this "
                         "dataset's train split: does the GRU fail on states it never saw?")
    ap.add_argument("--truth", choices=["rule", "measured"], default="rule",
                    help="rule: true state from the fitted rule (grading only); measured: from the dataset's "
                         "measured filled_way (probe datasets), no rule anywhere")
    ap.add_argument("--throttle-period", type=int, default=None,
                    help="policy has a 1-in-P insertion throttle synced to phase 0 at stream start "
                         "(simulated DRRIP mode A): split decisions by whether a kept, not-yet-hit "
                         "line is resident, and report first wrong evictions the same way. Adaptive "
                         "data (psel column): also split by mode and by accesses since the last switch")
    ap.add_argument("--out", default=None)
    ap.add_argument("--per-stream", action="store_true",
                    help="also save one record per stream (length, decisions, right picks, first wrong "
                         "decision free-running, hit/miss right), e.g. for scripts/by_length_table.py")
    ap.add_argument("--final-test", action="store_true",
                    help="the ONE grading of a test split: needs --split test and a new --out file; "
                         "refuses if --out exists, so a test set is graded once")
    a = ap.parse_args()
    if a.final_test:
        if a.split != "test" or not a.out:
            raise SystemExit("--final-test needs --split test and --out")
        if Path(a.out).exists():
            raise SystemExit(f"{a.out} exists: this test set was already graded")
    elif a.split == "test":
        raise SystemExit("diagnostics run on val only (the one test grading uses --final-test)")
    torch.set_num_threads(8)
    model = slot_from_ckpt(torch.load(a.ckpt, map_location="cpu", weights_only=False)).eval()
    W, N = model.W, model.N
    seen = None
    if a.train_dir:
        tr = load_streams(a.train_dir, "train", N); seen = set(); ndec = 0
        for i in range(len(tr["lens"])):
            s_ = tr["A"][i, : tr["lens"][i]].tolist()
            h, _, c, ag = rule_history(s_, W)
            full = np.r_[False, (c[:-1] >= 0).all(1)]
            for t in np.nonzero((~h) & full)[0]:
                seen.add(bytes(ag[t].astype(np.uint8))); ndec += 1
        print(f"train states: {len(seen):,} distinct age states over {ndec:,} eviction decisions "
              f"(possible age vectors: 4^{W} = {4 ** W:,})")
    res = {}
    for d in a.data_dir:
        data = load_streams(d, a.split, N)
        meas = a.truth == "measured"
        if meas:
            from cpl.train_hindsight import load_filled_way
            FW = load_filled_way(d, a.split)
            MT = load_col(d, a.split, "method"); pools = load_col(d, a.split, "pool")
        recs, free, dropped, exact_rows, thr = [], [], 0, set(), {}
        PS = ED = None; mid = 0
        if a.throttle_period:
            import pyarrow.parquet as pq_
            if "psel" in pq_.read_schema(Path(d) / "samples.parquet").names:
                PS, ED = load_col(d, a.split, "psel"), load_col(d, a.split, "ev_dn")
                mid = int(json.loads((Path(d) / "meta.json").read_text())["psel_mid"])
        row0 = 0
        for A, P, M, kw in iterate(data, a.bs, False, None):
            An, Pn, Mn = A.numpy(), P.numpy() > 0.5, M.numpy() > 0
            B, T = An.shape
            F = np.zeros((B, T), np.int64); keep = np.ones(B, bool); conts = []; hits = []
            AG = None if meas else np.zeros((B, T, W), np.int64)
            MTb = np.zeros((B, T), np.int64) if meas else None
            for i in range(B):
                L = int(Mn[i].sum()); s = An[i, :L].tolist()
                if meas:
                    h, w, c, ok = measured_history(s, Pn[i, :L], FW[row0 + i], W)
                    MTb[i, :L] = np.asarray(MT[row0 + i])[:L]
                    if not ok:
                        keep[i] = False; dropped += 1
                else:
                    h, w, c, ag = rule_history(s, W)
                    AG[i, :L] = ag
                    if (h != Pn[i, :L]).any():
                        keep[i] = False; dropped += 1
                F[i, :L] = w; conts.append(c); hits.append(h)
                if a.throttle_period:
                    thr[row0 + i] = throttle_info(s, h, w, W, a.throttle_period,
                                                  None if PS is None else np.asarray(PS[row0 + i]),
                                                  None if ED is None else np.asarray(ED[row0 + i]), mid)
                if len(set(s)) == W + 1:
                    exact_rows.add(row0 + i)
            rb = []
            model(A, chooser=TrueStateChooser(An, Mn, F, N, W, rb, keep, AG, seen, MTb), **kw)
            for r in rb:
                r["row"] += row0
                if meas:
                    r["pool"] = int(pools[r["row"]])
                if a.throttle_period:
                    r["until_kept"], r["kept_resident"], md, since = thr[r["row"]][r["k"]]
                    if PS is not None:
                        r["mode"] = md
                        r["since_switch"] = next(f"{lo}-{hi - 1}" for lo, hi in ((0, 16), (16, 64), (64, 256), (256, 10 ** 6))
                                                 if lo <= since < hi)
            recs += rb
            lg, cm = model(A, return_contents=True, **kw)             # free-running
            cm = cm.numpy(); pred_hit = (lg > 0).numpy()
            for i in range(B):
                if not keep[i]:
                    continue
                L = int(Mn[i].sum()); h, c = hits[i], conts[i]
                full = np.r_[False, (c[:-1] >= 0).all(1)]
                dec = (~h) & full                                     # eviction decisions
                k_at = np.cumsum(dec) - 1
                diff = (cm[i, :L] != c).any(1)
                first = int(np.argmax(diff)) if diff.any() else None
                free.append({"row": row0 + i, "acc_hits": int((pred_hit[i, :L] == Pn[i, :L]).sum()), "n_access": L,
                             "decisions": int(dec.sum()),
                             "first_wrong": None if first is None else int(k_at[first]),
                             "exact": (row0 + i) in exact_rows,
                             "first_wrong_kept_resident": None if first is None or not a.throttle_period
                             else bool(thr[row0 + i][int(k_at[first])][1])})
            row0 += B
        g = summarise(recs, W)
        ge = summarise([r for r in recs if r["row"] in exact_rows], W)
        ev = [f for f in free if f["decisions"] > 0]
        fr = {"per_access_hit_miss_acc": sum(f["acc_hits"] for f in free) / max(sum(f["n_access"] for f in free), 1),
              "streams_with_evictions": len(ev),
              "no_wrong_eviction": sum(f["first_wrong"] is None for f in ev),
              "first_wrong_depth": dict(sorted(Counter(bucket(f["first_wrong"]) for f in ev
                                                       if f["first_wrong"] is not None).items())),
              "decisions_before_first_wrong_median": float(np.median(
                  [f["decisions"] if f["first_wrong"] is None else f["first_wrong"] for f in ev])) if ev else None,
              "decisions_per_stream_median": float(np.median([f["decisions"] for f in ev])) if ev else None}
        if a.throttle_period:
            fw_ = [f["first_wrong_kept_resident"] for f in ev if f["first_wrong"] is not None]
            fr["first_wrong_with_kept_line_resident"] = {"yes": sum(fw_), "no": len(fw_) - sum(fw_)}
        why = "measured ways contradict hit/miss" if meas else "rule != label"
        res[d] = {"truth": a.truth, "dropped": dropped, "dropped_reason": why, "given_true_state": g,
                  "given_true_state_measured_victims_only": ge, "free_running": fr}
        if a.per_stream:
            per = {f["row"]: {"row": f["row"], "n_access": f["n_access"], "decisions": f["decisions"],
                              "first_wrong": f["first_wrong"], "acc_hits": f["acc_hits"],
                              **{k: 0 for k in ("right", "top2", "lru", "plru")}} for f in free}
            for r in recs:
                q = per[r["row"]]
                for k, rk in (("right", "gru"), ("top2", "top2"), ("lru", "lru"), ("plru", "plru")):
                    q[k] += bool(r[rk])
            res[d]["per_stream"] = list(per.values())
        print(f"\n{d} [{a.split}]  truth={a.truth}  (streams dropped, {why}: {dropped})")
        print(f"  given true state: {g['decisions']} decisions  GRU {g.get('gru', 0):.4f}  (top-2 {g.get('top2', 0):.4f})  "
              f"LRU {g.get('lru', 0):.4f}  bit-PLRU {g.get('plru', 0):.4f}  random {1 / W:.4f}")
        for b, r in g.get("by_depth", {}).items():
            print(f"     decisions {b:>8}: n {r['n']:6d}  GRU {r['gru']:.4f}  LRU {r['lru']:.4f}  bit-PLRU {r['plru']:.4f}")
        if "state_seen_in_training" in g:
            print(f"  state seen in training: {g['state_seen_in_training']}")
        if "first_wrong_with_kept_line_resident" in fr:
            print(f"  first wrong eviction (free-running) with a kept line resident: {fr['first_wrong_with_kept_line_resident']}")
        for name in ("by_pool", "by_method", "by_kept_resident", "by_mode", "by_accesses_since_switch"):
            for p, r in g.get(name, {}).items():
                print(f"     {name[3:]} {p:>3}: n {r['n']:6d}  GRU {r['gru']:.4f}  top-2 {r['top2']:.4f}  "
                      f"LRU {r['lru']:.4f}  bit-PLRU {r['plru']:.4f}")
        if "wrong_picks" in g:
            print(f"  wrong picks: {g['wrong_picks']}")
        if ge["decisions"]:
            print(f"  measured victims only (17-line streams): {ge['decisions']} decisions  GRU {ge['gru']:.4f}  "
                  f"bit-PLRU {ge['plru']:.4f}  LRU {ge['lru']:.4f}")
        print(f"  free-running: per-access hit/miss {fr['per_access_hit_miss_acc']:.4%}; "
              f"{fr['no_wrong_eviction']}/{fr['streams_with_evictions']} streams with no wrong "
              f"eviction; first wrong at decision {fr['first_wrong_depth']}; median right in a row "
              f"{fr['decisions_before_first_wrong_median']} of median {fr['decisions_per_stream_median']}")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, default=float)


if __name__ == "__main__":
    main()
