"""Train the slot cache model with HINDSIGHT victim candidates (no victim labels needed).

The hardware only gives hit/miss per access, but those labels constrain evictions:
  * line x is accessed again and HITS   -> x was not evicted in between (protected)
  * line x is accessed again and MISSES -> x was evicted somewhere in between (must go,
                                           before that next access = its deadline)
  * line x is never accessed again, or a way is empty / holds a pre-stream line
                                         -> evicting it is free
At each miss the model may only evict an *allowed* way: protected lines are excluded,
and a choice is allowed only if every remaining deadline can still be met (each miss
evicts one line; earliest-deadline-first check). The model picks its best-scoring
allowed way (Gumbel exploration on non-empty ways early on), so training residency
always agrees with the labels, and the loss is the partial-label loss
-log P(victim in allowed set). Empty ways are filled lowest-index first (the model's
fill-order naming, cpl.model.slot_cache); such fills are not a learned decision and
carry no loss. If a canonical fill is ever disallowed by the labels it is counted as
an inconsistency (on simulated data the count MUST be 0).

Evaluation is the real test and uses no labels: the model runs free (hard victims)
and is scored on hit/miss exactly like cpl.train_hits.

``--observed-train`` (for adaptive policies, see cpl.observed): train under the
observed-outcome protocol. The model's OWN victim choice drives residency (the hindsight
allowed set only defines the loss), and each access's true outcome then corrects
residency exactly as at observed-outcome evaluation. So the model meets its own mistakes
and the surprises that reveal hidden policy state. Model selection uses observed-outcome
val accuracy. ``--init-from`` starts from a trained checkpoint of the same geometry.

``--counter-period P`` (a policy with a 1-in-P insertion throttle, e.g. BRRIP, whose counter
was synced to phase 0 at stream start, cpl.data.counter_sync): an extra loss on the model's
counter output (cpl.model.slot_cache). Its label at access t, "insertions until the next kept
one", is (P - 1 - misses before t) mod P: from MEASURED hit/miss only, valid when every miss
in the measured set is a throttled insertion (followers in the throttled mode).
A GRU did not learn mod-P counting from this loss (2 epochs: 6% right, chance 3%).

``--bypass``: the model may also NOT store a missed line (Tiger Lake L3 drop mode). Hindsight
allows it when the line's next access is not a hit and every forced eviction can still happen at a
later miss. Per-access extra inputs (dataset meta ``side_cols``) go to the model's global state and
its bypass score. Not combined with --observed-train.

``--counter-input P``: instead GIVE the model the counter as exact bookkeeping (cpl.model.
slot_cache, like --use-ages), counted from its own misses; same phase-0 assumption.

    python -m cpl.train_hindsight --data-dir <stream dataset> --test-dir <independent set> \
        --epochs 15 --run-dir runs/hindsight
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from cpl.model.hit_gru import NUM_BLOCKS
from cpl.model.slot_cache import build_slot_model
from cpl.observed import ObservedChooser
from cpl.train_hits import (base_rate_baseline, batch_arrays, batch_sets, data_geometry, evaluate, load_streams,
                            side_dim_of)
from cpl.utils.seed import set_seed

N = NUM_BLOCKS
FAR = 1 << 30


def next_access(A: np.ndarray, L: np.ndarray) -> np.ndarray:
    """nxt[i, t] = index of the next access to the same line after t (FAR if none)."""
    B, T = A.shape
    nxt = np.full((B, T), FAR, np.int64)
    for i in range(B):
        seen = {}
        for t in range(int(L[i]) - 1, -1, -1):
            b = int(A[i, t])
            nxt[i, t] = seen.get(b, FAR)
            seen[b] = t
    return nxt


def length_buckets(lens, bs, max_tokens, rng):
    """Batches of streams of similar length: at most ``bs`` streams and at most
    ``max_tokens`` padded steps (streams x longest stream) per batch, in random order.
    Streams are sorted by length with random tie-breaking, so batches differ between
    epochs; without it, one 2,000-step stream pads a whole batch of 60-step streams."""
    order = np.lexsort((rng.random(len(lens)), lens))
    batches, cur, cur_max = [], [], 0
    for i in order:
        L = int(lens[i])
        if cur and (len(cur) + 1 > bs or (len(cur) + 1) * max(cur_max, L) > max_tokens):
            batches.append(np.array(cur)); cur, cur_max = [], 0
        cur.append(i); cur_max = max(cur_max, L)
    if cur:
        batches.append(np.array(cur))
    return [batches[k] for k in rng.permutation(len(batches))]


def iterate_with_victims(data, bs, rng, with_victims, max_tokens=0):
    """Like cpl.train_hits.iterate (shuffled), also yielding true victim ways when asked
    and the set tensors (``kw``, empty for single-set data). ``max_tokens`` > 0: batch by
    length (length_buckets) instead of uniformly at random."""
    if max_tokens > 0:
        groups = length_buckets(data["lens"], bs, max_tokens, rng)
    else:
        idx = rng.permutation(len(data["lens"]))
        groups = [idx[s : s + bs] for s in range(0, len(idx), bs)]
    for j in groups:
        T = int(data["lens"][j].max())
        F = data["F"][j, :T] if with_victims else None
        yield (*batch_arrays(data, j, T), F, batch_sets(data, j, T))


class HindsightChooser:
    """Per-batch victim chooser + partial-label loss, called by the model each step.

    All constraints are PER SET (spec §5): a line's next access is in its own set (line
    ids are unique per set), and the deadline check counts only misses in that set."""

    def __init__(self, A, P, M, explore: float, conf_weight: bool, Sl=None, n_blocks: int = N,
                 own_choice: bool = False, certain_only: bool = False):
        self.own_choice = own_choice          # --observed-train: residency follows the model's choice
        # --certain-only: a stream's loss stops after its first replacement decision whose victim
        # the labels do not pin down. Until then every victim was forced, so residency AND way
        # positions are the hardware's; after a guess they may not be (positions drift with depth,
        # scripts/late_victims.py). Uses hit/miss labels only, no policy knowledge.
        self.certain_only = certain_only
        self.cut = np.zeros(A.shape[0], bool)
        self.A = A.numpy(); self.M = M.numpy() > 0
        self.N = n_blocks
        self.lab = P.numpy() > 0.5                                    # majority label
        self.conf = np.abs(2 * P.numpy() - 1) if conf_weight else np.ones_like(self.lab, float)
        self.L = self.M.sum(1)
        self.nxt = next_access(self.A, self.L)
        self.Sl = np.zeros(self.A.shape, np.int64) if Sl is None else Sl.numpy()
        miss = (~self.lab) & self.M
        S = int(self.Sl.max()) + 1
        # cm[i, j, t] = misses in set slot j during [0, t]
        self.cm = np.stack([np.cumsum(miss & (self.Sl == j), 1) for j in range(S)], 1)
        B = self.A.shape[0]
        self.last = np.full((B, self.N + 1), -1, np.int64)            # last access time per line
        self.explore = explore
        self.losses, self.n_dec = [], 0
        self.n_incons = 0

    def _misses_between(self, i, j, t, d):                            # misses in set j during (t, d)
        return int(self.cm[i, j, d - 1] - self.cm[i, j, t]) if d - 1 > t else 0

    def _bypass_ok(self, i, t, lines):
        """Not storing the missed line at t is consistent with the labels: its next access is not a
        hit, and every line that must go before its deadline can still go at a LATER miss."""
        d = int(self.nxt[i, t])
        if d < FAR and d < self.L[i] and self.lab[i, d]:
            return False
        return self._feasible_without(i, t, lines)

    def _feasible_without(self, i, t, lines):
        j = int(self.Sl[i, t])
        must = []
        for w in range(len(lines)):
            x = int(lines[w])
            if x == self.N or self.last[i, x] < 0:
                continue
            d = int(self.nxt[i, self.last[i, x]])
            if d < FAR and d < self.L[i] and not self.lab[i, d]:
                must.append(d)
        must.sort()
        return all(k + 1 <= self._misses_between(i, j, t, d) for k, d in enumerate(must))

    def _allowed(self, i, t, lines, store_new=False):
        """Ways whose eviction keeps every label reachable. ``store_new``: the missed line at t is
        stored too (bypass models), so its own deadline counts: if its next access is a miss it must
        also leave at a later miss (a line that misses again could otherwise be stored for free)."""
        W = len(lines)
        j = int(self.Sl[i, t])
        free, must = [], []                                           # must: (deadline, way)
        for w in range(W):
            x = int(lines[w])
            if x == self.N or self.last[i, x] < 0:
                free.append(w); continue
            d = int(self.nxt[i, self.last[i, x]])
            if d >= FAR or d >= self.L[i]:
                free.append(w)
            elif not self.lab[i, d]:
                must.append((d, w))
            # else: next access hits -> protected
        if store_new:
            d = int(self.nxt[i, t])
            if d < FAR and d < self.L[i] and not self.lab[i, d]:
                must.append((d, -1))                                  # the new line (cannot be the victim)
        must.sort()

        def feasible(ms):
            return all(k + 1 <= self._misses_between(i, j, t, d) for k, (d, _) in enumerate(ms))

        if feasible(must):
            return free + [w for _, w in must if w >= 0]
        return [w for j, (_, w) in enumerate(must) if w >= 0 and feasible(must[:j] + must[j + 1:])]

    def __call__(self, t, way_lines, score):
        B, K = score.shape
        lines = way_lines.cpu().numpy()
        W = lines.shape[1]
        byp = K == W + 1                                              # model with a bypass option (last score)
        v = np.zeros((B, W), np.float32); ph = np.zeros(B, np.float32)
        allowed = np.zeros((B, K), bool); opts = np.ones((B, K), bool); use = np.zeros(B, np.float32)
        sc = score.detach().cpu().numpy()
        if self.explore > 0:
            sc = sc + self.explore * -np.log(-np.log(np.random.rand(B, K).clip(1e-9, 1 - 1e-9)))
        for i in range(B):
            if not self.M[i, t]:
                continue
            b = int(self.A[i, t])
            where = np.nonzero(lines[i] == b)[0]
            if self.lab[i, t]:
                if len(where):
                    ph[i] = 1.0                                       # consistent hit
                else:                                                 # label hit, model says absent
                    self.n_incons += 1; self.cut[i] = True
                    empty = np.nonzero(lines[i] == self.N)[0]
                    w = int(empty[0]) if (self.own_choice and len(empty)) else int(np.argmax(sc[i, :W]))
                    v[i, w] = 1.0
            else:
                if len(where):                                        # label miss, model says present
                    self.n_incons += 1; self.cut[i] = True
                    v[i, int(where[0])] = 1.0                         # re-fetch into the same way
                elif byp:                                             # options: any filled way, the lowest empty one, or bypass
                    # A set that looks part-empty may hold lines the stream never shows (sets are not
                    # flushed on the hardware), so a filled way may be the victim even then.
                    empt = np.nonzero(lines[i] == self.N)[0]
                    ways = [w for w in range(W) if lines[i, w] != self.N] + ([int(empt[0])] if len(empt) else [])
                    al = [w for w in self._allowed(i, t, lines[i], store_new=True) if w in ways]
                    if self._bypass_ok(i, t, lines[i]):
                        al = al + [W]
                    if not al:
                        self.n_incons += 1; self.cut[i] = True
                        al = ways + [W]
                    opts[i] = False; opts[i, ways + [W]] = True
                    if len(al) < len(ways) + 1:
                        allowed[i, al] = True; use[i] = self.conf[i, t]
                    c = al[int(np.argmax(sc[i, al]))]
                    if c < W:
                        v[i, c] = 1.0                                 # else: bypass, the line is not stored
                elif (lines[i] == self.N).any():                      # fill-order naming
                    w = int(np.nonzero(lines[i] == self.N)[0][0])
                    if w not in self._allowed(i, t, lines[i]):
                        self.n_incons += 1; self.cut[i] = True
                    v[i, w] = 1.0
                else:
                    al = self._allowed(i, t, lines[i])
                    if not al:
                        self.n_incons += 1
                        al = list(range(W)); self.cut[i] = True
                    elif len(al) < W and not (self.certain_only and self.cut[i]):
                        allowed[i, al] = True; use[i] = self.conf[i, t]
                    if len(al) > 1:
                        self.cut[i] = True                            # positions uncertain from here on
                    if self.own_choice:                               # loss from hindsight, choice from the model
                        w = int(np.argmax(sc[i]))
                    else:
                        w = al[int(np.argmax(sc[i, al]))]
                    v[i, w] = 1.0
            self.last[i, b] = t
        if use.any():
            al = torch.from_numpy(allowed).to(score.device)
            u = torch.from_numpy(use).to(score.device)
            op = torch.from_numpy(opts).to(score.device)
            lp = torch.logsumexp(score.masked_fill(~al, -1e9), -1) - torch.logsumexp(score.masked_fill(~op, -1e9), -1)
            self.losses.append(-(lp * u).sum()); self.n_dec += float(use.sum())
        dev = score.device
        return torch.from_numpy(v).to(dev), torch.from_numpy(ph).to(dev)


class VictimLabelChooser:
    """Supervise each full-set miss with its true victim way (``filled_way``): either
    MEASURED on the hardware (probe datasets, cpl.data.probe_victims, merged by
    scripts/merge_probe_sets.py: policy-agnostic) or, for capacity tests only, from a
    simulator (clearly labelled simulated datasets). Residency then follows the true
    history exactly (fill-order naming makes model ways = simulator ways). Loss:
    cross-entropy of the score over ways against the true way."""

    def __init__(self, P, M, F, n_blocks: int = N):
        self.lab = P.numpy() > 0.5; self.M = M.numpy() > 0; self.F = F; self.N = n_blocks
        self.losses, self.n_dec, self.n_incons = [], 0, 0

    def __call__(self, t, way_lines, score):
        B, W = score.shape
        lines = way_lines.cpu().numpy()
        v = np.zeros((B, W), np.float32); ph = np.zeros(B, np.float32)
        tgt = np.full(B, -1, np.int64)
        for i in range(B):
            if not self.M[i, t]:
                continue
            if self.lab[i, t]:
                ph[i] = 1.0
                continue
            w = int(self.F[i, t])
            if (lines[i] == self.N).any():                # empty fill: not a decision
                if w != int(np.nonzero(lines[i] == self.N)[0][0]):
                    self.n_incons += 1
            else:
                tgt[i] = w
            v[i, w] = 1.0
        sel = tgt >= 0
        if sel.any():
            st = torch.from_numpy(sel); tg = torch.from_numpy(tgt[sel])
            self.losses.append(torch.nn.functional.cross_entropy(score[st], tg, reduction="sum"))
            self.n_dec += int(sel.sum())
        return torch.from_numpy(v), torch.from_numpy(ph)


def counter_labels(P, M, period):
    """[B, T] "insertions until the next kept one" before each access (-100 = padding):
    (period - 1 - misses before t) mod period, misses from the measured hit/miss labels."""
    miss = ((P <= 0.5) & (M > 0)).long()
    before = torch.cumsum(miss, 1) - miss
    lab = (period - 1 - before) % period
    return torch.where(M > 0, lab, torch.full_like(lab, -100))


def load_filled_way(data_dir, split):
    """filled_way per stream (probe-measured or simulated datasets), padded with -1, aligned with load_streams."""
    import pandas as pd
    import pyarrow.parquet as pq
    path = Path(data_dir) / "samples.parquet"
    if "filled_way" not in pq.read_schema(path).names:
        raise SystemExit("--victim-labels needs a dataset with measured or simulated victims (filled_way)")
    df = pd.read_parquet(path, columns=["filled_way", "split"])
    df = df[df["split"] == split].reset_index(drop=True)
    T = int(df["filled_way"].map(len).max())
    F = np.full((len(df), T), -1, np.int8)            # way index < 128; int8 keeps long-stream sets small
    for i, f in enumerate(df["filled_way"]):
        F[i, :len(f)] = f
    return F


@torch.no_grad()
def evaluate_observed(model, data, bs=1024):
    """Val/test accuracy under the observed-outcome protocol (cpl.observed)."""
    from cpl.train_hits import iterate
    model.eval()
    correct = tot = 0.0
    for A, P, M, kw in iterate(data, bs, False, None):
        ch = ObservedChooser(A.numpy(), P.numpy() > 0.5, M.numpy() > 0, model.N)
        logits = model(A, chooser=ch, **kw)
        correct += float((((logits > 0) == (P > 0.5)) * (M > 0)).sum()); tot += float(M.sum())
    model.train()
    return {"acc": correct / max(tot, 1), "n_access": int(tot)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--test-dir", default=None)
    ap.add_argument("--run-dir", default="runs/hindsight")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d-way", type=int, default=32)
    ap.add_argument("--d-glob", type=int, default=32)
    ap.add_argument("--explore", type=float, default=1.0, help="Gumbel exploration at epoch 0, fades to 0")
    ap.add_argument("--conf-weight", action="store_true",
                    help="weight each decision by label confidence |2p-1| (for noisy hardware labels)")
    ap.add_argument("--use-ages", action="store_true", help="give the model per-way line ages (recency/insertion ranks)")
    ap.add_argument("--victim-labels", action="store_true",
                    help="CAPACITY TEST, simulated data only: supervise with the true victims instead of hindsight")
    ap.add_argument("--no-set-id", action="store_true",
                    help="ABLATION (multi-set data): withhold the set identity e(a) from the model")
    ap.add_argument("--no-global", action="store_true", help="ABLATION: no global state g (it stays 0)")
    ap.add_argument("--d-set", type=int, default=16, help="size of the set identity e(a)")
    ap.add_argument("--observed-train", action="store_true",
                    help="train and select under the observed-outcome protocol (own victim choices + corrections)")
    ap.add_argument("--certain-only", action="store_true",
                    help="loss only up to each stream's first decision whose victim the labels leave open")
    ap.add_argument("--counter-period", type=int, default=0,
                    help="throttle period P: add the counter output and its loss (see module doc)")
    ap.add_argument("--counter-input", type=int, default=0,
                    help="throttle period P: give the model the counter as an input (see module doc)")
    ap.add_argument("--psel-input", action="store_true",
                    help="adaptive data: give the model the set-dueling selector (dataset column psel, "
                         "midpoint from meta psel_mid) as exact bookkeeping (cpl.model.slot_cache)")
    ap.add_argument("--counter-weight", type=float, default=1.0, help="weight of the counter loss")
    ap.add_argument("--init-from", default=None, help="start from this checkpoint (same geometry)")
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="batch by length: at most this many padded steps per batch (0 = random batches)")
    ap.add_argument("--ways", type=int, default=0,
                    help="associativity of the modelled cache level (0 = meta.json 'W', default 16)")
    ap.add_argument("--bypass", action="store_true",
                    help="the model may decline to store a missed line (adaptive keep/drop of L2 victims)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--resume", action="store_true",
                    help="continue from <run-dir>/last.pt (saved after every epoch) if it exists")
    args = ap.parse_args(argv)

    set_seed(args.seed); np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    run_dir = Path(args.run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    geo = data_geometry(args.data_dir)
    args.num_blocks, args.s_max = geo["num_blocks"], geo["s_max"]
    args.side_dim = side_dim_of(args.data_dir)              # per-access extra inputs of the dataset (meta side_cols)
    args.ways = args.ways or geo["ways"]
    args.n_set_ids = 0 if args.no_set_id else geo["n_set_ids"]
    args.use_global = not args.no_global
    args.psel_mid = 0
    if args.psel_input:
        args.psel_mid = int(json.loads((Path(args.data_dir) / "meta.json").read_text())["psel_mid"])
    train = load_streams(args.data_dir, "train", args.num_blocks)
    val = load_streams(args.data_dir, "val", args.num_blocks)
    if args.max_train and len(train["lens"]) > args.max_train:
        train = {k: v[: args.max_train] for k, v in train.items()}
    if args.victim_labels:
        train["F"] = load_filled_way(args.data_dir, "train")
        if args.max_train:
            train["F"] = train["F"][: args.max_train]
        assert train["F"].shape[0] == len(train["lens"])
    model = build_slot_model({"d_way": args.d_way, "d_glob": args.d_glob, "use_ages": args.use_ages,
                              "ways": args.ways,
                              "num_blocks": args.num_blocks, "sets": args.s_max, "n_set_ids": args.n_set_ids,
                              "d_set": args.d_set, "use_global": args.use_global,
                              "counter_period": args.counter_period, "counter_input": args.counter_input,
                              "psel_mid": args.psel_mid, "side_dim": args.side_dim, "bypass": args.bypass})
    if args.init_from:
        model.load_state_dict(torch.load(args.init_from, map_location="cpu", weights_only=False)["model"],
                              strict=not args.counter_period)          # a new counter output starts fresh
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[hindsight] params={n_params:,} ways={args.ways} train_streams={len(train['lens']):,} "
          f"train_access={int(train['M'].sum()):,} sets/stream<={args.s_max} "
          f"set_id={'e(a) over ' + str(args.n_set_ids) + ' sets' if args.n_set_ids else 'none'} "
          f"global={'on' if args.use_global else 'OFF'}"
          + (f" counter_period={args.counter_period}" if args.counter_period else "")
          + (f" counter_input={args.counter_input}" if args.counter_input else "")
          + (f" psel_input(mid={args.psel_mid})" if args.psel_mid else "")
          + (f" observed-train init={args.init_from}" if args.observed_train else ""), flush=True)

    best = {"acc": -1.0}
    start_ep = 0
    last_path = run_dir / "last.pt"
    if args.resume and last_path.exists():                 # continue exactly where the run stopped
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        best, start_ep = ck["best"], ck["epoch"] + 1
        rng.bit_generator.state = ck["rng"]; np.random.set_state(ck["np_global"])
        torch.set_rng_state(ck["torch_rng"])
        print(f"[resume] from {last_path}: next epoch {start_ep}, best val acc so far {best['acc']:.4f}", flush=True)
    elif args.resume:
        print(f"[resume] no {last_path} yet; starting at epoch 0", flush=True)
    for ep in range(start_ep, args.epochs):
        t0 = time.time()
        explore = args.explore * max(0.0, 1 - ep / max(args.epochs - 1, 1))
        incons = decs = 0; tot = 0.0; c_ok = c_n = 0; c_tot = 0.0
        for A, P, M, F, kw in iterate_with_victims(train, args.batch_size, rng, args.victim_labels,
                                                   args.max_tokens):
            ch = (VictimLabelChooser(P, M, F, args.num_blocks) if args.victim_labels
                  else HindsightChooser(A, P, M, explore, args.conf_weight, kw.get("sets"), args.num_blocks,
                                        own_choice=args.observed_train, certain_only=args.certain_only))
            if not args.n_set_ids:
                kw.pop("set_ids", None)
            model(A, chooser=ch, return_counter=bool(args.counter_period), **kw)
            if not ch.losses:
                continue
            loss = torch.stack(ch.losses).sum() / max(ch.n_dec, 1)
            vloss = float(loss.detach())
            if args.counter_period:
                cl = counter_labels(P, M, args.counter_period)
                cg = model.counter_logits
                c_loss = torch.nn.functional.cross_entropy(cg.reshape(-1, args.counter_period), cl.reshape(-1),
                                                           ignore_index=-100)
                loss = loss + args.counter_weight * c_loss
                sel = cl >= 0
                c_ok += int((cg.argmax(-1)[sel] == cl[sel]).sum()); c_n += int(sel.sum())
                c_tot += float(c_loss.detach()) * int(sel.sum())
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            incons += ch.n_incons; decs += ch.n_dec; tot += vloss * ch.n_dec
        ev = evaluate(model, val, "cpu")                              # free-running, no labels
        obs_txt = ""
        if args.observed_train:                                       # select on observed-outcome val
            ev = {**evaluate_observed(model, val), "free_running_acc": ev["acc"]}
            obs_txt = f" val_acc(observed)={ev['acc']:.4f}"
        print(f"[ep {ep:>2}] explore={explore:.2f} loss={tot / max(decs, 1):.4f} "
              f"{'corrections' if args.observed_train else 'inconsistent_steps'}={incons} "
              f"val_acc(free-running)={ev.get('free_running_acc', ev['acc']):.4f}{obs_txt} "
              + (f"counter_loss={c_tot / max(c_n, 1):.4f} counter_acc(train)={c_ok / max(c_n, 1):.4f} "
                 if args.counter_period else "") +
              f"({time.time() - t0:.0f}s)", flush=True)
        if ev["acc"] > best["acc"]:
            best = ev
            torch.save({"model": model.state_dict(), "args": vars(args)}, run_dir / "best.pt")
        # resumable state after every epoch; written to a temp file and renamed, so a power
        # loss mid-write leaves the previous last.pt intact
        tmp = run_dir / "last.pt.tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep, "best": best,
                    "rng": rng.bit_generator.state, "np_global": np.random.get_state(),
                    "torch_rng": torch.get_rng_state(), "args": vars(args)}, tmp)
        tmp.replace(last_path)

    summary = {"params": n_params, "best_val": best, "base_rate_val": base_rate_baseline(train, val)}
    if args.test_dir:
        model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu")["model"])
        test = load_streams(args.test_dir, None, args.num_blocks)
        summary["independent_test"] = evaluate(model, test, "cpu")
        if args.observed_train:
            summary["independent_test_observed"] = evaluate_observed(model, test)
            print(f"[TEST on fresh set, observed outcomes] acc={summary['independent_test_observed']['acc']:.4f}", flush=True)
        summary["base_rate_test"] = base_rate_baseline(train, test)
        print(f"[TEST on fresh set] acc={summary['independent_test']['acc']:.4f} "
              f"(base-rate acc={summary['base_rate_test']['acc']:.4f})", flush=True)
    (run_dir / "hit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[done] best_val_acc={best['acc']:.4f} -> {run_dir / 'hit_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
