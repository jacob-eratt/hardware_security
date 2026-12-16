"""Structured cache model: explicit residency + a learned replacement unit.

See docs/design/architecture_spec.md. Three units, run once per access:
  1. set decoder  -- address -> set. Single-set data: every access is set 0
                     (``sets`` may be passed per access for multi-set data).
  2. residency    -- which line sits in each way of each set. Pure bookkeeping:
                     hit <=> the accessed line is in a way of its set.
  3. replacement  -- a learned state per way h[s, w] plus a global state g, updated
                     by GRU cells whose weights are SHARED across ways and sets (one
                     policy for the whole cache). On a miss a scorer picks the victim.

Design rules (each has a reason; see the spec):
  * way identity  -- each way has a learned position vector; without it all ways stay
                     identical and the model can only do random replacement.
  * used-way broadcast -- every way is told the identity of the way just hit/filled;
                     the set summary is a mean, which forgets *which* way was used,
                     and position-dependent policies (tree-PLRU) need it.
  * fill-order naming -- empty ways are filled lowest-index first, in training and
                     evaluation alike. Which physical way the hardware uses for an
                     empty fill is unobservable from hit/miss; naming ways by fill
                     order is a relabelling, so nothing is lost as long as the
                     hardware's fill order is fixed. The learned way identities
                     absorb the relabelling.
  * line ages (optional, ``use_ages``) -- per way, the recency rank (0 = most
                     recently used) and insertion rank (0 = most recently filled) of
                     its line. Exact bookkeeping from the access sequence, nothing
                     learned. Every way's update and score sees the WHOLE set's age
                     vector in way order: rules like tree-PLRU's "which pair in this
                     quarter was used less recently" compare other ways' ages.

  * counter output (optional, ``counter_period`` P > 0) -- a linear read-out of the
                     global state g BEFORE each access, predicting "insertions until the
                     next kept one" (0..P-1) of a 1-in-P insertion throttle (BRRIP). The
                     trainer supervises it from measured misses (cpl.train_hindsight
                     --counter-period), which forces g to hold the counter the scorer needs.

  * counter input (optional, ``counter_input`` P > 0) -- exact bookkeeping, nothing
                     learned: "insertions until the next kept one" of a 1-in-P insertion
                     throttle, (P - 1 - misses so far) mod P, one-hot, given to every way's
                     update and score. Counted from the model's OWN misses (= the true
                     ones while its victims are right). Assumes the counter is at phase 0
                     at stream start (measurements made after cpl.data.counter_sync).

  * selector input (optional, ``psel_mid`` > 0; adaptive data, cpl.data.sim_adaptive_probe)
                     -- exact bookkeeping, nothing learned: the set-dueling selector before
                     each access (the dataset's ``psel`` column, from the observed leader
                     misses), given as clamp((psel - mid + 0.5) / 16, -1, 1) to every
                     way's update and score. The model must learn what it means (which
                     insertion mode the follower set uses). With the counter input, only
                     THROTTLED insertions count: the leader insertions before the access
                     (``ev_dn``) and the model's own misses while psel >= mid.

Victims are always hard (argmax), so residency is exact and P(hit) is 0 or 1. A
trainer may override the victim decision through ``chooser`` (hindsight training,
cpl.train_hindsight). Returns logits of P(hit).
"""
from __future__ import annotations

import torch
from torch import nn

from cpl.model.hit_gru import NUM_BLOCKS

LOGIT = 13.8   # |logit| for a certain hit/miss (P = 1 - 1e-6)


class SlotCacheModel(nn.Module):
    def __init__(self, num_blocks: int = NUM_BLOCKS, ways: int = 16, sets: int = 1,
                 d_way: int = 32, d_glob: int = 32, d_mlp: int = 64, d_pos: int = 8,
                 use_ages: bool = False, n_set_ids: int = 0, d_set: int = 16,
                 use_global: bool = True, counter_period: int = 0,
                 counter_input: int = 0, psel_mid: int = 0, side_dim: int = 0,
                 bypass: bool = False) -> None:
        super().__init__()
        self.side_dim, self.bypass = side_dim, bypass
        self.N, self.W, self.S = num_blocks, ways, sets
        self.use_ages, self.use_global = use_ages, use_global
        self.counter_input, self.psel_mid = counter_input, psel_mid
        d_age = (2 + 2 * ways if use_ages else 0) + counter_input + (1 if psel_mid else 0)
        d_e = d_set if n_set_ids else 0                  # set identity e(a)
        self.d_way, self.d_glob, self.d_e = d_way, d_glob, d_e
        self.way_pos = nn.Parameter(torch.randn(ways, d_pos) * 0.5)     # way identity
        self.h0 = nn.Parameter(torch.randn(ways, d_way) * 0.1)          # per-way initial state
        # way input: [hit here, filled here, was empty, own id, used-way id, set mean, global, (ages), (e)]
        self.way_cell = nn.GRUCell(3 + 2 * d_pos + d_way + d_glob + d_age + d_e, d_way)
        # global input: [mean of new way states, hit, (e), (side: per-access extra inputs)]
        self.glob_cell = nn.GRUCell(d_way + 1 + d_e + side_dim, d_glob)
        # bypass head (optional): score of NOT storing the missed line, from [global, side, set mean]
        self.bypass_head = (nn.Sequential(nn.Linear(d_glob + side_dim + d_way, d_mlp), nn.ReLU(), nn.Linear(d_mlp, 1))
                            if bypass else None)
        # scorer input: [way state, own id, set mean, global, was empty, (ages), (e)]
        self.scorer = nn.Sequential(nn.Linear(d_way + d_pos + d_way + d_glob + 1 + d_age + d_e, d_mlp),
                                    nn.ReLU(), nn.Linear(d_mlp, 1))
        # Unit 1 stand-in: a learned embedding of the true global set index. The set
        # decoder (spec §3.1) will produce e(a) from address bits through the same interface.
        self.set_emb = nn.Embedding(n_set_ids, d_set) if n_set_ids else None
        self.counter_period = counter_period
        self.counter_head = nn.Linear(d_glob, counter_period) if counter_period else None

    def forward(self, accesses: torch.Tensor, sets: torch.Tensor | None = None,
                set_ids: torch.Tensor | None = None, chooser=None, return_contents: bool = False,
                return_counter: bool = False, psel: torch.Tensor | None = None,
                ev_dn: torch.Tensor | None = None, side: torch.Tensor | None = None):
        """``accesses`` [B, T] block ids (pad = N). ``sets`` [B, T] local set slot
        0..S-1 of each access (spec §3.4; default all 0 = single set). ``set_ids`` [B, T]
        global set index, embedded as the set identity e(a) when the model has one.
        ``chooser(t, way_lines, score) -> (v [B,W] one-hot victim, hit [B] 0/1)`` lets a
        trainer make the decision. Returns logits [B, T]; with ``return_contents`` also
        the line held by each way of the accessed set after every access, [B, T, W]
        (-1 = empty). With ``return_counter`` (model with a counter output) the trainer
        reads the counter logits [B, T, P] from ``self.counter_logits``. Any integer dtype is accepted (datasets store ids compactly).
        ``side`` [B, T, side_dim]: per-access extra inputs (model with ``side_dim``), given to the
        global state update and the bypass head. With ``bypass`` the model may also decline to
        store a missed line: the chooser then gets W + 1 scores (last = bypass) and returns an
        all-zero victim row to bypass; running free, the model bypasses when that score beats
        the way it would fill."""
        if self.side_dim and side is None:
            raise ValueError("this model has side inputs; the data must carry them")
        accesses = accesses.long()
        sets = None if sets is None else sets.long()
        set_ids = None if set_ids is None else set_ids.long()
        B, T = accesses.shape
        dev = accesses.device
        N, W, S = self.N, self.W, self.S
        ar = torch.arange(B, device=dev)
        idx = torch.arange(W, device=dev).float()
        if sets is None:
            sets = torch.zeros_like(accesses)
        if self.set_emb is not None and set_ids is None:
            raise ValueError("this model has a set identity input; pass set_ids")
        lines = torch.full((B, S, W), N, dtype=torch.long, device=dev)      # N = empty
        h = self.h0.expand(B, S, W, self.d_way).contiguous()
        pos = self.way_pos[None].expand(B, -1, -1)
        g = torch.zeros(B, self.d_glob, device=dev)
        n_miss = torch.zeros(B, dtype=torch.long, device=dev)            # insertions so far (counter input)
        last_use = torch.full((B, S, W), -1.0, device=dev)               # step of last access
        ins_time = torch.full((B, S, W), -1.0, device=dev)               # step of last fill
        out, contents, glob_seq = [], [], []
        for t in range(T):
            b = accesses[:, t]
            if return_counter:
                glob_seq.append(g)                                          # g before access t
            valid = b != N
            s = sets[:, t]
            ls, hs = lines[ar, s], h[ar, s]                                 # [B,W], [B,W,d]
            ex = [] if self.set_emb is None else [self.set_emb(set_ids[:, t])]          # e(a) [B, d_e]
            exw = [e[:, None].expand(-1, W, -1) for e in ex]
            here = ls == b[:, None]                                        # [B,W]
            hit = here.any(-1).float()
            out.append((2 * hit - 1) * LOGIT)

            empty = (ls == N).float()
            summ = hs.mean(1, keepdim=True).expand(-1, W, -1)
            gx = g[:, None].expand(-1, W, -1)
            extra = []
            if self.use_ages:
                lu, it = last_use[ar, s], ins_time[ar, s]
                rec = (lu[:, None, :] > lu[:, :, None]).sum(-1).float() / (W - 1)   # 0 = most recent
                ins = (it[:, None, :] > it[:, :, None]).sum(-1).float() / (W - 1)
                extra = [rec[..., None], ins[..., None],
                         rec[:, None, :].expand(-1, W, -1), ins[:, None, :].expand(-1, W, -1)]
            if self.psel_mid:
                if psel is None:
                    raise ValueError("this model has a selector input; the data must carry psel")
                ps_t = psel[:, t].long()
                f = ((ps_t - self.psel_mid).float() + 0.5).div(16).clamp(-1, 1)
                extra = extra + [f[:, None, None].expand(-1, W, 1)]
                if ev_dn is not None:
                    n_miss = n_miss + ev_dn[:, t].long()
            if self.counter_input:
                P_ = self.counter_input
                cnt = nn.functional.one_hot((P_ - 1 - n_miss) % P_, P_).float()
                extra = extra + [cnt[:, None].expand(-1, W, -1)]
            score = self.scorer(torch.cat([hs, pos, summ, gx, empty[..., None]] + extra + exw, -1)).squeeze(-1)
            sd = [side[:, t].float()] if self.side_dim else []
            if self.bypass:
                bscore = self.bypass_head(torch.cat([g] + sd + [hs.mean(1)], -1)).squeeze(-1)    # [B]
            if chooser is not None:
                v, hit = chooser(t, ls, torch.cat([score, bscore[:, None]], -1) if self.bypass else score)
            else:
                lowest_empty = torch.where(empty > 0, -idx, torch.full_like(empty, -1e9))
                if self.bypass:                                          # filled ways or the lowest empty one
                    first_e = nn.functional.one_hot(lowest_empty.argmax(-1), W).bool() & (empty > 0)
                    pick = score.masked_fill((empty > 0) & ~first_e, -1e9).argmax(-1)
                else:
                    pick = torch.where(empty.any(-1, keepdim=True), lowest_empty, score).argmax(-1)
                v = nn.functional.one_hot(pick, W).float()               # fill-order naming
                if self.bypass:                                          # compare with the way it would fill
                    s_pick = score.gather(1, pick[:, None]).squeeze(1)
                    v = v * (bscore <= s_pick).float()[:, None]
            hit = hit * valid.float()
            thr = (ps_t >= self.psel_mid).float() if self.psel_mid else 1.0
            n_miss = n_miss + ((1 - hit) * valid.float() * thr).long()
            e_hit = here.float() * hit[:, None]
            e_fill = v * ((1 - hit) * valid.float())[:, None]

            ls_new = torch.where(e_fill > 0, b[:, None].expand(-1, W), ls)
            used = torch.einsum("bw,bwd->bd", e_hit + e_fill, pos)[:, None].expand(-1, W, -1)
            x = torch.cat([e_hit[..., None], e_fill[..., None], empty[..., None], pos, used, summ, gx] + extra + exw, -1)
            hs_new = self.way_cell(x.reshape(B * W, -1), hs.reshape(B * W, -1)).view(B, W, -1)
            if self.use_global:
                g_new = self.glob_cell(torch.cat([hs_new.mean(1), hit[:, None]] + ex + sd, -1), g)
            else:                                   # ablation: g stays 0, no cross-set state
                g_new = g

            m = nn.functional.one_hot(s, S).bool() & valid[:, None]        # write only set s
            lines = torch.where(m[..., None], ls_new[:, None], lines)
            h = torch.where(m[..., None, None], hs_new[:, None], h)
            if self.use_ages:
                tt = torch.full_like(hit, float(t))
                lu_new = torch.where((e_hit + e_fill) > 0, tt[:, None], last_use[ar, s])
                it_new = torch.where(e_fill > 0, tt[:, None], ins_time[ar, s])
                last_use = torch.where(m[..., None], lu_new[:, None], last_use)
                ins_time = torch.where(m[..., None], it_new[:, None], ins_time)
            g = torch.where(valid[:, None], g_new, g)
            if return_contents:
                contents.append(torch.where(ls_new == N, torch.full_like(ls_new, -1), ls_new))
        logits = torch.stack(out, 1)
        if return_counter:
            self.counter_logits = self.counter_head(torch.stack(glob_seq, 1))
        return (logits, torch.stack(contents, 1)) if return_contents else logits


def build_slot_model(cfg: dict) -> SlotCacheModel:
    return SlotCacheModel(num_blocks=cfg.get("num_blocks", NUM_BLOCKS), ways=cfg.get("ways", 16),
                          sets=cfg.get("sets", 1), d_way=cfg.get("d_way", 32),
                          d_glob=cfg.get("d_glob", 32), d_mlp=cfg.get("d_mlp", 64),
                          use_ages=cfg.get("use_ages", False), n_set_ids=cfg.get("n_set_ids", 0),
                          d_set=cfg.get("d_set", 16), use_global=cfg.get("use_global", True),
                          counter_period=cfg.get("counter_period", 0),
                          counter_input=cfg.get("counter_input", 0), psel_mid=cfg.get("psel_mid", 0),
                          side_dim=cfg.get("side_dim", 0), bypass=cfg.get("bypass", False))


def slot_from_ckpt(ck: dict) -> SlotCacheModel:
    """Rebuild a cpl.train_hindsight checkpoint (old checkpoints: single-set defaults)."""
    a = ck["args"]
    m = build_slot_model({"d_way": a["d_way"], "d_glob": a["d_glob"], "use_ages": a.get("use_ages", False),
                          "ways": a.get("ways", 16),
                          "num_blocks": a.get("num_blocks", NUM_BLOCKS), "sets": a.get("s_max", 1),
                          "n_set_ids": a.get("n_set_ids", 0), "d_set": a.get("d_set", 16),
                          "use_global": a.get("use_global", True),
                          "counter_period": a.get("counter_period", 0),
                          "counter_input": a.get("counter_input", 0), "psel_mid": a.get("psel_mid", 0),
                          "side_dim": a.get("side_dim", 0), "bypass": a.get("bypass", False)})
    m.load_state_dict(ck["model"])
    return m
