"""Slot cache model with a DISCRETE replacement state per way.

Same three units and interface as cpl.model.slot_cache.SlotCacheModel (set decoder, exact
residency, learned replacement), but the state of each way is one of K values (a one-hot
vector) instead of a continuous GRU vector. Real replacement hardware keeps a few bits per
way (ages, tree bits, RRPVs), so a model of that form can be EXACT rather than nearly right,
and its learned rule can be read out as a table of states and transitions.

Per access, for every way of the accessed set:
  score   = scorer(context)                      victim = argmax score over full ways
  z_next  = one_hot(argmax transition(context + access event))

context of way i (nothing here assumes a policy):
  * own state z_i, own way identity (learned vector), empty flag
  * the set's state counts (how many ways hold each state)
  * mixed states: sum_j M[c, i, j] z_j for C learned way-by-way matrices M. They can learn
    "ways to my left", "my pair in the tree" or anything else; nothing is built in.
  * optional exact line ages (recency / insertion ranks), as in SlotCacheModel
  * optional global state g (continuous GRU; for caches whose sets share state)
access event (transition only): hit here, filled here, the used way's identity and state,
and the mixed event sum_j M_e[c, i, j] e_j (where the used way sits relative to way i).

Transition = a finite-state machine: from the context WITHOUT the way's own state, a network
outputs a K x K row-stochastic table T (row a = where state a goes), and the next state is
row z_i of T. This bilinear form (second-order RNN, as used to learn automata) lets gradients
pass back through T itself: a table near "stay" carries them across hundreds of steps, where
a plain MLP(state) -> state step loses them within a few. T starts near the identity.

Training, soft to hard (``alpha`` and ``tau`` are set per epoch by the trainer):
  * soft (alpha = 0): each way holds a probability distribution over its K states (a
    probabilistic automaton); fully differentiable, so it learns quickly;
  * tau falls epoch by epoch, sharpening the distributions toward one-hot;
  * the forward value blends soft and hard, p + alpha * (one_hot(argmax p) - p), with alpha
    ramping 0 -> 1, so the machine moves gradually from soft to exact;
  * hard (alpha = 1, straight-through): the forward pass is exactly discrete, gradients flow
    through the soft tables. The final epochs run hard, so the trained model is an exact machine.
Evaluation (model.eval()) is always hard. K is an upper bound, not an assumption: unused
states simply stay unused.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from cpl.model.hit_gru import NUM_BLOCKS

LOGIT = 13.8   # |logit| for a certain hit/miss (P = 1 - 1e-6)


def _mlp(d_in: int, d_hid: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, d_hid), nn.ReLU(), nn.Linear(d_hid, d_hid), nn.ReLU(),
                         nn.Linear(d_hid, d_out))


class DiscreteSlotCacheModel(nn.Module):
    def __init__(self, num_blocks: int = NUM_BLOCKS, ways: int = 16, sets: int = 1, k_states: int = 8,
                 mix_ch: int = 4, d_hid: int = 96, d_mlp: int = 96, d_pos: int = 8,
                 use_ages: bool = False, use_global: bool = False, d_glob: int = 16,
                 n_set_ids: int = 0, d_set: int = 16, tau: float = 1.0) -> None:
        super().__init__()
        self.N, self.W, self.S, self.K, self.C = num_blocks, ways, sets, k_states, mix_ch
        self.use_ages, self.use_global, self.tau = use_ages, use_global, tau
        self.alpha = 1.0                     # training forward: 1 = hard straight-through, 0 = soft
        W, K, C = ways, k_states, mix_ch
        d_age = 2 + 2 * W if use_ages else 0
        d_e = d_set if n_set_ids else 0
        self.d_glob, self.d_e = (d_glob if use_global else 0), d_e
        self.way_pos = nn.Parameter(torch.randn(W, d_pos) * 0.5)          # way identity
        self.z0 = nn.Parameter(torch.randn(W, K) * 0.1)                   # initial-state logits
        self.mix = nn.Parameter(torch.randn(C, W, W) * 0.3)               # way-to-way, states
        self.mix_e = nn.Parameter(torch.randn(C, W, W) * 0.3)             # way-to-way, event
        d_ctx = K + C * K + K + d_pos + 1 + d_age + self.d_glob + d_e
        self.scorer = _mlp(d_ctx, d_mlp, 1)
        # transition table from the context without the own state (d_ctx - K) + the access event
        self.trans = _mlp(d_ctx - K + 2 + C + d_pos + K, d_hid, K * K)
        self.keep = nn.Parameter(torch.tensor(3.0))                       # start near "stay"
        self.glob_cell = nn.GRUCell(K + 1 + d_e, d_glob) if use_global else None
        self.set_emb = nn.Embedding(n_set_ids, d_set) if n_set_ids else None

    def _hard(self, logits: torch.Tensor) -> torch.Tensor:
        """One-hot of argmax; in training the gradient is that of softmax(logits / tau)."""
        return self._hard_p(torch.softmax(logits / self.tau, -1))

    def _hard_p(self, p: torch.Tensor) -> torch.Tensor:
        """One-hot of argmax of probabilities p; in training the gradient is that of p."""
        hard = F.one_hot(p.argmax(-1), self.K).float()
        if not self.training:
            return hard
        return p + self.alpha * (hard - p.detach())     # value blends soft/hard, gradient = dp

    def tables(self, tin: torch.Tensor) -> torch.Tensor:
        """Row-stochastic transition tables [.., K, K] from the transition input."""
        K = self.K
        lg = self.trans(tin).view(*tin.shape[:-1], K, K) + self.keep * torch.eye(K, device=tin.device)
        return torch.softmax(lg / self.tau, -1)

    def forward(self, accesses: torch.Tensor, sets: torch.Tensor | None = None,
                set_ids: torch.Tensor | None = None, chooser=None, return_contents: bool = False,
                return_states: bool = False):
        """Same contract as SlotCacheModel.forward. With ``return_states`` also returns the
        state index of every way of the accessed set BEFORE each access, [B, T, W] (for rule
        extraction)."""
        accesses = accesses.long()
        sets = None if sets is None else sets.long()
        set_ids = None if set_ids is None else set_ids.long()
        B, T = accesses.shape
        dev = accesses.device
        N, W, S, K = self.N, self.W, self.S, self.K
        ar = torch.arange(B, device=dev)
        idx = torch.arange(W, device=dev).float()
        if sets is None:
            sets = torch.zeros_like(accesses)
        if self.set_emb is not None and set_ids is None:
            raise ValueError("this model has a set identity input; pass set_ids")
        lines = torch.full((B, S, W), N, dtype=torch.long, device=dev)          # N = empty
        z = self._hard(self.z0)[None, None].expand(B, S, W, K).contiguous()  # [B,S,W,K]
        pos = self.way_pos[None].expand(B, -1, -1)
        g = torch.zeros(B, self.d_glob, device=dev)
        last_use = torch.full((B, S, W), -1.0, device=dev)
        ins_time = torch.full((B, S, W), -1.0, device=dev)
        out, contents, states = [], [], []
        for t in range(T):
            b = accesses[:, t]
            valid = b != N
            s = sets[:, t]
            ls, zs = lines[ar, s], z[ar, s]                                   # [B,W], [B,W,K]
            if return_states:
                states.append(zs.argmax(-1))
            ex = [] if self.set_emb is None else [self.set_emb(set_ids[:, t])]
            exw = [e[:, None].expand(-1, W, -1) for e in ex]
            here = ls == b[:, None]
            hit = here.any(-1).float()
            out.append((2 * hit - 1) * LOGIT)

            empty = (ls == N).float()
            counts = zs.sum(1, keepdim=True).expand(-1, W, -1) / W               # [B,W,K]
            mixed = torch.einsum("cij,bjk->bick", self.mix, zs).reshape(B, W, -1)  # [B,W,C*K]
            extra = []
            if self.use_ages:
                lu, it = last_use[ar, s], ins_time[ar, s]
                rec = (lu[:, None, :] > lu[:, :, None]).sum(-1).float() / (W - 1)
                ins = (it[:, None, :] > it[:, :, None]).sum(-1).float() / (W - 1)
                extra = [rec[..., None], ins[..., None],
                         rec[:, None, :].expand(-1, W, -1), ins[:, None, :].expand(-1, W, -1)]
            gx = [g[:, None].expand(-1, W, -1)] if self.use_global else []
            rest = [mixed, counts, pos, empty[..., None]] + extra + gx + exw     # context without own state
            ctx = torch.cat([zs] + rest, -1)
            score = self.scorer(ctx).squeeze(-1)
            if chooser is not None:
                v, hit = chooser(t, ls, score)
            else:
                lowest_empty = torch.where(empty > 0, -idx, torch.full_like(empty, -1e9))
                pick = torch.where(empty.any(-1, keepdim=True), lowest_empty, score).argmax(-1)
                v = F.one_hot(pick, W).float()                                   # fill-order naming
            hit = hit * valid.float()
            e_hit = here.float() * hit[:, None]
            e_fill = v * ((1 - hit) * valid.float())[:, None]
            ev = e_hit + e_fill                                                  # the used way, one-hot

            ls_new = torch.where(e_fill > 0, b[:, None].expand(-1, W), ls)
            used_pos = torch.einsum("bw,bwd->bd", ev, pos)[:, None].expand(-1, W, -1)
            used_z = torch.einsum("bw,bwk->bk", ev, zs)[:, None].expand(-1, W, -1)
            mixed_e = torch.einsum("cij,bj->bic", self.mix_e, ev)                # [B,W,C]
            tin = torch.cat(rest + [e_hit[..., None], e_fill[..., None], mixed_e, used_pos, used_z], -1)
            zs_new = self._hard_p(torch.einsum("bwk,bwkl->bwl", zs, self.tables(tin)))   # row z_i of T
            if self.use_global:
                g_new = self.glob_cell(torch.cat([zs_new.mean(1), hit[:, None]] + ex, -1), g)
            else:
                g_new = g

            m = F.one_hot(s, S).bool() & valid[:, None]                          # write only set s
            lines = torch.where(m[..., None], ls_new[:, None], lines)
            z = torch.where(m[..., None, None], zs_new[:, None], z)
            if self.use_ages:
                tt = torch.full_like(hit, float(t))
                lu_new = torch.where(ev > 0, tt[:, None], last_use[ar, s])
                it_new = torch.where(e_fill > 0, tt[:, None], ins_time[ar, s])
                last_use = torch.where(m[..., None], lu_new[:, None], last_use)
                ins_time = torch.where(m[..., None], it_new[:, None], ins_time)
            g = torch.where(valid[:, None], g_new, g)
            if return_contents:
                contents.append(torch.where(ls_new == N, torch.full_like(ls_new, -1), ls_new))
        res = [torch.stack(out, 1)]
        if return_contents:
            res.append(torch.stack(contents, 1))
        if return_states:
            res.append(torch.stack(states, 1))
        return res[0] if len(res) == 1 else tuple(res)
