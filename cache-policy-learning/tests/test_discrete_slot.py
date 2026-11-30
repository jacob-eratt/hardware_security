"""Discrete-state slot model (cpl.model.discrete_slot): states are exactly discrete, residency
is exact, gradients flow through the straight-through path, checkpoints round-trip, and the GRU
model is unchanged by the shared builder."""
from pathlib import Path

import torch

from cpl.model.discrete_slot import DiscreteSlotCacheModel
from cpl.model.slot_cache import SlotCacheModel, build_slot_model, slot_from_ckpt

RUNS = Path(__file__).resolve().parents[1] / "runs"


def _stream(B=3, T=60, n_lines=20, W=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, n_lines, (B, T), generator=g)


def test_states_are_one_of_k_and_residency_exact():
    torch.manual_seed(0)
    m = DiscreteSlotCacheModel(num_blocks=64, ways=16, k_states=5).eval()
    A = _stream()
    logits, cont, st = m(A, return_contents=True, return_states=True)
    assert st.min() >= 0 and st.max() < 5 and st.dtype == torch.long
    # hit <=> the line was resident before the access (contents after the previous step)
    prev = torch.cat([torch.full_like(cont[:, :1], -1), cont[:, :-1]], 1)
    hit = (prev == A[..., None]).any(-1)
    assert torch.equal(logits > 0, hit)


def test_int8_inputs_accepted():
    m = DiscreteSlotCacheModel(num_blocks=64, ways=16, k_states=4).eval()
    A = _stream()
    assert torch.equal(m(A), m(A.to(torch.int8)))


def test_straight_through_gradients_reach_every_part():
    torch.manual_seed(0)
    m = DiscreteSlotCacheModel(num_blocks=64, ways=16, k_states=4).train()
    A = _stream(T=80)
    losses = []

    def chooser(t, ls, score):                     # a fixed target victim: way 0
        B, W = score.shape
        empty = ls == 64
        v = torch.zeros(B, W)
        full = ~empty.any(-1)
        v[torch.arange(B), torch.where(full, torch.zeros(B, dtype=torch.long), empty.float().argmax(-1))] = 1
        if full.any():
            losses.append(torch.nn.functional.cross_entropy(score[full], torch.zeros(int(full.sum()), dtype=torch.long)))
        hit = (ls == A[:, t][:, None]).any(-1).float()
        return v, hit

    m(A, chooser=chooser)
    torch.stack(losses).sum().backward()
    for name in ("scorer.0.weight", "trans.0.weight", "mix", "mix_e", "z0", "way_pos"):
        p = dict(m.named_parameters())[name]
        assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_checkpoint_round_trip_and_builder():
    torch.manual_seed(1)
    cfg = {"discrete_k": 6, "mix_ch": 3, "num_blocks": 64, "ways": 16, "use_global": False}
    m = build_slot_model(cfg).eval()
    assert isinstance(m, DiscreteSlotCacheModel) and m.K == 6
    args = {"d_way": 32, "d_glob": 32, "use_ages": False, "ways": 16, "num_blocks": 64, "s_max": 1,
            "use_global": False, "discrete_k": 6, "mix_ch": 3, "d_hid": 96, "d_mlp": 96, "tau": 1.0}
    m2 = slot_from_ckpt({"model": m.state_dict(), "args": args}).eval()
    A = _stream(seed=3)
    assert torch.equal(m(A), m2(A))


def test_gru_checkpoints_still_load():
    found = 0
    for ck in ("hw_probe_H2_victims", "hw_probe_H_victims", "hw_celeron_mix_l2_c2"):
        p = RUNS / ck / "best.pt"
        if p.exists():
            m = slot_from_ckpt(torch.load(p, map_location="cpu", weights_only=False))
            assert isinstance(m, SlotCacheModel)
            found += 1
    assert found or not RUNS.exists()
