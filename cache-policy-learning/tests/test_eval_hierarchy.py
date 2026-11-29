"""Tests for the L1 -> L2 chaining and scoring in cpl.eval_hierarchy."""
import numpy as np

from cpl.eval_hierarchy import chain, level_scores, score


def _oracle(truth_by_stream, level):
    """A predictor that knows the answer: L1 -> 'served by L1'; L2 -> 'L2 given an L1 miss'.
    It looks the answer up by the accesses it is shown, so it also checks that chain()
    hands L2 exactly the accesses the L1 predictor called misses."""
    def f(seqs):
        out = []
        for i, s in enumerate(seqs):
            acc, tier = truth_by_stream[i]
            if level == 1:
                assert np.array_equal(s, acc)
                out.append(tier == 0)
            else:
                miss = tier != 0
                assert np.array_equal(s, acc[miss])
                out.append(tier[miss] == 1)
        return out
    return f


def test_chain_with_oracles_is_perfect():
    acc = [np.array([0, 1, 0, 2, 1]), np.array([3, 3])]
    tier = [np.array([2, 2, 0, 2, 1]), np.array([2, 0])]
    truth = list(zip(acc, tier))
    pred, l1_hit = chain(_oracle(truth, 1), _oracle(truth, 2), acc)
    assert all(np.array_equal(p, t) for p, t in zip(pred, tier))
    r = score(pred, tier, np.array([8, 8]))
    assert r["acc_3way"] == r["acc_fast_slow"] == r["exact_stream_3way"] == 1.0
    s = level_scores(_oracle(truth, 1), _oracle(truth, 2), acc, tier)
    assert s["l1"]["acc"] == s["l2_on_true_misses"]["acc"] == 1.0


def test_chain_l1_mistake_propagates():
    """An L1 model that wrongly predicts an L1 hit hides that access from L2."""
    acc = [np.array([0, 1, 0])]
    tier = [np.array([2, 2, 1])]                       # t=2 truly an L2 hit
    l1 = lambda seqs: [np.array([False, False, True])]  # wrong at t=2
    seen = []
    def l2(seqs):
        seen.append([list(s) for s in seqs])
        return [np.zeros(len(s), bool) for s in seqs]
    pred, _ = chain(l1, l2, acc)
    assert seen == [[[0, 1]]]                          # L2 never saw t=2
    assert list(pred[0]) == [2, 2, 0]
    r = score(pred, tier, np.array([8]))
    assert abs(r["acc_3way"] - 2 / 3) < 1e-9
    assert r["acc_fast_slow"] == 1.0                   # L1 vs L2 confusion is still 'fast'
    assert r["exact_stream_3way"] == 0.0
