import numpy as np

from cpl.train_hindsight import length_buckets


def test_every_stream_once_and_limits_hold():
    rng = np.random.default_rng(0)
    lens = np.concatenate([rng.integers(20, 80, 500), rng.integers(500, 2500, 60)])
    batches = length_buckets(lens, bs=64, max_tokens=20000, rng=np.random.default_rng(1))
    seen = np.concatenate(batches)
    assert sorted(seen.tolist()) == list(range(len(lens)))
    for b in batches:
        assert len(b) <= 64
        assert len(b) == 1 or len(b) * lens[b].max() <= 20000


def test_batches_change_between_epochs_but_cover_the_same_streams():
    lens = np.full(300, 50)
    rng = np.random.default_rng(3)
    a = length_buckets(lens, 32, 10 ** 9, rng)
    b = length_buckets(lens, 32, 10 ** 9, rng)
    assert sorted(np.concatenate(a).tolist()) == sorted(np.concatenate(b).tolist())
    assert any((x != y).any() for x, y in zip(a, b) if len(x) == len(y))
