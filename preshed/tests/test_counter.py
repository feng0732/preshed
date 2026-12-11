from __future__ import division
import math
import random

import pytest

from preshed.counter import PreshCounter


def test_count():
    counter = PreshCounter()
    assert counter[12] == 0
    counter.inc(12, 1)
    assert counter[12] == 1
    counter.inc(14, 10)
    counter.inc(9, 10)
    counter.inc(12, 4)
    assert counter[12] == 5
    assert counter[14] == 10
    assert counter[9] == 10


def test_unsmooth_prob():
    counter = PreshCounter()
    assert counter.prob(12) == 0.0
    counter.inc(12, 1)
    assert counter.prob(12) == 1.0
    counter.inc(14, 10)
    assert counter.prob(14) == 10 / 11
    assert counter.prob(12) == 1.0 / 11

def test_smooth_prob():
    p = PreshCounter()
    # 1 10
    # 2 6
    # 3 4
    # 5 2
    # 8 1
    for i in range(10):
        p.inc(100-i, 1) # 10 items of freq 1
    for i in range(6):
        p.inc(90 - i, 2) # 6 items of freq 2
    for i in range(4):
        p.inc(80 - i, 3) # 4 items of freq 3
    for i in range(2):
        p.inc(70 - i, 5) # 2 items of freq 5
    for i in range(1):
        p.inc(60 - i, 8) # 1 item of freq 8

    n_tokens = (10 * 1) + (6 * 2) + (4 * 3) + (2 * 5) + (1 * 8)
    assert p.total == n_tokens

    assert p.prob(100) == 1.0 / p.total
    assert p.prob(200) == 0.0
    assert p.prob(60) == 8.0 / p.total

    p.smooth()
    s = p.smoother

    # With a gap right after r = 1 (no items seen 4 times), the switch to
    # the fitted log-linear estimate happens at the first bin, so every
    # observed count uses the Gale estimate, which stays below the raw count.
    assert s.cutoff == 1
    assert s(8) < 8.0
    # An unseen type has positive probability after smoothing.
    assert p.prob(1000) > 0

    # Smoothed counts stay finite and non-negative for every observed bin.
    for event, count in p:
        assert s(count) >= 0
        assert math.isfinite(s(count))

    # The unseen mass equals the singleton proportion N1 / N.
    n0 = s.count_count(0)
    unseen_mass = s(0) * n0 / s.total
    assert unseen_mass == pytest.approx(10.0 / n_tokens, rel=1e-9)

    # All smoothed probability mass adds up to 1: unseen plus observed.
    seen_mass = sum(s(count) for _, count in p) / s.total
    assert unseen_mass + seen_mass == pytest.approx(1.0, abs=1e-12)

    # The normalizer is the original number of tokens.
    assert s.total == pytest.approx(n_tokens)


def test_smooth_turing_estimate_dense_bins():
    # Consecutive frequency bins keep the empirical Turing estimate in use
    # for the low counts: r*(r) = (r + 1) * N_{r+1} / N_r, up to a common
    # renormalization factor shared by every observed bin.
    nr = {1: 200, 2: 120, 3: 80, 4: 50, 5: 33, 6: 22, 7: 15, 8: 10,
          9: 7, 10: 5, 12: 3, 15: 2, 20: 1}
    p = PreshCounter()
    key = 0
    for freq, n_types in nr.items():
        for _ in range(n_types):
            p.inc(key, freq)
            key += 1
    p.smooth()
    s = p.smoother
    assert s.cutoff > 2

    n_tokens = sum(freq * n for freq, n in nr.items())
    # Recover the common renormalization factor from the r = 1 Turing bin.
    scale = s(1) / (2.0 * nr[2] / nr[1])
    for r in range(1, s.cutoff):
        raw_turing = (r + 1) * nr[r + 1] / nr[r]
        assert s(r) == pytest.approx(scale * raw_turing, rel=1e-12)
    # Unseen mass is exactly the singleton proportion.
    unseen_mass = s(0) * s.count_count(0) / s.total
    assert unseen_mass == pytest.approx(nr[1] / n_tokens, rel=1e-9)
    assert s.total == pytest.approx(n_tokens)


def test_smooth_insertion_order_independent():
    def build(items):
        counter = PreshCounter()
        for key, freq in items:
            counter.inc(key, freq)
        counter.smooth()
        s = counter.smoother
        return (
            s.cutoff,
            s.count_count(0),
            s.total,
            tuple(sorted((freq, s(freq)) for _, freq in items)),
        )

    items = [(i, freq) for i, freq in enumerate(
        [1] * 10 + [2] * 6 + [3] * 4 + [5] * 2 + [8] + [13] * 3 + [21])]
    base = build(items)
    shuffled = items[:]
    random.Random(0).shuffle(shuffled)
    assert build(shuffled) == base
    assert build(list(reversed(items))) == base


def test_smooth_sparse_bins_finite():
    # Only counts 1, 2 and a very large count: large gaps in the bins.
    p = PreshCounter()
    for i in range(8):
        p.inc(i, 1)
    for i in range(8, 11):
        p.inc(i, 2)
    p.inc(999, 1000)
    p.smooth()
    s = p.smoother
    for r in (0, 1, 2, 3, 50, 999, 1000, 10000):
        assert math.isfinite(s(r))
        assert s(r) >= 0
    # N2 > N1 would make the linear N0 extrapolation non-positive.
    q = PreshCounter()
    for i in range(3):
        q.inc(i, 1)
    for i in range(3, 9):
        q.inc(i, 2)
    q.inc(42, 3)
    q.smooth()
    assert math.isfinite(q.smoother(0))
    assert q.smoother(0) > 0
    assert q.prob(123456) > 0


import os
def test_large_freqs():
    if 'TEST_FILE_LOC' in os.environ:
        loc = os.environ['TEST_FILE_LOC']
    else:
        return None
    counts = PreshCounter()
    for i, line in enumerate(open(loc)):
        line = line.strip()
        if not line:
            continue
        freq = int(line.split()[0])
        counts.inc(i+1, freq)
    oov = i+2
    assert counts.prob(oov) == 0.0
    assert counts.prob(1) < 0.1
    counts.smooth()
    assert counts.prob(oov) > 0
    assert counts.prob(oov) < counts.prob(i)


def test_iter_yields_negative_counts():
    counter = PreshCounter()
    counter.inc(5, 3)
    counter.inc(5, -10)
    counter.inc(6, 2)
    assert counter[5] == -7
    assert sorted(counter) == [(5, -7), (6, 2)]
