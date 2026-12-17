"""Unit tests for paired statistical inference, multiplicity control, and MDE."""

from __future__ import annotations

import numpy as np

from src.stats import (
    holm_bonferroni,
    mcnemar_test,
    paired_bootstrap_diff,
    paired_mde_pp,
    wilson_interval,
)


def test_wilson_interval_bounds_at_extremes():
    lo0, hi0 = wilson_interval(0, 100)
    assert lo0 == 0.0
    assert 0.0 < hi0 < 0.05

    lo1, hi1 = wilson_interval(100, 100)
    assert 0.95 < lo1 < 1.0
    assert hi1 == 1.0


def test_mcnemar_exact_p_value_and_discordant_counts():
    cand = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0])
    base = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    b10, b01, p = mcnemar_test(cand, base)
    assert (b10, b01) == (8, 0)
    assert np.isclose(p, 2.0 * (0.5**8))


def test_paired_bootstrap_contains_point_estimate():
    rng = np.random.default_rng(7)
    base = rng.binomial(1, 0.70, size=200)
    cand = np.clip(base + rng.binomial(1, 0.15, size=200), 0, 1)
    pt, lo, hi = paired_bootstrap_diff(cand, base, n_boot=1000, seed=42)
    assert lo <= pt <= hi


def test_holm_bonferroni_monotonic_and_bounded():
    raw = [0.004, 0.03, 0.02, 0.40]
    adj = holm_bonferroni(raw)
    assert np.isclose(adj[0], 0.016)
    assert np.isclose(adj[2], 0.060)
    assert np.isclose(adj[1], 0.060)
    assert np.isclose(adj[3], 0.400)
    assert all(0.0 <= p <= 1.0 for p in adj)


def test_paired_mde_decreases_with_sample_size():
    mde_200 = paired_mde_pp(200, discordant_rate=0.20)
    mde_800 = paired_mde_pp(800, discordant_rate=0.20)
    assert np.isclose(mde_200 / mde_800, 2.0, atol=1e-6)
