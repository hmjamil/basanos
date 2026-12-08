"""Weighted test without replacement, sampling designs and costs (synthetic fixtures, not data)."""
import numpy as np
import basanos as bs
from conftest import make
from fixtures.posthoc_wor_weighted import wor_weighted_budgets


def test_reduces_to_round2_posthoc_test():
    for seed, shift in ((1, 0.3), (2, 0.05), (3, -0.2)):
        m, y = make(400, seed, shift)
        r = bs.weighted_wor_test(m, y, 0.0, 0.05, runs=200, seed=7)
        b, d = wor_weighted_budgets(m.unit_width, bs.unit_rise(m, y), 0.0 - m.L0, 0.05, 200, 7)
        assert np.array_equal(r["checks"], b) and np.array_equal(r["decision"], d)


def test_certificate_cost_matches_replay_with_equal_costs():
    for seed in range(4):
        m, y = make(300, seed, 0.2)
        b, cc, side = bs.certificate_cost(m, y)
        assert (b, side) == bs.replay_certificate(m, y) and cc == b


def _wrong_rate(design, alpha):
    wrong = tot = 0
    for seed in range(6):
        m, y = make(300, 100 + seed, 0.1 * (seed - 3))
        g = m.gain(y)
        rng = np.random.default_rng(seed)
        cost = rng.lognormal(0, 0.75, m.n_units)
        for truth, dl in ((1, g - 1e-7), (-1, g + 1e-7)):
            r = bs.weighted_wor_test(m, y, dl, alpha, runs=150, seed=seed, design=design,
                                     cost=cost if design == "cost_aware" else None)
            wrong += int((r["decision"] == -truth).sum()); tot += len(r["decision"])
    return wrong / tot


def test_wrong_direction_rate_within_bound():
    for design in ("disagreement", "predicted_variance", "cost_aware"):
        assert _wrong_rate(design, 0.05) <= 0.025 + 0.01, design


def test_census_and_decisions_consistent_with_exact_sign():
    m, y = make(500, 9, 0.4)
    r = bs.weighted_wor_test(m, y, 0.0, 0.05, runs=100, seed=3, census=0.05)
    assert (r["checks"] <= m.n_units).all()
    full = r["checks"] == m.n_units
    if full.any():
        assert (r["decision"][full] == (1 if m.gain(y) > 0 else -1)).all()
