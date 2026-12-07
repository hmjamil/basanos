"""The package reproduces the engine used in the registered analysis (tests/fixtures/registered_engine.py)."""
import numpy as np
import basanos as bs
from conftest import make
from fixtures import registered_engine as E


def _pair(n, seed, shift):
    m, y = make(n, seed, shift)
    cl = E.Claim(m.a, m.b, y, np.arange(n), np.arange(n))
    return m, y, cl


def test_budgets_and_fragility_match():
    for seed, shift in ((1, 0.3), (2, 0.05), (3, -0.2)):
        m, y, cl = _pair(500, seed, shift)
        o = m.targeted_order()
        assert np.array_equal(o, E.order_disagreement(cl))
        for dl in (0.0, 0.005, 0.01):
            assert bs.replay_certificate(m, y, o, dl) == E.first_budget(*cl.trajectory(o), dl)
            assert bs.hindsight_budget(m, y, dl) == E.hindsight_min([cl], dl)
        side = 'lower' if cl.gain > 0 else 'upper'
        k_e = E.fragility(cl, np.arange(cl.G), cl.G, 0.0, side)
        assert bs.fragility_count(m, y) == (np.inf if k_e is None else k_e)


def test_random_orders_and_uniform_test_match():
    m, y, cl = _pair(300, 4, 0.3)
    orders = E.random_orders(cl.G, 200, 11)
    a = bs.replay_certificate_many(m, y, orders, 0.0)
    b = E.det_random_budgets(cl, orders, 0.0)
    assert np.array_equal(np.nan_to_num(a, nan=-1), np.nan_to_num(b, nan=-1))
    u = bs.uniform_test_budgets(m, y, orders, 0.0)
    v = E.cs_budgets(cl, orders, 0.0, 0.05, ('lower', 'upper'), True)
    assert np.array_equal(np.nan_to_num(u, nan=-1), np.nan_to_num(v, nan=-1))


def test_prevalence_matches():
    m, y, cl = _pair(200, 5, 0.3)
    o = m.targeted_order()
    Lc, Uc, _ = E.cardinality_trajectory(cl, o, 20, 60)
    for t in (0, 30, 120):
        yk = np.full(m.n, np.nan); yk[o[:t]] = y[o[:t]]
        L, U = bs.prevalence_restricted_bounds(m, yk, 20, 60)
        assert np.isclose(L, Lc[t]) and np.isclose(U, Uc[t])
