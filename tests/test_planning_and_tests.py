"""Planning diagnostics, hindsight optimum, and validity of the statistical tests."""
import numpy as np
import basanos as bs
from conftest import make


def test_hindsight_le_targeted_and_apriori_le_hindsight(medium):
    m, y = medium
    b, side = bs.replay_certificate(m, y)
    h = bs.hindsight_budget(m, y)
    ap = bs.apriori_budget(m)
    a = ap["if_gain_above"] if side == "lower" else ap["if_gain_not_above"]
    assert a <= h <= b


def test_concentration_bounds(medium):
    m, _ = medium
    c = bs.disagreement_concentration(m)
    assert 0 < c <= 0.5 + 1 / m.n_units


# Error = concluding the wrong direction. The truth sits just on one side of delta; level 0.05 two-sided,
# so wrong-direction conclusions must occur in at most alpha/2 of runs (plus Monte Carlo slack).
def test_weighted_test_wrong_direction_rate():
    m, y = make(300, 7, shift=0.4)
    for off, wrong in ((1e-6, 1), (-1e-6, -1)):
        _, _, side = bs.replay_weighted_test(m, y, delta=m.gain(y) + off, runs=1500, seed=3, cap_mult=30,
                                             return_side=True)
        assert np.mean(side == wrong) <= 0.025 + 0.012


def test_uniform_test_wrong_direction_rate():
    m, y = make(300, 8, shift=0.4)
    rng = np.random.default_rng(1)
    orders = np.array([rng.permutation(m.n_units) for _ in range(1500)])
    for off, wrong in ((1e-6, 1), (-1e-6, -1)):
        _, side = bs.uniform_test_budgets(m, y, orders, delta=m.gain(y) + off, return_side=True)
        assert np.mean(side == wrong) <= 0.025 + 0.012


def test_weighted_live_matches_contract(medium):
    m, y = medium
    wt = bs.WeightedTest(m, delta=0.0, seed=5)
    status = "unresolved"
    for _ in range(200 * m.n):
        i = wt.draw()
        status = wt.update(i, y[i])
        if status != "unresolved":
            break
    assert status in ("gain above delta", "gain not above delta")
    assert wt.n_checked <= m.n


def test_assay_difference_check(medium):
    m, y = medium
    y2 = y.copy(); y2[:7] = 1 - y2[:7]
    r = bs.assay_difference_check(m, y, y2)
    assert r["labels_changed"] == 7 and r["exposed"] == (r["fragility"] <= 7)
    assert np.isclose(r["gain_alt"], m.gain(y2))


def test_relabel_transforms():
    v = np.array([5.2, 5.3, 5.4])
    assert bs.relabel(v, 5.33, ">").tolist() == [0, 0, 1]
    assert bs.relabel(v, 5.33, ">", bs.multiplicative_shift(1.024)).tolist() == [0, 1, 1]
    assert bs.relabel(v, 6.3, ">=", bs.linear_conversion(1.0, 1.0)).tolist() == [0, 1, 1]
