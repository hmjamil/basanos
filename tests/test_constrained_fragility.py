import itertools
import numpy as np
from basanos import PairedBrier, fragility_count, constrained_fragility


def brute(a, b, y, A, delta=0.0):
    n = len(y); d = lambda yy: np.mean((a - yy) ** 2 - (b - yy) ** 2)
    g = d(y); idx = np.flatnonzero(A); best = np.inf; gains = []
    for k in range(len(idx) + 1):
        for F in itertools.combinations(idx, k):
            yy = y.copy(); yy[list(F)] = 1 - yy[list(F)]; gg = d(yy); gains.append(gg)
            if k < best and ((g > delta and gg <= delta) or (g <= delta and gg > delta)):
                best = k
    return min(gains), max(gains), best


def test_constrained_matches_brute_force():
    rng = np.random.default_rng(3)
    for _ in range(60):
        n = int(rng.integers(4, 11)); a = rng.random(n); b = np.clip(a + rng.normal(0, .2, n), 0, 1)
        y = (rng.random(n) < .4).astype(int); A = rng.random(n) < .6
        r = constrained_fragility(PairedBrier(a, b), y, A)
        L, U, k = brute(a, b, y, A)
        assert abs(r["L"] - L) < 1e-12 and abs(r["U"] - U) < 1e-12
        assert r["k"] == k


def test_all_admissible_equals_unconstrained():
    rng = np.random.default_rng(5)
    for _ in range(30):
        n = 40; a = rng.random(n); b = np.clip(a + rng.normal(0, .1, n), 0, 1); y = (rng.random(n) < .3).astype(int)
        m = PairedBrier(a, b)
        assert constrained_fragility(m, y, np.ones(n, bool))["k"] == fragility_count(m, y)
