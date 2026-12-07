"""Exactness of bounds, fragility, and prevalence restriction against brute-force enumeration."""
import itertools
import numpy as np
from scipy.optimize import linprog
import basanos as bs
from conftest import make


def test_bounds_bruteforce(small):
    m, y = small
    rng = np.random.default_rng(0)
    for _ in range(20):
        known = rng.random(m.n) < 0.4
        yk = np.where(known, y, np.nan)
        vals = []
        for comp in itertools.product([0, 1], repeat=int((~known).sum())):
            yy = y.copy(); yy[~known] = comp; vals.append(m.gain(yy))
        L, U = m.bounds(yk)
        assert abs(L - min(vals)) < 1e-12 and abs(U - max(vals)) < 1e-12


def test_trajectory_and_certificate_agree(small):
    m, y = small
    o = m.targeted_order(); L, U = m.trajectory(y, o)
    cert = m.certificate()
    assert np.allclose(cert.interval, (L[0], U[0]))
    for t, u in enumerate(o, start=1):
        recs = np.flatnonzero(m.unit == u)
        cert.reveal(m.unit_labels[u], y[recs])
        assert np.allclose(cert.interval, (L[t], U[t]))
    assert abs(L[-1] - m.gain(y)) < 1e-12 and abs(U[-1] - m.gain(y)) < 1e-12


def test_linear_program(medium):
    m, y = medium
    o = m.targeted_order(); L, U = m.trajectory(y, o)
    for t in (0, 50, 200, 399):
        rev = np.isin(m.unit, o[:t]); w = m.alpha * m.s; const = float((m.alpha * m.c).sum())
        bnd = list(zip(np.where(rev, y, 0), np.where(rev, y, 1)))
        opts = dict(presolve=False, primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10)
        lo = linprog(w, bounds=bnd, method='highs-ds', options=opts).fun + const
        hi = -linprog(-w, bounds=bnd, method='highs-ds', options=opts).fun + const
        assert abs(lo - L[t]) < 1e-12 and abs(hi - U[t]) < 1e-12


def test_fragility_bruteforce():
    for seed in range(6):
        m, y = make(10, seed + 10, shift=0.6)
        k = bs.fragility_count(m, y)
        g = m.gain(y)
        best = np.inf
        for r in range(1, 11):
            for flips in itertools.combinations(range(10), r):
                yy = y.copy(); yy[list(flips)] = 1 - yy[list(flips)]
                g2 = m.gain(yy)
                if (g > bs.EPS and g2 <= bs.EPS) or (g <= -bs.EPS and g2 > -bs.EPS):
                    best = r; break
            if best < np.inf:
                break
        assert k == best


def test_error_widened_bruteforce(small):
    m, y = small
    rev = np.array([1, 1, 1, 1, 1, 0, 0, 1, 0], bool)
    for k in (0, 1, 2):
        L, U = bs.error_widened_bounds(m, y, rev, k)
        vals = []
        idx = np.flatnonzero(rev)
        for r in range(k + 1):
            for fl in itertools.combinations(idx, r):
                for comp in itertools.product([0, 1], repeat=int((~rev).sum())):
                    yy = y.copy(); yy[list(fl)] = 1 - yy[list(fl)]; yy[~rev] = comp; vals.append(m.gain(yy))
        assert abs(L - min(vals)) < 1e-12 and abs(U - max(vals)) < 1e-12


def test_prevalence_bruteforce():
    m, y = make(10, 3)
    yk = y.astype(float); yk[4:] = np.nan
    L, U = bs.prevalence_restricted_bounds(m, yk, 3, 5)
    vals = []
    for comp in itertools.product([0, 1], repeat=6):
        yy = y.copy(); yy[4:] = comp
        if 3 <= yy.sum() <= 5:
            vals.append(m.gain(yy))
    assert abs(L - min(vals)) < 1e-12 and abs(U - max(vals)) < 1e-12
