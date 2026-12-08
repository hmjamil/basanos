"""Shared generator for the SIMULATED comparisons (simulated data, not NHANES)."""
import numpy as np


def random_orders(G, R, seed):
    rng = np.random.default_rng(seed)
    return np.array([rng.permutation(G) for _ in range(R)])


def simulate(rng):
    """One simulated frozen-model comparison: baseline uses one predictor, augmented adds a second."""
    n = int(rng.choice([400, 1000, 2500])); prev = float(rng.choice([0.05, 0.15, 0.30]))
    shape = rng.choice(['normal', 't3', 'sparse']); z1 = rng.normal(size=n)
    if shape == 'normal':
        z2 = rng.normal(size=n)
    elif shape == 't3':
        z2 = rng.standard_t(3, size=n) / np.sqrt(3)
    else:                                                    # informative for a tenth of participants only
        z2 = np.where(rng.random(n) < 0.1, rng.normal(0, 3, n), 0.0)
    g_true = rng.uniform(0, 1.0); g_fit = g_true * rng.uniform(0.3, 1.5) + rng.normal(0, 0.15)
    lo = np.log(prev / (1 - prev))
    y = (rng.random(n) < 1 / (1 + np.exp(-(lo + z1 + g_true * z2)))).astype(int)
    a = 1 / (1 + np.exp(-(lo + 0.95 * z1))); b = 1 / (1 + np.exp(-(lo + 0.95 * z1 + g_fit * z2)))
    return dict(n=n, prev=prev, shape=shape, g_true=g_true, g_fit=g_fit), a, b, y


def conc50(w, share=0.5):
    s = np.sort(w)[::-1]; c = np.cumsum(s) / s.sum()
    return (np.searchsorted(c, share) + 1) / len(w)
