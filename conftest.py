import numpy as np
import pytest
import basanos as bs


def make(n, seed, shift=0.3, groups=None):
    """Synthetic test fixture (not data): logistic predictions and outcomes."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(1.3 * z - 1.5)))).astype(int)
    a = 1 / (1 + np.exp(-(0.9 * z - 1.5)))
    b = np.clip(1 / (1 + np.exp(-((0.9 + shift) * z - 1.5))), 1e-4, 1 - 1e-4)
    return bs.PairedBrier(a, b, groups=groups), y


@pytest.fixture
def small():
    return make(9, 1, groups=np.array([0, 0, 1, 2, 2, 2, 3, 4, 5]))


@pytest.fixture
def medium():
    return make(400, 2)
