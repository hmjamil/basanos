"""Paired Brier comparisons of two frozen prediction rules on a fixed cohort.

For participant i with baseline probability a_i, augmented probability b_i and binary outcome y,
the contribution to the gain is

    d_i(y) = (a_i - y)^2 - (b_i - y)^2 = c_i + s_i * y,   c_i = a_i^2 - b_i^2,   s_i = 2 (b_i - a_i),

and the gain is Delta = sum_i alpha_i d_i(y_i) (alpha_i = 1/n by default). A positive gain favors the
augmented rule. Outcomes are checked one *review unit* at a time; a unit is a participant by default or
a group of records (for example, a document or family) when ``groups`` is given.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-10

__all__ = ["PairedBrier", "Certificate", "EPS"]


class PairedBrier:
    """A paired Brier comparison between two frozen probability vectors.

    Parameters
    ----------
    p_base, p_aug : array-like of float in [0, 1]
        Frozen predicted probabilities of the baseline and augmented rules, one per record.
    groups : array-like, optional
        Review-unit label per record. Checking a unit reveals the outcomes of all its records.
        Defaults to one unit per record.
    weights : array-like, optional
        Nonnegative record weights alpha_i. Defaults to 1/n.
    """

    def __init__(self, p_base, p_aug, groups=None, weights=None):
        a = np.asarray(p_base, float)
        b = np.asarray(p_aug, float)
        if a.shape != b.shape or a.ndim != 1:
            raise ValueError("p_base and p_aug must be one-dimensional arrays of equal length")
        if np.any((a < 0) | (a > 1) | (b < 0) | (b > 1)):
            raise ValueError("probabilities must lie in [0, 1]")
        n = len(a)
        self.a, self.b, self.n = a, b, n
        self.alpha = np.full(n, 1.0 / n) if weights is None else np.asarray(weights, float)
        if self.alpha.shape != a.shape or np.any(self.alpha < 0):
            raise ValueError("weights must be nonnegative and match the probabilities")
        self.c = a ** 2 - b ** 2
        self.s = 2.0 * (b - a)
        self.lo = self.c + np.minimum(0.0, self.s)
        self.hi = self.c + np.maximum(0.0, self.s)
        if groups is None:
            self.unit_labels = np.arange(n)
            self.unit = np.arange(n)
        else:
            self.unit_labels, self.unit = np.unique(np.asarray(groups), return_inverse=True)
        self.n_units = len(self.unit_labels)
        self.unit_size = np.bincount(self.unit, minlength=self.n_units)
        self.L0 = float((self.alpha * self.lo).sum())
        self.U0 = float((self.alpha * self.hi).sum())
        self.unit_width = np.bincount(self.unit, self.alpha * (self.hi - self.lo), self.n_units)

    # ------------------------------------------------------------------ evaluation
    def contributions(self, y):
        """Per-record contributions alpha_i * d_i(y_i)."""
        y = self._check_y(y)
        return self.alpha * (self.c + self.s * y)

    def gain(self, y):
        """Paired Brier gain for a complete outcome vector."""
        return float(self.contributions(y).sum())

    def brier(self, y):
        """Weighted Brier scores (baseline, augmented)."""
        y = self._check_y(y)
        return float((self.alpha * (self.a - y) ** 2).sum()), float((self.alpha * (self.b - y) ** 2).sum())

    def bounds(self, y_known):
        """Exact range of the gain over every completion of the unknown outcomes.

        ``y_known`` has one entry per record: 0 or 1 if checked, ``np.nan`` if not.
        """
        y = np.asarray(y_known, float)
        if y.shape != self.a.shape:
            raise ValueError("y_known must have one entry per record")
        known = ~np.isnan(y)
        if np.any((y[known] != 0) & (y[known] != 1)):
            raise ValueError("known outcomes must be 0 or 1")
        d = self.c + self.s * np.where(known, y, 0.0)
        L = np.where(known, d, self.lo)
        U = np.where(known, d, self.hi)
        return float((self.alpha * L).sum()), float((self.alpha * U).sum())

    def trajectory(self, y, order):
        """Bounds after checking units in ``order`` (prefixes 0..len(order)); uses outcomes ``y``."""
        y = self._check_y(y)
        order = np.asarray(order, int)
        d = self.alpha * (self.c + self.s * y)
        rise = np.bincount(self.unit, d - self.alpha * self.lo, self.n_units)[order]
        fall = np.bincount(self.unit, self.alpha * self.hi - d, self.n_units)[order]
        L = self.L0 + np.concatenate([[0.0], np.cumsum(rise)])
        U = self.U0 - np.concatenate([[0.0], np.cumsum(fall)])
        return L, U

    # ------------------------------------------------------------------ orders
    def targeted_order(self, tiebreak=None):
        """Units in decreasing order of disagreement (width); ties by ascending ``tiebreak`` (default: unit label)."""
        key = self.unit_labels if tiebreak is None else np.asarray(tiebreak)
        return np.lexsort((key, -self.unit_width))

    def certificate(self):
        """A sequential certificate object for live use."""
        return Certificate(self)

    def _check_y(self, y):
        y = np.asarray(y, float)
        if y.shape != self.a.shape or np.any((y != 0) & (y != 1)):
            raise ValueError("y must be a 0/1 vector with one entry per record")
        return y


class Certificate:
    """Sequential paired certificate. Reveal unit outcomes as they arrive and read the decision.

    The bounds are valid whatever the order in which units are checked, including orders chosen
    after seeing earlier outcomes.
    """

    def __init__(self, model: PairedBrier):
        self.m = model
        self.y = np.full(model.n, np.nan)
        self.checked_units = []

    def reveal(self, unit_label, outcomes):
        """Record the outcomes of every record in a unit (in record order within the unit)."""
        idx = np.flatnonzero(self.m.unit_labels == unit_label)
        if idx.size != 1:
            raise KeyError(f"unknown unit {unit_label!r}")
        recs = np.flatnonzero(self.m.unit == idx[0])
        out = np.atleast_1d(np.asarray(outcomes, float))
        if out.size != recs.size or np.any((out != 0) & (out != 1)):
            raise ValueError(f"unit {unit_label!r} needs {recs.size} outcomes of 0 or 1")
        self.y[recs] = out
        self.checked_units.append(unit_label)
        return self

    @property
    def interval(self):
        return self.m.bounds(self.y)

    def status(self, delta=0.0, eps=EPS):
        """'gain above delta', 'gain not above delta', or 'unresolved'."""
        L, U = self.interval
        if L > delta + eps:
            return "gain above delta"
        if U <= delta - eps:
            return "gain not above delta"
        return "unresolved"

    @property
    def n_checked(self):
        return len(self.checked_units)
