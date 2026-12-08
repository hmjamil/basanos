"""Fragility of a paired gain to errors in recorded outcomes, and relabeling under assay differences."""
from __future__ import annotations

import numpy as np

from .core import EPS, PairedBrier

__all__ = ["fragility_count", "error_widened_bounds", "relabel", "multiplicative_shift", "linear_conversion",
           "assay_difference_check", "prevalence_restricted_bounds", "constrained_fragility"]


def _flip_shifts(model, y, reviewed):
    y = model._check_y(y)
    r = np.asarray(reviewed, bool)
    return model.alpha[r] * model.s[r] * (1 - 2 * y[r])


def error_widened_bounds(model: PairedBrier, y, reviewed, k):
    """Bounds when up to ``k`` reviewed outcomes may be wrong; unreviewed outcomes are unrestricted."""
    y = model._check_y(y)
    r = np.asarray(reviewed, bool)
    L, U = model.bounds(np.where(r, y, np.nan))
    v = _flip_shifts(model, y, r)
    return (L - np.sort(np.clip(-v, 0, None))[::-1][:k].sum(), U + np.sort(np.clip(v, 0, None))[::-1][:k].sum())


def fragility_count(model: PairedBrier, y, delta=0.0, reviewed=None, eps=EPS):
    """Fewest recorded-outcome errors that move the settled conclusion across ``delta``.

    With every outcome reviewed (default), this is the number of flipped labels that reverses the sign of the
    gain relative to ``delta``. Returns ``np.inf`` if no number of errors can, and 0 if the claim is not settled.
    """
    y = model._check_y(y)
    r = np.ones(model.n, bool) if reviewed is None else np.asarray(reviewed, bool)
    L, U = model.bounds(np.where(r, y, np.nan))
    v = _flip_shifts(model, y, r)
    if L > delta + eps:
        sh = np.cumsum(np.sort(np.clip(-v, 0, None))[::-1]); i = np.flatnonzero(L - sh <= delta + eps)
    elif U <= delta - eps:
        sh = np.cumsum(np.sort(np.clip(v, 0, None))[::-1]); i = np.flatnonzero(U + sh > delta - eps)
    else:
        return 0
    return int(i[0]) + 1 if i.size else np.inf


def multiplicative_shift(factor):
    """Transform for a documented mean relative difference, e.g. ``multiplicative_shift(1.023)``."""
    return lambda v: np.asarray(v, float) * factor


def linear_conversion(intercept, slope):
    """Transform for a published conversion equation new = intercept + slope * old."""
    return lambda v: intercept + slope * np.asarray(v, float)


def relabel(values, threshold, op=">", transform=None):
    """Binary labels from measured values against a threshold, optionally after a transform."""
    v = np.asarray(values, float) if transform is None else transform(values)
    ops = {">": np.greater, ">=": np.greater_equal, "<": np.less, "<=": np.less_equal}
    return ops[op](v, threshold).astype(int)


def assay_difference_check(model: PairedBrier, y, y_alt, delta=0.0):
    """Compare the fragility count with the labels changed by a documented measurement difference.

    Returns m (labels changed), the gain under each labeling, whether the sign relative to ``delta`` changes,
    k* (fragility count), and ``exposed`` (k* <= m).
    """
    y = model._check_y(y); y_alt = model._check_y(y_alt)
    g, g2 = model.gain(y), model.gain(y_alt)
    k = fragility_count(model, y, delta)
    m = int((y != y_alt).sum())
    return {"labels_changed": m, "gain": g, "gain_alt": g2,
            "sign_change": bool(np.sign(g - delta) != np.sign(g2 - delta)), "fragility": k, "exposed": bool(k <= m)}


def prevalence_restricted_bounds(model: PairedBrier, y_known, k_lo, k_hi):
    """Exact bounds when the total number of positive outcomes lies in [k_lo, k_hi] (one record per unit).

    Returns (L, U), or (nan, nan) if the restriction contradicts the known outcomes.
    """
    y = np.asarray(y_known, float)
    H = np.isnan(y)
    r = int(np.nansum(y)); h = int(H.sum())
    lo, hi = max(0, k_lo - r), min(h, k_hi - r)
    if lo > hi:
        return np.nan, np.nan
    C = float((model.alpha * (model.c + model.s * np.where(H, 0, y)))[~H].sum() + (model.alpha * model.c)[H].sum())
    e = np.sort((model.alpha * model.s)[H])
    pre = np.concatenate([[0.0], np.cumsum(e)]); suf = np.concatenate([[0.0], np.cumsum(e[::-1])])
    ks = np.arange(lo, hi + 1)
    return C + float(pre[ks].min()), C + float(suf[ks].max())


def constrained_fragility(model: PairedBrier, y, admissible, delta=0.0, eps=EPS):
    """Fragility when only outcomes in an admissible set may be wrong (e.g. participants whose measured value lies
    within a documented assay difference of the threshold); every other recorded outcome is held fixed.

    Returns a dict with the exact bounds (L, U) on the gain over all relabelings of the admissible outcomes, the
    constrained fragility count k (fewest admissible flips that move the conclusion across ``delta``; ``np.inf`` if
    no relabeling of the admissible set can, 0 if the claim is not settled), the size of the admissible set, and
    the number of admissible outcomes whose flip moves the gain toward ``delta``.
    With every outcome admissible, k equals :func:`fragility_count`.
    """
    y = model._check_y(y)
    A = np.asarray(admissible, bool)
    if A.shape != y.shape:
        raise ValueError("admissible must have one entry per record")
    g = float(model.gain(y))
    v = _flip_shifts(model, y, A)
    dec = np.sort(np.clip(-v, 0, None))[::-1]; inc = np.sort(np.clip(v, 0, None))[::-1]
    L, U = g - float(dec.sum()), g + float(inc.sum())
    if g > delta + eps:
        sh = np.cumsum(dec); i = np.flatnonzero(g - sh <= delta + eps); toward = int((dec > 0).sum())
    elif g <= delta - eps:
        sh = np.cumsum(inc); i = np.flatnonzero(g + sh > delta - eps); toward = int((inc > 0).sum())
    else:
        return {"L": L, "U": U, "k": 0, "n_admissible": int(A.sum()), "n_toward": 0}
    k = int(i[0]) + 1 if i.size else np.inf
    return {"L": L, "U": U, "k": k, "n_admissible": int(A.sum()), "n_toward": toward}
