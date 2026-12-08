"""Verification budgets, planning diagnostics, and the hindsight optimum."""
from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .core import EPS, PairedBrier

__all__ = ["first_resolution", "replay_certificate", "replay_certificate_many", "hindsight_budget",
           "apriori_budget", "disagreement_concentration"]


def first_resolution(L, U, delta=0.0, sides=("lower", "upper"), eps=EPS):
    """First index at which a bound trajectory settles the claim; returns (budget, side) or (None, None)."""
    best = (None, None)
    if "lower" in sides:
        i = np.flatnonzero(np.asarray(L) > delta + eps)
        if i.size:
            best = (int(i[0]), "lower")
    if "upper" in sides:
        i = np.flatnonzero(np.asarray(U) <= delta - eps)
        if i.size and (best[0] is None or i[0] < best[0]):
            best = (int(i[0]), "upper")
    return best


def replay_certificate(model: PairedBrier, y, order=None, delta=0.0, sides=("lower", "upper")):
    """Units checked before the certificate settles, replaying known outcomes (default: targeted order)."""
    order = model.targeted_order() if order is None else order
    return first_resolution(*model.trajectory(y, order), delta, sides)


def replay_certificate_many(model: PairedBrier, y, orders, delta=0.0, eps=EPS):
    """Vectorized replay for many orders (rows); np.nan where never settled."""
    y = model._check_y(y)
    d = model.alpha * (model.c + model.s * y)
    rise = np.bincount(model.unit, d - model.alpha * model.lo, model.n_units)
    fall = np.bincount(model.unit, model.alpha * model.hi - d, model.n_units)
    orders = np.asarray(orders, int)
    L = model.L0 + np.cumsum(rise[orders], axis=1)
    U = model.U0 - np.cumsum(fall[orders], axis=1)
    hit = (L > delta + eps) | (U <= delta - eps)
    out = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, np.nan).astype(float)
    if model.L0 > delta + eps or model.U0 <= delta - eps:
        out[:] = 0
    return out


def hindsight_budget(models, y, delta=0.0, cost=None, eps=EPS, tiny=1e-13):
    """Fewest units (or least cost) that settle every claim, given the realized outcomes (exact MILP).

    ``models`` is one PairedBrier or a list sharing the same units; returns None if a claim cannot settle.
    """
    models = [models] if isinstance(models, PairedBrier) else list(models)
    G = models[0].n_units
    cost = np.ones(G) if cost is None else np.asarray(cost, float)
    rows, lb = [], []
    for m in models:
        yy = m._check_y(y)
        d = m.alpha * (m.c + m.s * yy)
        g = float(d.sum())
        if g > delta + eps:
            rows.append(np.bincount(m.unit, d - m.alpha * m.lo, G)); need = delta + eps - m.L0
        elif g <= delta - eps:
            rows.append(np.bincount(m.unit, m.alpha * m.hi - d, G)); need = m.U0 - (delta - eps)
        else:
            return None
        if need < 0:
            rows.pop()
            continue
        lb.append(need + tiny)
    if not rows:
        return 0
    res = milp(c=cost, constraints=LinearConstraint(np.array(rows), np.array(lb), np.inf),
               integrality=np.ones(G), bounds=Bounds(0, 1))
    if not res.success:
        return None
    return int(round(res.fun)) if np.allclose(cost, 1) else float(res.fun)


def apriori_budget(model: PairedBrier, delta=0.0, eps=EPS):
    """Fewest units with which ANY order could settle the claim under the most favorable outcomes.

    Needs no outcomes; a lower bound on every budget, useful for planning.
    """
    cw = np.concatenate([[0.0], np.cumsum(np.sort(model.unit_width)[::-1])])
    lo = np.flatnonzero(cw > delta + eps - model.L0)
    up = np.flatnonzero(cw >= model.U0 - (delta - eps))
    return {"if_gain_above": int(lo[0]) if lo.size else None, "if_gain_not_above": int(up[0]) if up.size else None}


def disagreement_concentration(model: PairedBrier, share=0.5):
    """Fraction of units that carries ``share`` of the total disagreement (computed before any review).

    Small values mean disagreement is concentrated, so targeted review gains most over uniform review.
    """
    w = np.sort(model.unit_width)[::-1]
    if w.sum() == 0:
        return 0.0
    k = int(np.searchsorted(np.cumsum(w) / w.sum(), share) + 1)
    return k / model.n_units


def certificate_cost(model: PairedBrier, y, order=None, cost=None, delta=0.0, eps=EPS):
    """Certificate replayed along ``order`` (default: targeted) with per-unit costs.
    Returns (units checked, total cost, side) where side is 'lower' (gain above delta), 'upper' or None."""
    y = model._check_y(y)
    order = model.targeted_order() if order is None else np.asarray(order, int)
    cost = np.ones(model.n_units) if cost is None else np.asarray(cost, float)
    L, U = model.trajectory(y, order)
    b, side = first_resolution(L, U, delta, ("lower", "upper"), eps)
    if b is None:
        return None, float(cost[order].sum()), None
    return b, float(cost[order[:b]].sum()), side


def cost_aware_order(model: PairedBrier, cost):
    """Units in decreasing order of width per unit cost; ties by unit label."""
    return np.lexsort((model.unit_labels, -(model.unit_width / np.asarray(cost, float))))
