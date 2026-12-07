"""Anytime-valid statistical tests for the sign of a paired gain.

* ``uniform_test_budgets``: without-replacement betting confidence sequence (Waudby-Smith & Ramdas, 2020)
  under uniform random review order, on residualized unit contributions. Valid only for random order.
* ``WeightedTest`` / ``replay_weighted_test``: draws participants with replacement with probability
  proportional to disagreement; the statistic Z = x_i / w_i in [0, 1] has mean (Delta - L0)/(U0 - L0),
  so an i.i.d. betting confidence sequence is valid. The budget is the number of distinct participants checked.

Both use predictable plug-in bets capped at ``c`` and are two-sided at level ``alpha`` (alpha/2 per side).
"""
from __future__ import annotations

import numpy as np

from .core import PairedBrier

__all__ = ["uniform_test_budgets", "WeightedTest", "replay_weighted_test"]


def _wor_stop(x, lo, hi, thr, alpha, orders, side, c=0.5):
    N = len(x)
    R = (hi - lo) if hi > lo else 1.0
    m = (thr - lo) / R
    Y = ((x - lo) / R)[orders]
    nR = Y.shape[0]
    K = np.ones(nR); stop = np.full(nR, np.nan); S = np.zeros(nR)
    mu = np.full(nR, 0.5); ss = np.full(nR, 0.25); logthr = np.log(1 / alpha); alive = np.ones(nR, bool)
    for t in range(1, N + 1):
        lam = np.minimum(np.sqrt(2 * logthr / ((ss / t) * t * np.log(t + 1))), c)
        mw = (N * m - S) / (N - t + 1)
        yt = Y[:, t - 1]
        if side == "lower":
            imp = mw < 0; f = 1 + lam * (yt - mw)
        else:
            imp = mw > 1; f = 1 - lam * (yt - mw)
        K = K * np.clip(f, 0, None)
        hit = alive & (imp | (K >= 1 / alpha))
        stop[hit] = t; alive &= ~hit
        S += yt; ss += (yt - mu) ** 2; mu = (0.5 + S) / (t + 1)
        if not alive.any():
            break
    return stop


def uniform_test_budgets(model: PairedBrier, y, orders, delta=0.0, alpha=0.05, return_side=False):
    """Units checked before the uniform-order test settles, for each row of ``orders`` (np.nan if never).

    With ``return_side=True`` also returns +1 (concluded gain above delta), -1 (not above), or 0 (unresolved).
    """
    y = model._check_y(y)
    G = model.n_units
    x = np.bincount(model.unit, model.alpha * (model.c + model.s * y - model.lo), G)
    thr = (delta - model.L0) / G
    lo_s = _wor_stop(x, 0.0, model.unit_width.max(), thr, alpha / 2, orders, "lower")
    up_s = _wor_stop(x, 0.0, model.unit_width.max(), thr, alpha / 2, orders, "upper")
    stop = np.fmin(lo_s, up_s)
    if not return_side:
        return stop
    side = np.where(np.isnan(stop), 0, np.where(np.nan_to_num(lo_s, nan=np.inf) <= np.nan_to_num(up_s, nan=np.inf), 1, -1))
    return stop, side


class WeightedTest:
    """Live disagreement-weighted sequential test (one record per unit).

    Use ``draw()`` to obtain the next participant to check, then ``update(index, outcome)``.
    A participant drawn again is reused without a new check.
    """

    def __init__(self, model: PairedBrier, delta=0.0, alpha=0.05, seed=None, c=0.5):
        if not np.all(model.unit_size == 1):
            raise ValueError("WeightedTest requires one record per review unit")
        self.m, self.alpha, self.c = model, alpha, c
        w = model.alpha * (model.hi - model.lo)
        self.pos = np.flatnonzero(w > 0)
        self.p = w[self.pos] / w.sum()
        self.theta = (delta - model.L0) / w.sum()
        self.rng = np.random.default_rng(seed)
        self.Kp = self.Km = 1.0; self.t = 0; self.S = 0.0; self.mu = 0.5; self.ss = 0.25
        self.known = {}
        self.decision = None
        if self.theta < 0:
            self.decision = "gain above delta"
        elif self.theta >= 1:
            self.decision = "gain not above delta"

    def draw(self):
        return int(self.pos[self.rng.choice(len(self.pos), p=self.p)])

    def needs_check(self, i):
        return i not in self.known

    def update(self, i, outcome):
        if self.decision is not None:
            return self.decision
        m = self.m
        y = float(self.known.setdefault(i, outcome))
        d = m.c[i] + m.s[i] * y
        z = (d - m.lo[i]) / (m.hi[i] - m.lo[i])
        self.t += 1; t = self.t
        lam = min(np.sqrt(2 * np.log(2 / self.alpha) / ((self.ss / t) * t * np.log(t + 1))), self.c)
        self.Kp *= 1 + lam * (z - self.theta)
        self.Km *= max(1 - lam * (z - self.theta), 0.0)
        self.S += z; self.ss += (z - self.mu) ** 2; self.mu = (0.5 + self.S) / (t + 1)
        if self.Kp >= 2 / self.alpha:
            self.decision = "gain above delta"
        elif self.Km >= 2 / self.alpha:
            self.decision = "gain not above delta"
        elif len(self.known) == len(self.pos):
            g = m.L0 + sum(m.alpha[j] * (m.c[j] + m.s[j] * v - m.lo[j]) for j, v in self.known.items())
            self.decision = "gain above delta" if g > (self.theta * (m.U0 - m.L0) + m.L0) else "gain not above delta"
        return self.decision or "unresolved"

    @property
    def n_checked(self):
        return len(self.known)


def replay_weighted_test(model: PairedBrier, y, delta=0.0, alpha=0.05, runs=500, seed=0, cap_mult=200, c=0.5,
                         return_side=False):
    """Distinct participants checked before the weighted test settles, over ``runs`` replays (vectorized).

    Returns (budgets, exhausted): budgets is np.nan where unresolved after ``cap_mult * n`` draws;
    exhausted marks runs that stopped because every participant with disagreement had been checked.
    With ``return_side=True`` a third array gives +1 (gain above delta), -1 (not above), 0 (unresolved).
    """
    if not np.all(model.unit_size == 1):
        raise ValueError("replay_weighted_test requires one record per review unit")
    y = model._check_y(y)
    N = model.n_units
    w = np.bincount(model.unit, model.alpha * (model.hi - model.lo), N)
    x = np.bincount(model.unit, model.alpha * (model.c + model.s * y - model.lo), N)
    pos = w > 0; npos = int(pos.sum()); W = w.sum()
    theta = (delta - model.L0) / W
    R = runs
    if theta < 0 or theta >= 1:
        out = (np.zeros(R), np.zeros(R, bool))
        return out + (np.full(R, 1 if theta < 0 else -1),) if return_side else out
    ip = np.flatnonzero(pos); cdf = np.cumsum(w[ip]) / W; Z = x[ip] / w[ip]
    rng = np.random.default_rng(seed)
    thr = 2.0 / alpha; logthr = np.log(thr)
    Kp = np.ones(R); Km = np.ones(R); S = np.zeros(R); mu = np.full(R, 0.5); ss = np.full(R, 0.25)
    seen = np.zeros((R, npos), bool); distinct = np.zeros(R, int)
    stop = np.full(R, np.nan); ex = np.zeros(R, bool); alive = np.ones(R, bool); rr = np.arange(R)
    side = np.zeros(R, int); xsum = np.zeros(R)
    for t in range(1, cap_mult * N + 1):
        k = np.minimum(np.searchsorted(cdf, rng.random(R)), npos - 1)
        z = Z[k]
        new = ~seen[rr, k]; distinct += new; seen[rr, k] = True; xsum += np.where(new, x[ip][k], 0.0)
        lam = np.minimum(np.sqrt(2 * logthr / ((ss / t) * t * np.log(t + 1))), c)
        Kp = Kp * (1 + lam * (z - theta)); Km = Km * np.clip(1 - lam * (z - theta), 0, None)
        hit = alive & ((Kp >= thr) | (Km >= thr))
        full = alive & ~hit & (distinct == npos)
        stop[hit] = distinct[hit]; stop[full] = distinct[full]; ex[full] = True
        side[hit] = np.where(Kp[hit] >= thr, 1, -1)
        side[full] = np.where(model.L0 + xsum[full] > delta, 1, -1)
        alive &= ~(hit | full)
        S += z; ss += (z - mu) ** 2; mu = (0.5 + S) / (t + 1)
        if not alive.any():
            break
    return (stop, ex, side) if return_side else (stop, ex)
