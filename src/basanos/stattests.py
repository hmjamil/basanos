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


# ----------------------------------------------------------------------------- weighted test without replacement
def _weighted_wor(w, x, T, alpha, R, seed, v=None, cost=None, census=None, c=0.5):
    """Anytime-valid betting test of sum(x) > T, drawing units WITHOUT replacement with probability proportional
    to v among the units not yet checked (any v > 0, fixed before checking).

    w : per-unit width (max minus min of the unit's contribution), x : realized rise, 0 <= x <= w.
    At each step, with r_j = v_j / w_j and r_min the smallest r among unchecked units, the statistic
    Z = (r_min / r_i) * (x_i / w_i) lies in [0, 1] and E[Z | past] = r_min * (S - X) / V_rem, where S = sum(x),
    X the realized sum so far and V_rem the unchecked total of v. Under the hypothesis S = T the conditional mean is
    therefore known, and two one-sided betting processes give a two-sided level-alpha test. The certificate
    (bounds over the checked units) is applied at every step as well.
    census : optional array of unit indices checked first, in the given order, before sampling.
    Returns budgets in checks, budgets in cost, decisions (+1 above, -1 not above), and whether the stop
    came from the certificate (True) or the test (False).
    """
    w = np.asarray(w, float); x = np.asarray(x, float)
    N = len(w)
    v = w.copy() if v is None else np.asarray(v, float)
    cost = np.ones(N) if cost is None else np.asarray(cost, float)
    pos = np.flatnonzero(w > 0)
    census = np.array([], int) if census is None else np.asarray(census, int)
    X0 = 0.0; Wrem0 = w[pos].sum(); n0 = 0; c0 = 0.0
    cen_set = set(census.tolist())
    for u in census:                                      # deterministic census with the certificate
        if X0 > T:
            return np.full(R, n0), np.full(R, c0), np.ones(R, int), np.ones(R, bool)
        if X0 + Wrem0 <= T:
            return np.full(R, n0), np.full(R, c0), -np.ones(R, int), np.ones(R, bool)
        X0 += x[u]; Wrem0 -= w[u]; n0 += 1; c0 += cost[u]
    rest = np.array([u for u in pos if u not in cen_set], int)
    if X0 > T or X0 + Wrem0 <= T or len(rest) == 0:
        return (np.full(R, n0), np.full(R, c0), np.full(R, 1 if X0 > T else -1), np.ones(R, bool))
    w_, x_, v_, k_ = w[rest], x[rest], v[rest], cost[rest]
    m = len(rest); r = v_ / w_
    rorder = np.argsort(r)                                # ascending ratio: used to track r_min among remaining
    rng = np.random.default_rng(seed)
    perm = np.argsort(-(np.log(rng.random((R, m))) / v_), axis=1)
    thr = 2.0 / alpha; logthr = np.log(thr)
    Kp = np.ones(R); Km = np.ones(R)
    X = np.full(R, X0); Wr = np.full(R, Wrem0); Vr = np.full(R, v_.sum())
    nb = np.full(R, float(n0)); cb = np.full(R, c0)
    removed = np.zeros((R, m), bool); ptr = np.zeros(R, int)
    S = np.zeros(R); mu_hat = np.full(R, 0.5); ss = np.full(R, 0.25)
    alive = np.ones(R, bool); rows = np.arange(R)
    out_n = np.full(R, np.nan); out_c = np.full(R, np.nan); dec = np.zeros(R, int); bycert = np.zeros(R, bool)
    for t in range(1, m + 1):
        du = alive & (X > T); dd = alive & (X + Wr <= T)
        for msk, sgn in ((du, 1), (dd, -1)):
            out_n[msk] = nb[msk]; out_c[msk] = cb[msk]; dec[msk] = sgn; bycert[msk] = True
        alive &= ~(du | dd)
        if not alive.any():
            break
        # r_min among remaining units, per run
        while True:
            head = rorder[np.minimum(ptr, m - 1)]
            adv = removed[rows, head] & (ptr < m - 1)
            if not adv.any():
                break
            ptr[adv] += 1
        rmin = r[rorder[ptr]]
        i = perm[:, t - 1]
        mu = np.clip(rmin * (T - X) / Vr, 1e-12, 1 - 1e-12)
        z = np.clip((rmin / r[i]) * (x_[i] / w_[i]), 0.0, 1.0)
        base = np.sqrt(2 * logthr / ((ss / t) * t * np.log(t + 1)))
        lp = np.minimum(base, c / mu); lm = np.minimum(base, c / (1 - mu))
        Kp = np.where(alive, Kp * (1 + lp * (z - mu)), Kp)
        Km = np.where(alive, Km * (1 - lm * (z - mu)), Km)
        nb = np.where(alive, nb + 1, nb); cb = np.where(alive, cb + k_[i], cb)
        X = np.where(alive, X + x_[i], X); Wr = np.where(alive, Wr - w_[i], Wr); Vr = np.where(alive, Vr - v_[i], Vr)
        removed[rows, i] = True
        up = alive & (Kp >= thr); dn = alive & ~up & (Km >= thr)
        for msk, sgn in ((up, 1), (dn, -1)):
            out_n[msk] = nb[msk]; out_c[msk] = cb[msk]; dec[msk] = sgn
        alive &= ~(up | dn)
        S += z; ss += (z - mu_hat) ** 2; mu_hat = (0.5 + S) / (t + 1)
        if not alive.any():
            break
    if alive.any():
        out_n[alive] = nb[alive]; out_c[alive] = cb[alive]; dec[alive] = np.where(X[alive] > T, 1, -1); bycert[alive] = True
    return out_n, out_c, dec, bycert


def unit_rise(model: PairedBrier, y):
    """Per-unit realized rise of the lower bound, x_u = sum over the unit's records of alpha*(d(y) - min d)."""
    y = model._check_y(y)
    return np.bincount(model.unit, model.alpha * (model.c + model.s * y - model.lo), model.n_units)


def predicted_variance_weights(model: PairedBrier, floor=0.1, p=None):
    """Sampling weights w_u * max(sqrt(pi), floor), where pi is the predicted probability (default: the augmented
    model's) of the outcome value under which the augmented model scores better. Uses predictions only."""
    p = model.b if p is None else np.asarray(p, float)
    pi_fav = np.where(model.b > model.a, p, 1 - p)
    return np.bincount(model.unit, model.alpha * (model.hi - model.lo) * np.maximum(np.sqrt(pi_fav), floor),
                       model.n_units)


def weighted_wor_test(model: PairedBrier, y, delta=0.0, alpha=0.05, runs=500, seed=0, design="disagreement",
                      cost=None, census=0.0, floor=0.1, c=0.5):
    """Replay the disagreement-weighted betting test that draws units WITHOUT replacement.

    design : "disagreement" (probability proportional to width), "predicted_variance" (see
             predicted_variance_weights), "cost_aware" (width / sqrt(cost)), or an array of positive weights fixed
             before checking.
    cost   : optional per-unit checking costs; budgets are also reported in cost.
    census : fraction of units (largest width first, targeted order) checked deterministically before sampling;
             fixed in advance, so the test stays valid.
    The certificate's bounds are applied after every check, so the procedure stops when either the test or the
    bounds settle the claim. Returns a dict of arrays over runs: checks, cost, decision (+1 gain above delta,
    -1 not above) and by_certificate (True when the bounds, not the test, settled the claim).
    """
    w = model.unit_width; x = unit_rise(model, y); T = delta - model.L0
    if isinstance(design, str):
        if design == "disagreement":
            v = None
        elif design == "predicted_variance":
            v = predicted_variance_weights(model, floor)
        elif design == "cost_aware":
            if cost is None:
                raise ValueError("design='cost_aware' needs cost")
            v = w / np.sqrt(np.asarray(cost, float))
        else:
            raise ValueError(f"unknown design {design!r}")
    else:
        v = np.asarray(design, float)
    cen = None
    if census > 0:
        order = model.targeted_order()
        cen = order[: int(round(census * model.n_units))]
        cen = cen[w[cen] > 0]
    n, cc, d, bc = _weighted_wor(w, x, T, alpha, runs, seed, v=v, cost=cost, census=cen, c=c)
    return dict(checks=n, cost=cc, decision=d, by_certificate=bc)
