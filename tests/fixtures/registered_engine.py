"""HemaScope revision analyses: core engine.

All quantities follow the manuscript definitions:
  d_i(y) = (a_i - y)^2 - (b_i - y)^2 = c_i + s_i * y,  c_i = a_i^2 - b_i^2,  s_i = 2(b_i - a_i)
  gain Delta = sum_i alpha_i d_i(Y_i); positive favors the augmented rule b.
A review reveals every record of one review unit (document group or participant).
"""
import numpy as np
from scipy.stats import beta as _beta, binom as _binom
from scipy.optimize import milp, LinearConstraint, Bounds

EPS = 1e-10


# ----------------------------------------------------------------------------- claims
class Claim:
    """One paired Brier comparison (baseline a -> augmented b) on a fixed cohort."""

    def __init__(self, a, b, y, unit, unit_key, alpha=None, name="claim"):
        self.a = np.asarray(a, float)
        self.b = np.asarray(b, float)
        self.y = np.asarray(y, int)
        n = len(self.a)
        self.alpha = np.full(n, 1.0 / n) if alpha is None else np.asarray(alpha, float)
        self.c = self.a ** 2 - self.b ** 2
        self.s = 2.0 * (self.b - self.a)
        self.m = self.c + np.minimum(0.0, self.s)          # per-record min of d
        self.M = self.c + np.maximum(0.0, self.s)          # per-record max of d
        self.d = self.c + self.s * self.y                  # realized d
        self.unit = np.asarray(unit, int)                  # unit index 0..G-1 per record
        self.G = int(self.unit.max()) + 1
        self.unit_key = np.asarray(unit_key)               # sortable surrogate key per unit
        self.name = name
        am, aM, ad = self.alpha * self.m, self.alpha * self.M, self.alpha * self.d
        self.L0, self.U0 = am.sum(), aM.sum()
        self.gain = ad.sum()
        self.uL = np.bincount(self.unit, ad - am, self.G)   # lower-bound rise when unit revealed
        self.uU = np.bincount(self.unit, aM - ad, self.G)   # upper-bound fall when unit revealed
        self.uw = self.uL + self.uU                         # unit width (outcome independent)
        self.usize = np.bincount(self.unit, minlength=self.G)

    def trajectory(self, order):
        order = np.asarray(order, int)
        L = self.L0 + np.concatenate([[0.0], np.cumsum(self.uL[order])])
        U = self.U0 - np.concatenate([[0.0], np.cumsum(self.uU[order])])
        return L, U

    def separate_trajectory(self, order):
        """Separate-risk interval [min Ra - max Rb, max Ra - min Rb] on the same order."""
        out = []
        for p in (self.a, self.b):
            l0, l1 = p ** 2, (1 - p) ** 2
            lo, hi, re = np.minimum(l0, l1), np.maximum(l0, l1), np.where(self.y == 1, l1, l0)
            ulo = np.bincount(self.unit, self.alpha * (re - lo), self.G)
            uhi = np.bincount(self.unit, self.alpha * (hi - re), self.G)
            order = np.asarray(order, int)
            R_lo = (self.alpha * lo).sum() + np.concatenate([[0.0], np.cumsum(ulo[order])])
            R_hi = (self.alpha * hi).sum() - np.concatenate([[0.0], np.cumsum(uhi[order])])
            out.append((R_lo, R_hi))
        (Ra_lo, Ra_hi), (Rb_lo, Rb_hi) = out
        return Ra_lo - Rb_hi, Ra_hi - Rb_lo


def first_budget(L, U, delta, sides=("lower", "upper"), eps=EPS):
    """First review count at which a certificate holds; returns (budget, side) or (None, None)."""
    best = (None, None)
    if "lower" in sides:
        idx = np.flatnonzero(L > delta + eps)
        if idx.size:
            best = (int(idx[0]), "lower")
    if "upper" in sides:
        idx = np.flatnonzero(U <= delta - eps)
        if idx.size and (best[0] is None or idx[0] < best[0]):
            best = (int(idx[0]), "upper")
    return best


def records_at(claim, order, t):
    return int(claim.usize[np.asarray(order, int)[:t]].sum())


# ----------------------------------------------------------------------------- static orders
def _sort_desc(score, key):
    return np.lexsort((key, -np.asarray(score, float)))


def order_disagreement(cl):
    return _sort_desc(cl.uw, cl.unit_key)


def order_uncertainty(cl):
    return _sort_desc(np.bincount(cl.unit, cl.b * (1 - cl.b), cl.G), cl.unit_key)


def order_exp_lower(cl, q):
    v = cl.alpha * np.where(cl.s > 0, cl.s * q, np.abs(cl.s) * (1 - q))
    return _sort_desc(np.bincount(cl.unit, v, cl.G), cl.unit_key)


def order_exp_upper(cl, q):
    v = cl.alpha * np.where(cl.s > 0, cl.s * (1 - q), np.abs(cl.s) * q)
    return _sort_desc(np.bincount(cl.unit, v, cl.G), cl.unit_key)


def order_cost_ratio(cl):
    return _sort_desc(cl.uw / cl.usize, cl.unit_key)


def random_orders(G, R, seed):
    rng = np.random.default_rng(seed)
    return np.array([rng.permutation(G) for _ in range(R)])


# ----------------------------------------------------------------------------- multi-claim replay
def _resolved(L, U, delta, eps=EPS):
    return (L > delta + eps) or (U <= delta - eps)


def replay_shared(claims, delta, policy, q=None, start=0):
    """Replay one shared review sequence; every revealed unit updates every claim.
    policy: an explicit order (array) or 'alternating' | 'joint_width' | 'joint_progress'.
    Returns dict with per-claim first resolution budget, 'both', and the order used."""
    G = claims[0].G
    J = len(claims)
    L = np.array([c.L0 for c in claims])
    U = np.array([c.U0 for c in claims])
    W0 = U - L
    revealed = np.zeros(G, bool)
    first = [0 if _resolved(L[j], U[j], delta) else None for j in range(J)]
    order = []
    queues = [list(order_disagreement(c)) for c in claims]
    ptr = [0] * J
    turn = start
    static = None if isinstance(policy, str) else list(np.asarray(policy, int))
    if policy == "joint_progress":
        assert all((c.usize == 1).all() for c in claims), "joint progress implemented for singleton units"
        rec_of_unit = np.empty(G, int)
        rec_of_unit[claims[0].unit] = np.arange(len(claims[0].unit))
    for t in range(1, G + 1):
        unres = [j for j in range(J) if first[j] is None]
        if not unres:
            break
        if static is not None:
            u = static[t - 1]
        elif policy == "alternating":
            # next unresolved claim in round-robin, take its next unrevealed unit
            for _ in range(J):
                if first[turn] is None:
                    break
                turn = (turn + 1) % J
            j = turn
            while revealed[queues[j][ptr[j]]]:
                ptr[j] += 1
            u = queues[j][ptr[j]]
            turn = (turn + 1) % J
        elif policy == "joint_width":
            score = sum(claims[j].uw / W0[j] for j in unres)
            score = np.where(revealed, -np.inf, score)
            u = int(np.lexsort((claims[0].unit_key, -score))[0])
        elif policy == "joint_progress":
            qq = q[rec_of_unit]
            score = np.zeros(G)
            for j in unres:
                c = claims[j]
                D = max(0.0, min(delta - L[j], U[j] - delta))
                Dexp = np.zeros(G)
                for yv, pr in ((1, qq), (0, 1 - qq)):
                    i = rec_of_unit
                    dval = c.alpha[i] * (c.c[i] + c.s[i] * yv)
                    Ln = L[j] + dval - c.alpha[i] * c.m[i]
                    Un = U[j] - (c.alpha[i] * c.M[i] - dval)
                    Dn = np.maximum(0.0, np.minimum(delta - Ln, Un - delta))
                    Dexp += pr * Dn
                score += (D - Dexp) / W0[j]
            score = np.where(revealed, -np.inf, score)
            u = int(np.lexsort((claims[0].unit_key, -score))[0])
        else:
            raise ValueError(policy)
        revealed[u] = True
        order.append(u)
        for j in range(J):
            L[j] += claims[j].uL[u]
            U[j] -= claims[j].uU[u]
            if first[j] is None and _resolved(L[j], U[j], delta):
                first[j] = t
    both = None if any(f is None for f in first) else max(first)
    return {"first": first, "both": both, "order": order}


def shared_budgets_static(claims, order, delta):
    first = []
    for c in claims:
        L, U = c.trajectory(order)
        first.append(first_budget(L, U, delta)[0])
    both = None if any(f is None for f in first) else max(first)
    return first, both


# ----------------------------------------------------------------------------- hindsight & a priori
def _need(cl, delta, eps=EPS):
    """Direction realized at full information and the bound movement required."""
    if cl.gain > delta + eps:
        return "lower", delta + eps - cl.L0, cl.uL
    if cl.gain <= delta - eps:
        return "upper", cl.U0 - (delta - eps), cl.uU
    return None, None, None


def hindsight_min(claims, delta, cost=None, tiny=1e-13):
    """Minimum cost (default: number of units) of a review set resolving every claim,
    using the realized outcomes. Exact via MILP (unit cost: also exact by sorting for one claim)."""
    G = claims[0].G
    cost = np.ones(G) if cost is None else np.asarray(cost, float)
    A, lb = [], []
    for cl in claims:
        side, need, g = _need(cl, delta)
        if side is None:
            return None
        if need < 0:
            continue
        A.append(g)
        lb.append(need + tiny)
    if not A:
        return 0
    res = milp(c=cost, constraints=LinearConstraint(np.array(A), np.array(lb), np.inf),
               integrality=np.ones(G), bounds=Bounds(0, 1))
    if not res.success:
        return None
    return int(round(res.fun)) if np.allclose(cost, 1) else float(res.fun)


def apriori_optimistic(cl, delta, eps=EPS):
    """Smallest unit count at which ANY policy could certify, given best-case outcomes.
    Computable before any review because unit widths do not depend on outcomes."""
    w = np.sort(cl.uw)[::-1]
    cw = np.concatenate([[0.0], np.cumsum(w)])
    out = {}
    nl = delta + eps - cl.L0
    nu = cl.U0 - (delta - eps)
    il = np.flatnonzero(cw > nl)
    iu = np.flatnonzero(cw >= nu)
    out["lower"] = int(il[0]) if il.size else None
    out["upper"] = int(iu[0]) if iu.size else None
    return out


# ----------------------------------------------------------------------------- label-error fragility
def error_widened(cl, order, t, k):
    """Prop. S10: paired endpoints at review count t when up to k reviewed labels may be wrong."""
    L, U = cl.trajectory(order)
    rec = np.isin(cl.unit, np.asarray(order, int)[:t])
    v = cl.alpha[rec] * cl.s[rec] * (1 - 2 * cl.y[rec])
    negv = np.sort(np.clip(-v, 0, None))[::-1]
    posv = np.sort(np.clip(v, 0, None))[::-1]
    return L[t] - negv[:k].sum(), U[t] + posv[:k].sum()


def fragility(cl, order, t, delta, side, eps=EPS):
    """Minimum number of reviewed-label errors that overturns the certificate held at budget t."""
    L, U = cl.trajectory(order)
    rec = np.isin(cl.unit, np.asarray(order, int)[:t])
    v = cl.alpha[rec] * cl.s[rec] * (1 - 2 * cl.y[rec])
    if side == "lower":
        sh = np.cumsum(np.sort(np.clip(-v, 0, None))[::-1])
        idx = np.flatnonzero(L[t] - sh <= delta + eps)
    else:
        sh = np.cumsum(np.sort(np.clip(v, 0, None))[::-1])
        idx = np.flatnonzero(U[t] + sh > delta - eps)
    return int(idx[0]) + 1 if idx.size else None   # None: no number of errors overturns it


def budget_under_errors(cl, order, k, delta, sides=("lower",), eps=EPS):
    G = cl.G
    for t in range(G + 1):
        Lk, Uk = error_widened(cl, order, t, k)
        if "lower" in sides and Lk > delta + eps:
            return t, "lower"
        if "upper" in sides and Uk <= delta - eps:
            return t, "upper"
    return None, None


# ----------------------------------------------------------------------------- statistical comparator
def wsr_stopping(x, lo, hi, thr, alpha, orders, side, c=0.5):
    """Waudby-Smith & Ramdas (2020) without-replacement betting test, predictable plug-in bets.

    x      : population values per unit (length N), revealed in each row of `orders`.
    thr    : threshold on the population MEAN of x.
    side   : 'lower' -> first t rejecting mean <= thr ; 'upper' -> first t rejecting mean >= thr.
    Returns stopping counts (np.nan if never) per order. Valid at level alpha for uniformly
    random orders; NOT valid for adaptive / prediction-driven orders.
    """
    N = len(x)
    R = (hi - lo) if hi > lo else 1.0
    y = (x - lo) / R
    m = (thr - lo) / R
    Y = y[orders]                              # R x N
    nR = Y.shape[0]
    K = np.ones(nR)
    stop = np.full(nR, np.nan)
    S = np.zeros(nR)                           # sum of y_1..y_{t-1}
    mu_hat = np.full(nR, 0.5)
    ss = np.full(nR, 0.25)                     # 1/4 + sum (y_i - mu_hat_i)^2
    logthr = np.log(1.0 / alpha)
    alive = np.ones(nR, bool)
    for t in range(1, N + 1):
        var = ss / t
        lam = np.minimum(np.sqrt(2 * logthr / (var * t * np.log(t + 1))), c)
        mwor = (N * m - S) / (N - t + 1)
        yt = Y[:, t - 1]
        if side == "lower":
            impossible = mwor < 0                # remaining values would need mean below range
            f = 1 + lam * (yt - mwor)
        else:
            impossible = mwor > 1
            f = 1 - lam * (yt - mwor)
        K = K * np.clip(f, 0, None)
        hit = alive & (impossible | (K >= 1 / alpha))
        stop[hit] = t
        alive &= ~hit
        S += yt
        mu_new = (0.5 + S) / (t + 1)
        ss += (yt - mu_hat) ** 2
        mu_hat = mu_new
        if not alive.any():
            break
    return stop


def cs_budgets(cl, orders, delta, alpha, sides, residualized):
    """Stopping budget (in units) of a WoR confidence-sequence test for the claim."""
    N = cl.G
    T = np.bincount(cl.unit, cl.alpha * cl.d, N)                   # unit contributions
    if residualized:
        base = np.bincount(cl.unit, cl.alpha * cl.m, N)
        x, lo, hi, c0 = T - base, 0.0, cl.uw.max(), cl.L0
    else:
        x = T
        lo = np.bincount(cl.unit, cl.alpha * cl.m, N).min()
        hi = np.bincount(cl.unit, cl.alpha * cl.M, N).max()
        c0 = 0.0
    thr = (delta - c0) / N                                          # Delta > delta <=> mean(x) > thr
    a_side = alpha / len(sides)
    res = []
    for sd in sides:
        res.append(wsr_stopping(x, lo, hi, thr, a_side, orders, sd))
    return np.fmin.reduce(res) if len(res) > 1 else res[0]


# ----------------------------------------------------------------------------- coupled cardinality arm
def prevalence_count_interval(x_dev, n_dev, n_test, alpha):
    """Conservative interval for the number of positives in the test cohort under exchangeability:
    Clopper-Pearson (alpha/2) for p, then binomial tails (alpha/4 each) at the CP endpoints."""
    p_lo = _beta.ppf(alpha / 4, x_dev, n_dev - x_dev + 1) if x_dev > 0 else 0.0
    p_hi = _beta.ppf(1 - alpha / 4, x_dev + 1, n_dev - x_dev) if x_dev < n_dev else 1.0
    k_lo = int(_binom.ppf(alpha / 4, n_test, p_lo))
    k_hi = int(_binom.isf(alpha / 4, n_test, p_hi)) + 1
    return max(0, k_lo), min(n_test, k_hi)


def cardinality_trajectory(cl, order, K_lo, K_hi):
    """Theorem S8 bounds along an order, with total test positives constrained to [K_lo, K_hi].
    Assumes singleton units. Returns L, U, and a flag array for an empty completion set."""
    n = len(cl.a)
    order = np.asarray(order, int)
    rec_of_unit = np.empty(cl.G, int)
    rec_of_unit[cl.unit] = np.arange(n)
    hidden = np.ones(n, bool)
    Ls, Us, empty = [], [], []
    e_all = cl.alpha * cl.s
    for t in range(cl.G + 1):
        if t > 0:
            hidden[rec_of_unit[order[t - 1]]] = False
        H = hidden
        r = int(cl.y[~H].sum())
        h = int(H.sum())
        k_lo, k_hi = max(0, K_lo - r), min(h, K_hi - r)
        C = (cl.alpha * cl.d)[~H].sum() + (cl.alpha * cl.c)[H].sum()
        if k_lo > k_hi:
            Ls.append(np.nan); Us.append(np.nan); empty.append(True); continue
        e = np.sort(e_all[H])
        pre = np.concatenate([[0.0], np.cumsum(e)])
        suf = np.concatenate([[0.0], np.cumsum(e[::-1])])
        ks = np.arange(k_lo, k_hi + 1)
        Ls.append(C + pre[ks].min()); Us.append(C + suf[ks].max()); empty.append(False)
    return np.array(Ls), np.array(Us), np.array(empty)


# ----------------------------------------------------------------------------- vectorized helpers
def det_random_budgets(cl, orders, delta, eps=EPS):
    """First resolving review count for many orders at once (np.nan if never). Singleton units."""
    uL = cl.uL[orders]; uU = cl.uU[orders]
    L = cl.L0 + np.cumsum(uL, axis=1); U = cl.U0 - np.cumsum(uU, axis=1)
    hit = (L > delta + eps) | (U <= delta - eps)
    out = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, np.nan).astype(float)
    if (cl.L0 > delta + eps) or (cl.U0 <= delta - eps):
        out[:] = 0
    return out


def bootstrap_gain_ci(cl, B, seed, level=0.95):
    rng = np.random.default_rng(seed)
    n = len(cl.d)
    idx = rng.integers(0, n, size=(B, n))
    g = cl.d[idx].mean(axis=1)
    lo, hi = np.quantile(g, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)
