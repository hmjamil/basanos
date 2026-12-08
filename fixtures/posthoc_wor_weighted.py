# Reference copy of the without-replacement weighted test exactly as run in the round-2 post hoc analysis.
import numpy as np


def wor_weighted_budgets(w, x, T, alpha, R, seed, c=0.5):
    """Disagreement-weighted betting test WITHOUT replacement.

    w : per-unit widths (>= 0); x : per-unit realized rise of the lower bound, 0 <= x <= w.
    The gain exceeds the margin iff sum(x) > T, where T = delta - L0.
    Units are drawn without replacement with probability proportional to w among the units not yet drawn
    (Efraimidis-Spirakis keys). For a drawn unit, Z = x/w in [0, 1]; under total S = sum(x),
    E[Z_t | past] = (S - X_{t-1}) / W_{t-1}, with X the realized sum so far and W the remaining width.
    For the hypothesis S <= T the predictable null mean is mu_t = (T - X_{t-1}) / W_{t-1}; the two one-sided
    betting processes K+ (against S <= T) and K- (against S > T) are nonnegative supermartingales under their
    nulls, so stopping when either reaches 2/alpha gives a two-sided level-alpha decision (Ville's inequality).
    Returns (budget, decision) arrays of length R; decision +1 = gain above delta, -1 = not above.
    """
    pos = w > 0
    w = np.asarray(w, float)[pos]; x = np.asarray(x, float)[pos]
    npos = len(w); Wtot = w.sum()
    budget = np.zeros(R); dec = np.zeros(R, int)
    if T < 0:
        dec[:] = 1; return budget, dec
    if T >= Wtot:
        dec[:] = -1; return budget, dec
    Z = np.clip(x / w, 0.0, 1.0)
    rng = np.random.default_rng(seed)
    keys = np.log(rng.random((R, npos))) / w            # larger key = drawn earlier
    perm = np.argsort(-keys, axis=1)
    thr = 2.0 / alpha; logthr = np.log(thr)
    Kp = np.ones(R); Km = np.ones(R)
    X = np.zeros(R); Wrem = np.full(R, Wtot)
    S = np.zeros(R); mu_hat = np.full(R, 0.5); ss = np.full(R, 0.25)
    alive = np.ones(R, bool); rows = np.arange(R)
    for t in range(1, npos + 1):
        mu = (T - X) / Wrem
        det_up = alive & (mu < 0)                         # sum(x) > T already certain
        det_dn = alive & (mu >= 1)                        # sum(x) <= T already certain
        budget[det_up] = t - 1; dec[det_up] = 1
        budget[det_dn] = t - 1; dec[det_dn] = -1
        alive &= ~(det_up | det_dn)
        if not alive.any():
            break
        i = perm[:, t - 1]; z = Z[i]
        muc = np.clip(mu, 1e-12, 1 - 1e-12)
        base = np.sqrt(2 * logthr / ((ss / t) * t * np.log(t + 1)))
        lp = np.minimum(base, c / muc); lm = np.minimum(base, c / (1 - muc))
        Kp = np.where(alive, Kp * (1 + lp * (z - muc)), Kp)
        Km = np.where(alive, Km * (1 - lm * (z - muc)), Km)
        up = alive & (Kp >= thr); dn = alive & ~up & (Km >= thr)
        budget[up] = t; dec[up] = 1; budget[dn] = t; dec[dn] = -1
        alive &= ~(up | dn)
        X = X + x[i]; Wrem = Wrem - w[i]
        S += z; ss += (z - mu_hat) ** 2; mu_hat = (0.5 + S) / (t + 1)
        if not alive.any():
            break
    # anything still alive has every unit checked: decide exactly
    left = alive
    budget[left] = npos; dec[left] = np.where(X[left] > T, 1, -1)
    return budget, dec
