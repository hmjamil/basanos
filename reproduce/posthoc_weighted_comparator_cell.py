# --- POST HOC comparator (not in the registered protocol; log in the deviations log) -------------------
# Disagreement-weighted anytime-valid statistical test.
# Participants are drawn with replacement with probability proportional to their unit width
# w_i = (max_y d_i - min_y d_i)/n, i.e. to the two models' disagreement |b_i - a_i|. For a drawn participant
# the statistic Z = x_i / w_i in [0, 1] is the fraction of that participant's possible contribution realized
# by the outcome, where x_i = d_i(y_i)/n - min_y d_i/n. E[Z] = (Delta - L0) / (U0 - L0), so a standard betting
# confidence sequence for i.i.d. bounded draws is valid. The budget is the number of DISTINCT participants whose
# outcome has been checked (a repeated draw reuses a known outcome at no cost). Same targeting signal as the
# certificate; validity rests on the known sampling probabilities.
# Paste as a new cell at the end of HemaScope_registered_analysis.ipynb (after the registered cells) and run.

def weighted_cs_budgets(cl, delta, alpha, R, seed, cap_mult=200, c=0.5):
    N = cl.G; w = cl.uw.copy(); x = cl.uL.copy()
    pos = w > 0; npos = int(pos.sum()); W = w.sum()
    theta = (delta - cl.L0) / W
    if theta < 0 or theta >= 1:                         # already settled before any review
        return np.zeros(R), np.zeros(R, bool)
    idx_pos = np.flatnonzero(pos)
    cdf = np.cumsum(w[idx_pos]) / W
    Z = x[idx_pos] / w[idx_pos]
    rng = np.random.default_rng(seed)
    a_side = alpha / 2; thr = 1.0 / a_side; logthr = np.log(thr)
    Kp = np.ones(R); Km = np.ones(R)
    S = np.zeros(R); mu_hat = np.full(R, 0.5); ss = np.full(R, 0.25)
    seen = np.zeros((R, npos), bool); distinct = np.zeros(R, int)
    stop = np.full(R, np.nan); exhausted = np.zeros(R, bool); alive = np.ones(R, bool)
    for t in range(1, cap_mult * N + 1):
        k = np.minimum(np.searchsorted(cdf, rng.random(R)), npos - 1)
        z = Z[k]
        new = ~seen[np.arange(R), k]
        seen[np.arange(R), k] = True; distinct += new
        lam = np.minimum(np.sqrt(2 * logthr / ((ss / t) * t * np.log(t + 1))), c)
        Kp = Kp * (1 + lam * (z - theta)); Km = Km * np.clip(1 - lam * (z - theta), 0, None)
        hit = alive & ((Kp >= thr) | (Km >= thr))
        full = alive & ~hit & (distinct == npos)        # every outcome known: gain is exact
        stop[hit] = distinct[hit]; stop[full] = distinct[full]; exhausted[full] = True
        alive &= ~(hit | full)
        S += z; ss += (z - mu_hat) ** 2; mu_hat = (0.5 + S) / (t + 1)
        if not alive.any():
            break
    return stop, exhausted

R_W = 500
rows = []
t0 = time.time()
for i, (k, cl) in enumerate(CLAIMS.items()):
    for dl in CONFIG['margins']:
        st, ex = weighted_cs_budgets(cl, dl, CONFIG['alpha'], R_W, SEED + 5000 + i)
        n = cl.G; filled = np.where(np.isnan(st), n + 1, st)
        rows.append(dict(family=k[0], cycle=k[1], step=k[2], claim=cl.name, blind=cl.meta['blind'], n=n, delta=dl,
                         wcs_median=float(np.median(filled)), wcs_p10=float(np.percentile(filled, 10)),
                         wcs_p90=float(np.percentile(filled, 90)), wcs_censored=int(np.isnan(st).sum()),
                         wcs_exhausted=int(ex.sum())))
    print(f'{cl.name}: done ({time.time() - t0:.0f}s)')
WCS = pd.DataFrame(rows).merge(A1[['family', 'cycle', 'step', 'delta', 'det_disagreement', 'cs_resid_median']],
                                on=['family', 'cycle', 'step', 'delta'])
WCS['R_weighted'] = WCS.det_disagreement / WCS.wcs_median
WCS.to_csv(f'{OUT}/posthoc_weighted_cs.csv', index=False)
b = WCS[(WCS.delta == 0) & WCS.blind]
print(WCS[WCS.delta == 0][['claim', 'n', 'det_disagreement', 'cs_resid_median', 'wcs_median', 'wcs_censored', 'wcs_exhausted', 'R_weighted']].to_string())
print('blind median R_weighted (certificate / weighted test):', b.R_weighted.median())
try:
    from google.colab import files; files.download(f'{OUT}/posthoc_weighted_cs.csv')
except ImportError:
    pass
