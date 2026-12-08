"""Build Supplementary Tables S1 and S2 from the archived result tables (no new analysis)."""
import sys, numpy as np, pandas as pd
R = sys.argv[1]; key = ['family', 'cycle', 'step']
d = pd.read_csv(f'{R}/registered/derived.csv')
a2 = pd.read_csv(f'{R}/registered/A2_A2b_fragility.csv')
d = d.merge(a2[key + ['m_up', 'm_down', 'm_method', 'gain_up', 'gain_down', 'gain_method']], on=key)
ua = pd.read_csv(f'{R}/posthoc/posthoc2_A_alpha_uniform.csv'); ua = ua[ua.alpha == 0.05]
wr = pd.read_csv(f'{R}/posthoc/posthoc_weighted_cs.csv'); wr = wr[wr.delta == 0]
wo = pd.read_csv(f'{R}/posthoc/posthoc2_B_wor_weighted.csv'); wo = wo[(wo.alpha == 0.05) & (wo.delta == 0)]
dc = pd.read_csv(f'{R}/posthoc/posthoc4_design_cost.csv')
hy = pd.read_csv(f'{R}/posthoc/posthoc3_hybrid.csv'); hy = hy[np.isclose(hy.census, 0.05)]
bd = pd.read_csv(f'{R}/posthoc/posthoc2_C_band_relabel.csv')
ho = pd.read_csv(f'{R}/posthoc/posthoc2_D_holm.csv')
# add-one p-values: posthoc2 stored p = min(1, 2 * min tail count / B) with B = 2000, so the count is recovered exactly
# (p = 1 only when the count is at least B/2, where the add-one value is also 1)
B_FIX = 2000
cnt = np.round(ho.p_boot * B_FIX / 2)
ho['p_boot'] = np.minimum(1, 2 * (cnt + 1) / (B_FIX + 1))
_b = ho[ho.blind].sort_values('p_boot'); _m = len(_b)
ho.loc[_b.index, 'p_holm'] = np.minimum(1, np.maximum.accumulate(_b.p_boot.values * (_m - np.arange(_m))))
rb = pd.read_csv(f'{R}/posthoc/posthoc6_B_refit_bootstrap_2000.csv'); rb = rb[rb.source == 'joint']  # add-one p
t = (d.merge(ua[key + ['uniform_median', 'uniform_unresolved']], on=key)
      .merge(wr[key + ['wcs_median', 'wcs_censored']].rename(columns={'wcs_median': 'wr_median', 'wcs_censored': 'wr_unres'}), on=key)
      .merge(wo[key + ['wor_median', 'wor_p10', 'wor_p90', 'share_above']], on=key)
      .merge(dc[key + ['pv_median', 'pv_correct']], on=key)
      .merge(hy[key + ['median', 'correct']].rename(columns={'median': 'hy_median', 'correct': 'hy_correct'}), on=key)
      .merge(bd[key + ['band_size', 'p_reversal']], on=key)
      .merge(ho[key + ['p_boot', 'p_holm']], on=key)
      .merge(rb[key + ['lo', 'hi', 'p', 'p_holm']].rename(columns={'lo': 'j_lo', 'hi': 'j_hi', 'p': 'j_p', 'p_holm': 'j_holm'}), on=key))
assert len(t) == 18
t = t.sort_values(['family', 'cycle', 'step'])
FAM = {'F1': 'Iron', 'F2': 'Glycemia', 'F3': 'Albuminuria'}
ADD = {('F1', 1): 'ferritin', ('F1', 2): 'hsCRP', ('F2', 1): 'fasting glucose', ('F2', 2): 'insulin',
       ('F3', 1): 'HbA1c', ('F3', 2): 'hsCRP'}
CYC = {'2015-2016': '2015--16', '2017-2020': '2017--20', '2021-2023': '2021--23'}
def lab(r):
    return f"{FAM[r.family]} {CYC[r.cycle]}, +{ADD[(r.family, r.step)]}" + ('' if r.blind else '$^\\ast$')
def g3(x):  # gain in units of 1e-3
    v = x * 1e3
    return f"{v:.3f}" if abs(v) < 0.1 else f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}"
def p(x):
    if pd.isna(x): return '--'
    return f"{x:.4f}" if x < 0.001 else f"{x:.3f}" if x < 0.1 else f"{x:.2f}"
def pct(x): return f"{100 * x:.1f}"
def i0(x): return f"{x:.0f}"
def med(x, n): return f'$>${n:.0f}' if x > n else f'{x:.0f}'
def inf(x): return '$\\infty$' if not np.isfinite(x) else f"{x:.0f}"
rows1, rows2 = [], []
for r in t.itertuples():
    correct_wor = r.share_above if r.gain > 0 else 1 - r.share_above
    rows1.append(" & ".join([lab(r), i0(r.n), g3(r.gain), f"{r.z:.1f}", i0(r.det_disagreement), i0(r.hindsight),
                             f"{med(r.uniform_median, r.n)} ({r.uniform_unresolved})", f"{med(r.wr_median, r.n)} ({r.wr_unres})",
                             f"{i0(r.wor_median)} [{i0(r.wor_p10)}--{i0(r.wor_p90)}]", pct(correct_wor),
                             i0(r.pv_median), pct(r.pv_correct), i0(r.hy_median), pct(r.hy_correct)]) + r" \\")
    ms = [x for x in (r.m_up, r.m_down, r.m_method) if pd.notna(x)]
    gs = [x for x in (r.gain_up, r.gain_down, r.gain_method) if pd.notna(x)]
    rows2.append(" & ".join([lab(r), g3(r.gain), f"[{g3(r.boot_lo)}, {g3(r.boot_hi)}]", p(r.p_boot),
                             p(r.p_holm) if r.blind else '--', f"[{g3(r.j_lo)}, {g3(r.j_hi)}]", p(r.j_p),
                             p(r.j_holm) if r.blind else '--', inf(r.k_star), "/".join(i0(x) for x in ms),
                             "/".join(g3(x) for x in gs), i0(r.band_size), pct(r.p_reversal)]) + r" \\")
open('tableS1_rows.tex', 'w').write("\n".join(rows1) + "\n")
open('tableS2_rows.tex', 'w').write("\n".join(rows2) + "\n")
t.to_csv('tables_S1_S2_source.csv', index=False)
print(t[['claim', 'gain', 'z', 'det_disagreement', 'wor_median', 'pv_median', 'k_star', 'm_max', 'p_holm', 'j_holm']].to_string())

# ---- Table S3: fragility constrained to the participants reclassified by the documented scenarios (round 6),
#      with the symmetric band and the union of both as sensitivity analyses
f6 = f'{R}/posthoc/posthoc6_A_scenario_fragility.csv'
c = pd.read_csv(f6)
w = c.pivot_table(index=key, columns='set', values='k', aggfunc='first').reset_index()
sz = c.pivot_table(index=key, columns='set', values='size', aggfunc='first').reset_index()
sz.columns = [x if x in key else 'n_' + x for x in sz.columns]
b = (c[c.set == 'scenarios'].merge(w, on=key).merge(sz, on=key)
     .merge(t[key + ['z']], on=key).sort_values(['family', 'cycle', 'step']))
rows3 = []
for r in b.itertuples():
    per = '/'.join(inf(getattr(r, 'scenario_' + s)) for s in (('up', 'down') if r.family != 'F3' else ('method',)))
    rows3.append(" & ".join([lab(r), g3(r.gain), f"{r.z:.1f}", i0(r.size), i0(r.size - r.scen_not_in_band),
                             i0(r.n_toward_reversal), f"[{g3(r.L)}, {g3(r.U)}]", inf(r.scenarios), per,
                             i0(r.n_band), inf(r.band), inf(r.band_or_scenarios),
                             inf(r.k_star), i0(r.m_max), 'yes' if r.significant else 'no']) + r" \\")
open('tableS3_rows.tex', 'w').write("\n".join(rows3) + "\n")
