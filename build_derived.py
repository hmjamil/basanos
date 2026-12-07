"""Build derived.csv (per-claim summary used by make_figures.py) from the analysis outputs.

Usage: python build_derived.py <results-folder>
The folder must contain A1_budgets.csv, A2_A2b_fragility.csv, frozen_test_probabilities.csv
(from the registered notebook) and posthoc_weighted_cs.csv (from the post hoc cell).
"""
import sys
import numpy as np
import pandas as pd

R = sys.argv[1]
a1 = pd.read_csv(f'{R}/A1_budgets.csv'); a2 = pd.read_csv(f'{R}/A2_A2b_fragility.csv')
key = ['family', 'cycle', 'step']
d = a1[a1.delta == 0].merge(a2[key + ['k_star', 'boot_lo', 'boot_hi', 'boot_significant', 'm_max', 'fragile_k_le_m',
                                      'sign_change_any']], on=key)
d['se'] = (d.boot_hi - d.boot_lo) / (2 * 1.96)
d['z'] = d.gain.abs() / d.se
# disagreement concentration from the frozen predictions (no outcomes needed)
fz = pd.read_csv(f'{R}/frozen_test_probabilities.csv'); fz = fz[fz.models == 'full']
rows = []
for (fam, cyc), g in fz.groupby(['family', 'cycle']):
    for step, (ca, cb) in ((1, ('p_base', 'p_t1')), (2, ('p_t1', 'p_t2'))):
        w = np.sort(np.abs(g[cb] - g[ca]).values)[::-1]; cw = np.cumsum(w) / w.sum()
        rows.append(dict(family=fam, cycle=cyc, step=step, conc50=(np.searchsorted(cw, 0.5) + 1) / len(w),
                         conc80=(np.searchsorted(cw, 0.8) + 1) / len(w)))
d = d.merge(pd.DataFrame(rows), on=key)
w = pd.read_csv(f'{R}/posthoc_weighted_cs.csv')
d = d.merge(w[w.delta == 0][key + ['wcs_median', 'wcs_p10', 'wcs_p90', 'wcs_censored', 'R_weighted']], on=key)
d.to_csv(f'{R}/derived.csv', index=False)
print('wrote', f'{R}/derived.csv', d.shape)
