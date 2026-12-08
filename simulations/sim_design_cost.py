"""Sampling designs and unequal costs (SIMULATED comparisons, not NHANES). Writes sim_design_cost.csv.
Designs: disagreement-proportional (wtd), predicted-variance (pv), 5% census hybrid (hyb5), equal costs.
Costs (mean 1): independent lognormal (sigma 0.75) or rising with disagreement; cost-blind vs cost-aware orders.
Usage: python sim_design_cost.py [n_comparisons=1500]   (about 4 min)"""
import sys, time, numpy as np, pandas as pd, basanos as bs
from common import simulate, conc50

rng = np.random.default_rng(20261209); NPOP = int(sys.argv[1]) if len(sys.argv) > 1 else 1500; R = 100
rows = []; t0 = time.time()
for k in range(NPOP):
    meta, a, b, y = simulate(rng)
    m = bs.PairedBrier(a, b); n = m.n_units; w = m.unit_width
    if w.sum() == 0:
        continue
    d = m.c + m.s * np.asarray(y); gain = m.gain(y); se = d.std(ddof=1) / np.sqrt(n); truth = 1 if gain > 0 else -1
    r = dict(meta, gain=gain, z=gain / se, conc50=conc50(w))
    r['cert'] = bs.certificate_cost(m, y)[0]
    for name, design in (('wtd', 'disagreement'), ('pv', 'predicted_variance')):
        o = bs.weighted_wor_test(m, y, 0.0, 0.05, runs=R, seed=10 * k + 1, design=design)
        r[name] = float(np.median(o['checks'])); r[name + '_correct'] = float((o['decision'] == truth).mean())
    o = bs.weighted_wor_test(m, y, 0.0, 0.05, runs=R, seed=10 * k + 2, census=0.05)
    r['hyb5'] = float(np.median(o['checks'])); r['hyb5_correct'] = float((o['decision'] == truth).mean())
    for cname in ('indep', 'corr'):
        cost = rng.lognormal(0, 0.75, n) if cname == 'indep' else np.sqrt(w / w[w > 0].mean() + 1e-3) * rng.lognormal(0, 0.3, n)
        cost = cost / cost.mean()
        r[f'{cname}_cert_blind'] = bs.certificate_cost(m, y, cost=cost)[1]
        r[f'{cname}_cert_aware'] = bs.certificate_cost(m, y, order=bs.cost_aware_order(m, cost), cost=cost)[1]
        o = bs.weighted_wor_test(m, y, 0.0, 0.05, runs=R, seed=10 * k + 3, cost=cost)
        r[f'{cname}_wtd_blind'] = float(np.median(o['cost']))
        o = bs.weighted_wor_test(m, y, 0.0, 0.05, runs=R, seed=10 * k + 4, design='cost_aware', cost=cost)
        r[f'{cname}_wtd_aware'] = float(np.median(o['cost'])); r[f'{cname}_wtd_aware_correct'] = float((o['decision'] == truth).mean())
    rows.append(r)
pd.DataFrame(rows).to_csv('sim_design_cost.csv', index=False)
print('done', len(rows), f'{time.time() - t0:.0f}s')
