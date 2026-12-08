"""Regime simulation (SIMULATED comparisons, not NHANES): targeted certificate vs uniform and without-replacement
weighted tests, alpha 0.05, margin 0, 100 runs per test. Writes sim_regime.csv.
Usage: python sim_regime.py [n_comparisons=2000]   (about 2 min)"""
import sys, time, numpy as np, pandas as pd, basanos as bs
from common import simulate, conc50, random_orders

rng = np.random.default_rng(20261208); NPOP = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
rows = []; t0 = time.time()
for k in range(NPOP):
    meta, a, b, y = simulate(rng)
    m = bs.PairedBrier(a, b); n = m.n_units
    if m.unit_width.sum() == 0:
        continue
    d = m.c + m.s * np.asarray(y)
    se = d.std(ddof=1) / np.sqrt(n); gain = m.gain(y)
    cert = bs.replay_certificate(m, y)[0]; cert = n if cert is None else cert
    cs = bs.uniform_test_budgets(m, y, random_orders(n, 100, 1000 + k), 0.0, 0.05)
    r = bs.weighted_wor_test(m, y, 0.0, 0.05, runs=100, seed=2000 + k)
    rows.append(dict(meta, gain=gain, se=se, z=gain / se, conc50=conc50(m.unit_width), cert=cert,
                     uniform=float(np.median(np.where(np.isnan(cs), n, cs))), weighted=float(np.median(r['checks'])),
                     weighted_correct=float(np.mean(r['decision'] == (1 if gain > 0 else -1)))))
pd.DataFrame(rows).to_csv('sim_regime.csv', index=False)
print('done', len(rows), f'{time.time() - t0:.0f}s')
