"""Error control of the weighted test with ARBITRARY fixed sampling weights and unequal costs, on SIMULATED
populations (not NHANES). Usage: python sim_validity_general.py   (a few seconds)"""
import numpy as np, basanos as bs
from sim_validity import population  # noqa: E402  (reuses the same generator)

SETTINGS = [(0.1, None), (0.3, None), (0.1, 2), (0.3, 2), (0.5, 3)]
for alpha in (0.05, 0.2):
    wrong = tot = 0
    for k, (prev, conc) in enumerate(SETTINGS):
        for rep in range(4):
            m, y = population(400, prev, conc, 1000 * k + rep); g = m.gain(y)
            rr = np.random.default_rng(k * 10 + rep)
            v = m.unit_width * rr.uniform(0.1, 1, m.n_units); cost = rr.lognormal(0, 0.75, m.n_units)
            for truth, dl in ((1, g - 1e-7), (-1, g + 1e-7)):
                r = bs.weighted_wor_test(m, y, dl, alpha, runs=200, seed=5 * k + rep, design=v, cost=cost)
                wrong += int((r['decision'] == -truth).sum()); tot += len(r['decision'])
    print(f'alpha {alpha}: wrong-direction rate {wrong / tot:.4f} over {tot} decisions (bound alpha/2 = {alpha / 2})')
