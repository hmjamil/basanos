"""Error control of the uniform and without-replacement weighted tests on SIMULATED populations (not NHANES).
Margin 1e-7 below or above the true gain, so every wrong-direction conclusion is an error.
Usage: python sim_validity.py   (about 10 s)"""
import numpy as np, basanos as bs
from common import random_orders


def population(n, prev, conc, seed):
    r = np.random.default_rng(seed); z = r.normal(size=n); lo = np.log(prev / (1 - prev))
    a = 1 / (1 + np.exp(-(lo + 0.8 * z)))
    noise = (r.standard_t(df=conc, size=n) if conc else r.normal(size=n)) * 0.4
    b = 1 / (1 + np.exp(-(lo + 0.8 * z + noise)))
    y = (r.random(n) < 1 / (1 + np.exp(-(lo + 1.0 * z)))).astype(int)
    return bs.PairedBrier(a, b), y


SETTINGS = [(0.1, None), (0.3, None), (0.1, 2), (0.3, 2), (0.5, 3)]
if __name__ == '__main__':
  for alpha in (0.01, 0.05, 0.2):
      cnt = {'uniform': [0, 0], 'weighted_wor': [0, 0]}
      for k, (prev, conc) in enumerate(SETTINGS):
          for rep in range(4):
              m, y = population(400, prev, conc, 1000 * k + rep); g = m.gain(y)
              for truth, dl in ((1, g - 1e-7), (-1, g + 1e-7)):
                  orders = random_orders(m.n_units, 200, 11 * k + rep)
                  _, side = bs.uniform_test_budgets(m, y, orders, dl, alpha, return_side=True)
                  cnt['uniform'][0] += int((side == -truth).sum()); cnt['uniform'][1] += len(side)
                  r = bs.weighted_wor_test(m, y, dl, alpha, runs=200, seed=5 * k + rep)
                  cnt['weighted_wor'][0] += int((r['decision'] == -truth).sum()); cnt['weighted_wor'][1] += len(r['decision'])
      print(f'alpha {alpha}:', {t: (round(v[0] / v[1], 4), v[1]) for t, v in cnt.items()}, f'bound alpha/2 = {alpha / 2}')
