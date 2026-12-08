"""Error control of the disagreement-weighted test drawing WITH replacement, on SIMULATED populations (not NHANES).
Same populations as sim_validity.py. Three margins per population: 1e-7 below the true gain, 1e-7 above it, and
exactly at it. A wrong-direction conclusion is "above" when the gain is at or below the margin and "not above" when it
exceeds it. Runs not resolved after cap_mult * n draws are counted as unresolved, not as errors.
Usage: python sim_validity_wr.py"""
import numpy as np, basanos as bs
from sim_validity import population, SETTINGS

if __name__ == '__main__':
    for alpha in (0.01, 0.05, 0.2):
        tally = {}
        for k, (prev, conc) in enumerate(SETTINGS):
            for rep in range(4):
                m, y = population(400, prev, conc, 1000 * k + rep); g = m.gain(y)
                for name, dl in (('below', g - 1e-7), ('above', g + 1e-7), ('at', g)):
                    truth = 1 if g > dl else -1
                    _, _, side = bs.replay_weighted_test(m, y, dl, alpha, runs=200, seed=7 * k + rep, cap_mult=50,
                                                         return_side=True)
                    t = tally.setdefault(name, [0, 0, 0, 0])
                    t[0] += int((side == -truth).sum()); t[1] += int((side == 1).sum())
                    t[2] += int((side == 0).sum()); t[3] += len(side)
        for name, (wrong, pos, unres, tot) in tally.items():
            print(f'alpha {alpha} margin {name:5s}: wrong-direction {wrong / tot:.4f}, "above" {pos / tot:.4f}, '
                  f'unresolved {unres / tot:.4f}, n {tot}; bound alpha/2 = {alpha / 2}')
