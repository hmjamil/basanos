# Basanos

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24956798.svg)](https://doi.org/10.5281/zenodo.24956798)

**Verification budgets and label fragility for paired comparisons of frozen prediction rules.**

*Basanos* (βάσανος) is the touchstone on which ancient assayers judged gold from a small streak: settling a question by examining only part of the evidence.

You have two frozen models, a baseline and one with an extra measurement, each giving a predicted probability for every participant in a fixed cohort. You want to know whether the extra measurement lowers the Brier score, and the reference outcomes are costly to check. `basanos` answers three practical questions:

1. **How many outcomes must be checked before the direction of the gain is settled?** A *paired certificate* bounds the gain over every possible value of the unchecked outcomes. It is valid for any checking order, so it can check the participants on whom the two models disagree most. A *disagreement-weighted statistical test* targets the same participants through random draws with known probabilities.
2. **Which method will be cheaper, before any outcome is checked?** Planning diagnostics use the predictions alone.
3. **How fragile is the result?** The *fragility count* is the fewest recorded-outcome errors that would reverse the gain. It can be compared with the number of labels a documented assay or instrument difference changes.

This is the reference implementation of the methods evaluated in H. M. Jamil, *How many outcomes must be checked to trust a small improvement? Verification cost and label fragility of incremental laboratory-panel gains in three cycles of the National Health and Nutrition Examination Survey* (preregistered at [osf.io/qgrvm](https://osf.io/qgrvm)). It is a research tool, not a validated clinical device.

## Install

```bash
pip install .            # from a clone of this repository
pip install .[test]      # with the test suite
```

Requires Python ≥ 3.9, NumPy and SciPy.

## Quick start

The numbers below are a toy illustration, not data.

```python
import numpy as np
import basanos as bs

p_base = np.array([0.10, 0.80, 0.30, 0.55, 0.20])   # frozen baseline probabilities
p_aug  = np.array([0.05, 0.90, 0.60, 0.40, 0.25])   # frozen augmented probabilities
m = bs.PairedBrier(p_base, p_aug)

# Before checking anything: the possible range of the gain and planning diagnostics
print(m.bounds(np.full(5, np.nan)))             # (lowest, highest) possible gain
print(bs.disagreement_concentration(m))         # share of participants carrying half the disagreement
print(bs.apriori_budget(m))                     # fewest checks with which any order could settle

# Live checking with the certificate, in targeted order
cert = m.certificate()
for unit in m.targeted_order():
    outcome = ...                                # obtain the reference outcome for participant `unit`
    cert.reveal(m.unit_labels[unit], outcome)
    if cert.status(delta=0.0) != "unresolved":
        break
print(cert.status(), cert.n_checked, cert.interval)
```

A live disagreement-weighted test works the same way:

```python
wt = bs.WeightedTest(m, delta=0.0, alpha=0.05, seed=1)
while True:
    i = wt.draw()
    outcome = ... if wt.needs_check(i) else None   # repeated draws reuse a known outcome
    if wt.update(i, outcome) != "unresolved":
        break
```

Replaying a weighted test that draws without replacement on known outcomes (for evaluation), optionally with a
predicted-variance design, unequal checking costs, or a census of the highest-disagreement units first:

```python
r = bs.weighted_wor_test(m, y, delta=0.0, alpha=0.05, runs=500, seed=1, design="predicted_variance")
np.median(r["checks"]), (r["decision"] == 1).mean()
cost = np.ones(m.n_units)                            # per-unit checking costs, if they differ
bs.certificate_cost(m, y, order=bs.cost_aware_order(m, cost), cost=cost)
```

Once every outcome is known:

```python
values = np.array([4.9, 5.4, 5.6, 5.0, 5.2])         # toy measured values defining the outcome
y = bs.relabel(values, 5.33, ">")                    # outcome as recorded
bs.fragility_count(m, y)                             # fewest outcome errors that reverse the gain
y_alt = bs.relabel(values, 5.33, ">", bs.multiplicative_shift(1.024))   # as another instrument would read
bs.assay_difference_check(m, y, y_alt)               # labels changed, gain under each labeling, exposure
```

## Running a verification study from the command line

Installing the package also installs the `basanos` command. Prepare a CSV with an identifier and the two frozen probabilities (default columns `id`, `p_base`, `p_aug`; add `--group-col` for multi-record review units), then:

```bash
basanos plan  pred.csv                                         # before any outcome is checked
basanos start pred.csv --session study.json --method certificate   # or --method weighted --seed N
basanos next  study.json                                       # whom to check next
basanos record study.json S041 1                               # record the outcome (comma-separated for groups)
basanos status study.json                                      # bounds or test state, decision
basanos report study.json --out report.md                      # report with the full audit trail
basanos verify study.json                                      # replay the session and check its integrity
basanos fragility pred.csv --outcomes y.csv --alt-col y_alt    # after every outcome is known
```

The session file holds the predictions (with the input file's SHA-256), the method, margin, level and seed, and every draw and recorded outcome with a timestamp. Each event is hash-chained to the one before it, so any later change to a recorded outcome is detected by `verify`. Status, report and verify always recompute the result from the event log. In certificate mode you may record participants in any order; `next` only suggests the targeted one. In weighted mode the tool draws participants from the seed and accepts outcomes only for the participant it drew, because the test's validity depends on following that design.

## What is in the package

| Function | Purpose |
|---|---|
| `PairedBrier(p_base, p_aug, groups=None, weights=None)` | The comparison. `groups` makes multi-record review units (e.g. a document). |
| `.bounds(y_known)`, `.trajectory(y, order)`, `.certificate()` | Exact bounds over all completions, the bound trajectory for an order, a live certificate. |
| `.targeted_order()` | Units in decreasing order of disagreement; narrows the bounds fastest. |
| `replay_certificate`, `replay_certificate_many`, `hindsight_budget` | Replay checking on known outcomes; the exact best possible order (MILP). |
| `apriori_budget`, `disagreement_concentration` | Planning before any outcome is checked. |
| `WeightedTest`, `replay_weighted_test` | Disagreement-weighted anytime-valid test (with replacement; budget = distinct participants). |
| `uniform_test_budgets` | Without-replacement betting confidence sequence under uniform random order. |
| `weighted_wor_test` | Weighted test drawing without replacement under any fixed sampling design (`"disagreement"`, `"predicted_variance"`, `"cost_aware"`, or custom weights), with optional costs and census; applies the certificate's bounds at every step. |
| `predicted_variance_weights`, `unit_rise` | Sampling weights from the predictions; per-unit realized contributions. |
| `certificate_cost`, `cost_aware_order` | Certificate budgets in cost units; ordering by disagreement per unit cost. |
| `fragility_count`, `error_widened_bounds` | Fragility to recorded-outcome errors. |
| `relabel`, `multiplicative_shift`, `linear_conversion`, `assay_difference_check` | Relabeling under documented assay differences. |
| `basanos` command (`basanos.cli`) | Session-based verification workflow with an audit trail (see above). |
| `prevalence_restricted_bounds` | Exact bounds when the number of positives is restricted to a range (statistical guarantee if the range is estimated). |

## Guarantees and their limits

* **Certificate:** exact and deterministic for the recorded outcomes, under any checking order. It says nothing about outcome errors; use `fragility_count` for that.
* **Statistical tests:** two-sided at level `alpha`. The uniform test requires uniform random order. The weighted tests require draws with the stated probabilities, fixed before any outcome is checked (a census must also be fixed in advance). The test suite checks wrong-direction error rates by simulation. `weighted_wor_test` replays the procedure on known outcomes; the command-line tool's live weighted mode still implements the with-replacement test.
* **Scope:** finite, fixed cohorts and frozen predictions. No population inference or clinical claim is implied.

## Tests

```bash
pytest
```

The suite checks the bounds, fragility counts and prevalence-restricted bounds against brute-force enumeration and linear programming. It checks the statistical tests' error rates by simulation. It also verifies that the package reproduces the engine used in the registered analysis exactly (`tests/fixtures/registered_engine.py`).

## Reproducing the paper

`reproduce/` contains the registered analysis notebook (it downloads the public NHANES files itself), the post hoc cells and notebooks (rounds 1–4), the simulation scripts (simulated data), the result tables of the runs reported in the paper, and the figure scripts. See `reproduce/README.md`, which maps each analysis to the script that produces it. `examples/tutorial_nhanes_iron.ipynb` applies the package from scratch to one NHANES cohort.

## Citation

See `CITATION.cff`.

## License

MIT.
