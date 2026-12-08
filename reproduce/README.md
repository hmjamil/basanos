# Reproducing the paper

All data are public NHANES files; every notebook downloads them from CDC itself. The `results/` folder holds the
outputs of the runs reported in the paper, so the figures can be redrawn without rerunning anything.

## 1. Registered analysis (osf.io/qgrvm, protocol version 0.2)

Open `registered_analysis.ipynb` in Colab (or Jupyter) and run all cells. It is the notebook specified by the
preregistration and embeds the engine that `basanos` reimplements (`tests/test_registered_equivalence.py` checks that
the two agree). It writes the frozen test predictions with a SHA-256 checksum before any test outcome is used; the
registered run produced `0d4ddeb802eb0cba5db738574ab6399a697e911f35278d2b70595b23f352383e`. The final cell downloads
`hemascope_registered_results.zip`, whose contents are in `results/registered/`.

## 2. Post hoc analyses (not in the protocol; reported as post hoc in the paper)

Every post hoc notebook verifies the frozen-prediction checksum before doing anything and reuses the registered
predictions without refitting (except the refit bootstrap, which refits on purpose). Outputs are in `results/posthoc/`.

| Step | How to run | Output | Analysis in the paper |
|---|---|---|---|
| Round 1 | Paste `posthoc_weighted_comparator_cell.py` and `posthoc_lp_tolerance_cell.py` as new cells at the end of the registered notebook, same session | `posthoc_weighted_cs.csv`, `lp_check_tight.csv` | Disagreement-weighted test drawn with replacement; tight-tolerance LP check |
| Round 2 | `posthoc_round2.ipynb`, fresh session; upload `hemascope_registered_results.zip` | `posthoc2_*.csv` | Error-level sensitivity; weighted test without replacement; random reclassification within the assay band; Holm-adjusted bootstrap p-values |
| Round 3 | `posthoc_round3.ipynb`, same procedure | `posthoc3_*.csv` | Census-then-sample hybrid; refit bootstrap |
| Round 4 | `posthoc_round4.ipynb`, same procedure | `posthoc4_design_cost.csv` | Predicted-variance sampling design; unequal costs (simulated costs on the NHANES claims) |
| Round 5 | `posthoc_round5.ipynb`, same procedure | `posthoc5_constrained_fragility.csv` | Fragility constrained to the symmetric assay band |
| Round 6 | `posthoc_round6.ipynb`, same procedure | `posthoc6_A_scenario_fragility.csv`, `posthoc6_B_refit_bootstrap_2000.csv` | Fragility constrained to the participants reclassified by the documented scenarios; refit bootstrap with 2,000 resamples and add-one p-values (supersedes the round-3 refit results) |

Approximate run times on a standard Colab CPU: round 1, 20–40 minutes; round 2, about 10 minutes; round 3, 10–30
minutes (500 model refits per cohort); round 4, a few minutes; round 5, a few minutes (mostly the NHANES download).

## 3. Simulations (simulated data, not NHANES)

Run from `simulations/` with `basanos` installed. Each script is seeded and reproduces the CSV files in the folder.

| Script | Output | Analysis in the paper |
|---|---|---|
| `sim_validity.py` | printed rates | Wrong-direction rates of the uniform and without-replacement weighted tests at α = 0.01, 0.05, 0.20 |
| `sim_validity_general.py` | printed rates | Error control with arbitrary fixed sampling weights and unequal costs |
| `sim_validity_wr.py` | printed rates | Error control of the with-replacement weighted test, margin just below, just above, or at the true gain (about 3 min) |
| `sim_regime.py` | `sim_regime.csv` | Simulated regimes (2,000 comparisons) |
| `sim_design_cost.py` | `sim_design_cost.csv` | Sampling designs, census hybrid and unequal costs (1,500 comparisons) |

Supplementary Tables S1 and S2: `python make_tables_supplement.py results` (writes the LaTeX table rows and a CSV
of the merged values).

## 4. Figures

```bash
python build_derived.py results/registered        # rebuilds results/registered/derived.csv (needs posthoc_weighted_cs.csv copied there)
python make_figures.py results/registered figures  # registered-analysis figures and the round-1 comparator
python make_figures_posthoc.py results simulations figures   # post hoc and simulation figures
```

`make_figures_posthoc.py` draws the figures for the without-replacement test and random reclassification, the
simulated regimes, the hybrid and refit bootstrap, and the sampling designs and costs.
