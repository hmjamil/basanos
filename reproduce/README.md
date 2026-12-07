# Reproducing the paper

All data are public NHANES files; the notebook downloads them from CDC itself.

1. **Registered analysis.** Open `registered_analysis.ipynb` in Colab (or Jupyter) and run all cells. It is the notebook specified by the preregistration (osf.io/qgrvm, protocol version 0.2) and embeds the engine that `basanos` reimplements; `tests/test_registered_equivalence.py` checks that the two agree. It writes the frozen test predictions with a SHA-256 checksum before any test outcome is used. The registered run produced
   `0d4ddeb802eb0cba5db738574ab6399a697e911f35278d2b70595b23f352383e`. The final cell downloads `hemascope_registered_results.zip`.
2. **Post hoc analyses** (not in the protocol; reported as post hoc in the paper). In the same session, paste and run `posthoc_weighted_comparator_cell.py` and `posthoc_lp_tolerance_cell.py` as new cells. The second confirms that the frozen-prediction checksum matches the registered run.
3. **Figures.** Unzip the results into a folder, add `posthoc_weighted_cs.csv` to it, then run
   `python build_derived.py <results-folder>` followed by `python make_figures.py <results-folder> <output-folder>`.

Run times on a standard Colab CPU: about 3 minutes for step 1 and 20–40 minutes for the weighted comparator.
