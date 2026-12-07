# --- Post hoc verification (log in the deviations log): LP check with tightened solver tolerances ---
# Paste as a new cell at the END of HemaScope_registered_analysis.ipynb and run it after all other cells.
# If the Colab session has ended, re-run all cells first (the analysis is deterministic and reproduces the
# same frozen probabilities; compare RUNLOG['frozen_sha256'] with the earlier value
# 0d4ddeb802eb0cba5db738574ab6399a697e911f35278d2b70595b23f352383e).
print('frozen sha256 matches earlier run:',
      RUNLOG['frozen_sha256'] == '0d4ddeb802eb0cba5db738574ab6399a697e911f35278d2b70595b23f352383e')
tight = dict(presolve=False, primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10)
lp2 = []
for fam in FAMILIES:
    k = min([kk for kk in CLAIMS if kk[0] == fam and kk[2] == 1], key=lambda kk: CLAIMS[kk].G)
    cl = CLAIMS[k]; o = order_disagreement(cl); L, U = cl.trajectory(o)
    rec_of_unit = np.empty(cl.G, int); rec_of_unit[cl.unit] = np.arange(cl.G)
    revealed = np.zeros(cl.G, bool); worst = 0.0
    const = float((cl.alpha * cl.c).sum()); w = cl.alpha * cl.s
    for t in range(cl.G + 1):
        if t > 0: revealed[rec_of_unit[o[t - 1]]] = True
        lb = np.where(revealed, cl.y, 0); ub = np.where(revealed, cl.y, 1)
        lo = linprog(w, bounds=list(zip(lb, ub)), method='highs-ds', options=tight).fun + const
        hi = -linprog(-w, bounds=list(zip(lb, ub)), method='highs-ds', options=tight).fun + const
        worst = max(worst, abs(lo - L[t]), abs(hi - U[t]))
    lp2.append(dict(claim=cl.name, steps=cl.G + 1, max_abs_discrepancy_tight=worst))
LP2 = pd.DataFrame(lp2); LP2.to_csv(f'{OUT}/lp_check_tight.csv', index=False); print(LP2.to_string())
try:
    from google.colab import files; files.download(f'{OUT}/lp_check_tight.csv')
except ImportError:
    pass
