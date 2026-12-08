"""Figures for the post hoc analyses (Figs. 7-10 of the manuscript).

Usage: python make_figures_posthoc.py [results-folder=results] [simulations-folder=simulations] [output-folder=figures]
Needs results/registered/derived.csv, the round 2-4 CSVs in results/posthoc/, and sim_regime.csv and
sim_design_cost.csv written by the scripts in simulations/ (simulated data).
"""
import os, sys
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
R = sys.argv[1] if len(sys.argv) > 1 else 'results'
S = sys.argv[2] if len(sys.argv) > 2 else 'simulations'
OUT = sys.argv[3] if len(sys.argv) > 3 else 'figures'
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = '#257de0', '#f47230', '#00b894', '#8a8a8a', '#191919', '#666666'
mpl.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': '#bdbdbd', 'axes.linewidth': 0.6,
    'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'grid.color': '#ececec',
    'grid.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})
DERIVED = f'{R}/registered/derived.csv'; PH = f'{R}/posthoc'

# -------------------- Figure 7: without-replacement weighted test and random reclassification
d = pd.read_csv(DERIVED); d0 = d[(d.delta == 0) & d.blind]
B = pd.read_csv(f'{PH}/posthoc2_B_wor_weighted.csv'); C = pd.read_csv(f'{PH}/posthoc2_C_band_relabel.csv')
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.2), gridspec_kw={'wspace': 0.38})
ax = axs[0]
for a, col, mk, lbl in ((0.01, GRAY, 'v', 'error level 0.01'), (0.05, BLUE, 'o', 'error level 0.05'), (0.20, ORANGE, '^', 'error level 0.20')):
    x = B[(B.delta == 0) & (B.alpha == a) & B.blind].merge(d0[['claim', 'det_disagreement', 'z']], on='claim')
    ax.scatter(x.z.abs(), x.det_disagreement / x.wor_median, s=22, marker=mk, color=col, edgecolor='white', lw=0.5, label=lbl, zorder=3)
ax.axhline(1, ls='--', color=GRAY, lw=0.8); ax.axvline(1, ls=':', color='#bbbbbb', lw=0.8)
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xticks([0.1, 0.3, 1, 3, 10]); ax.set_xticklabels(['0.1', '0.3', '1', '3', '10'])
ax.set_yticks([0.5, 1, 2, 5, 10, 20]); ax.set_yticklabels(['0.5', '1', '2', '5', '10', '20']); ax.minorticks_off()
ax.text(0.05, 1.08, 'weighted test cheaper', fontsize=7, color=INK2); ax.text(0.05, 0.86, 'certificate cheaper', fontsize=7, color=INK2, va='top')
ax.set_xlabel('|Gain| in bootstrap standard errors'); ax.set_ylabel('Certificate budget ÷ weighted-test budget')
ax.set_title('A  Weighted test without replacement (post hoc)', loc='left', fontsize=8.5)
ax.legend(loc='upper left', fontsize=7)
ax = axs[1]
c = C[C.blind].merge(d0[['claim', 'z', 'boot_significant', 'k_star', 'm_max']], on='claim')
for sig, col, lbl in ((True, BLUE, 'Bootstrap interval excludes 0'), (False, GRAY, 'Interval includes 0')):
    s = c[c.boot_significant == sig]
    ax.scatter(s.z.abs(), 100 * s.p_reversal, s=24, color=col, edgecolor='white', lw=0.5, label=lbl, zorder=3)
    f = s[s.k_star <= s.m_max]
    ax.scatter(f.z.abs(), 100 * f.p_reversal, s=60, facecolor='none', edgecolor=ORANGE, lw=1.0, zorder=4,
               label='k* ≤ m' if sig else None)
ax.set_xscale('log'); ax.set_xticks([0.1, 0.3, 1, 3, 10]); ax.set_xticklabels(['0.1', '0.3', '1', '3', '10']); ax.minorticks_off()
ax.set_ylim(-2, 40); ax.set_xlabel('|Gain| in bootstrap standard errors'); ax.set_ylabel('Sign reversals (% of 10,000 draws)')
ax.set_title('B  Random reclassification within the assay band', loc='left', fontsize=8.5)
ax.legend(loc='upper right', fontsize=7)
for e in ('pdf', 'png'): fig.savefig(f'{OUT}/fig7_posthoc2.{e}')

plt.close('all')

# -------------------- Figure 8: simulated regimes
s = pd.read_csv(f'{S}/sim_regime.csv'); s['az'] = s.z.abs().clip(lower=0.02)
d = pd.read_csv(DERIVED); d = d[(d.delta == 0) & d.blind]
B = pd.read_csv(f'{PH}/posthoc2_B_wor_weighted.csv'); B = B[(B.delta == 0) & (B.alpha == 0.05)]
d = d.merge(B[['claim', 'wor_median']], on='claim'); d['az'] = d.z.abs().clip(lower=0.02)
conc = s.conc50 < 0.05
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw={'wspace': 0.36})
ax = axs[0]
ax.scatter(s.az[~conc], s.cert[~conc] / s.weighted[~conc], s=4, color=ORANGE, alpha=0.35, lw=0, label='Simulated, diffuse disagreement')
ax.scatter(s.az[conc], s.cert[conc] / s.weighted[conc], s=4, color=AQUA, alpha=0.45, lw=0, label='Simulated, concentrated disagreement')
ax.scatter(d.az, d.det_disagreement / d.wor_median, s=26, marker='D', color=INK, edgecolor='white', lw=0.6, label='NHANES blind claims', zorder=4)
ax.axhline(1, ls='--', color=GRAY, lw=0.8); ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xticks([0.03, 0.1, 0.3, 1, 3, 10]); ax.set_xticklabels(['0.03', '0.1', '0.3', '1', '3', '10'])
ax.set_yticks([0.5, 1, 2, 5, 10, 20, 40]); ax.set_yticklabels(['0.5', '1', '2', '5', '10', '20', '40']); ax.minorticks_off()
ax.set_ylim(0.4, 45); ax.set_xlabel('|Gain| in standard errors'); ax.set_ylabel('Certificate budget ÷ weighted-test budget')
ax.set_title('A  Targeted certificate vs weighted test', loc='left', fontsize=8.5)
lg = ax.legend(loc='upper left', fontsize=6.8, markerscale=2.2)
ax = axs[1]
ax.scatter(s.conc50, s.cert / s.uniform, s=4, color=GRAY, alpha=0.35, lw=0, label='Simulated')
ax.scatter(d.conc50, d.det_disagreement / d.cs_resid_median, s=26, marker='D', color=INK, edgecolor='white', lw=0.6, label='NHANES blind claims', zorder=4)
ax.axhline(1, ls='--', color=GRAY, lw=0.8); ax.set_yscale('log')
ax.set_yticks([0.01, 0.03, 0.1, 0.3, 1, 2]); ax.set_yticklabels(['0.01', '0.03', '0.1', '0.3', '1', '2']); ax.minorticks_off()
ax.set_xlabel("Share of participants carrying half of\nthe two models' disagreement"); ax.set_ylabel('Certificate budget ÷ uniform-test budget')
ax.set_title('B  Targeted certificate vs uniform test', loc='left', fontsize=8.5)
ax.legend(loc='lower right', fontsize=6.8, markerscale=2.2)
for e in ('pdf', 'png'): fig.savefig(f'{OUT}/fig8_regimes_sim.{e}')

plt.close('all')

# -------------------- Figure 9: census hybrid and refit bootstrap
CYC = {'2015-2016': '2015–16', '2017-2020': '2017–20', '2021-2023': '2021–23'}; FAM = {'F1': 'Iron', 'F2': 'Glycemia', 'F3': 'Albuminuria'}
ADD = {('F1', 1): '+ ferritin', ('F1', 2): '+ hsCRP', ('F2', 1): '+ fasting glucose', ('F2', 2): '+ insulin', ('F3', 1): '+ HbA1c', ('F3', 2): '+ hsCRP'}
d = pd.read_csv(DERIVED); d = d[(d.delta == 0) & d.blind]
d = d.loc[sorted(d.index, key=lambda i: (list(FAM).index(d.family[i]), d.cycle[i], d.step[i]))].reset_index(drop=True)
lab = [f"{FAM[r.family]} {CYC[r.cycle]}, {ADD[(r.family, r.step)]}" for _, r in d.iterrows()]
H = pd.read_csv(f'{PH}/posthoc3_hybrid.csv'); R = pd.read_csv(f'{PH}/posthoc6_B_refit_bootstrap_2000.csv')  # round 6: 2,000 refits (round 3 used 500)
fig, axs = plt.subplots(1, 2, figsize=(7.6, 4.6), gridspec_kw={'wspace': 0.08}, sharey=True)
ax = axs[0]; Y = np.arange(len(d))[::-1]
for (i, r), y in zip(d.iterrows(), Y):
    n = r.n
    ax.plot(r.det_disagreement / n, y, 'D', ms=5, color=BLUE, mec='white', mew=0.7, label='Targeted certificate' if i == 0 else None)
    h = H[H.claim == r.claim].set_index('census')['median']
    ax.plot(h[0.0] / n, y, 'o', ms=4.5, color=GRAY, mec='white', mew=0.6, label='Weighted test, no census' if i == 0 else None)
    ax.plot(h[0.05] / n, y, 's', ms=4.5, color=AQUA, mec='white', mew=0.6, label='Hybrid, 5% census' if i == 0 else None)
    ax.plot(h[0.10] / n, y, '^', ms=4.5, color=ORANGE, mec='white', mew=0.6, label='Hybrid, 10% census' if i == 0 else None)
for yb in (Y[3] - 0.5, Y[9] - 0.5): ax.axhline(yb, color='#d8d8d8', lw=0.8)
ax.set_yticks(Y); ax.set_yticklabels(lab, fontsize=7); ax.grid(axis='y', visible=False)
ax.set_xlim(0, 1.02); ax.set_xlabel('Checks before the claim is settled\n(fraction of the test cohort; medians over 500 runs)')
ax.set_title('A  Census-then-sample hybrid', loc='left', fontsize=8.5)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=7)
ax = axs[1]
for (i, r), y in zip(d.iterrows(), Y):
    s = r.boot_hi - r.boot_lo; sc = max(abs(r.boot_lo), abs(r.boot_hi))
    j = R[(R.claim == r.claim) & (R.source == 'joint')].iloc[0]
    # plot in units of the registered (test-only) interval half-width so all claims share an axis
    hw = (r.boot_hi - r.boot_lo) / 2
    ax.plot([r.boot_lo / hw, r.boot_hi / hw], [y + 0.15] * 2, color=GRAY, lw=1.6, solid_capstyle='round', label='Test resampling only (registered)' if i == 0 else None)
    lo, hi = np.clip([j.lo / hw, j.hi / hw], -12, 12)
    ax.plot([lo, hi], [y - 0.15] * 2, color=BLUE, lw=1.6, solid_capstyle='round', label='Refitting and test resampling' if i == 0 else None)
    if j.lo / hw < -12: ax.annotate('', xy=(-12.4, y - 0.15), xytext=(-11.5, y - 0.15), arrowprops=dict(arrowstyle='->', color=BLUE, lw=1))
    if j.hi / hw > 12: ax.annotate('', xy=(12.4, y - 0.15), xytext=(11.5, y - 0.15), arrowprops=dict(arrowstyle='->', color=BLUE, lw=1))
    ax.plot(r.gain / hw, y, '|', ms=7, color=INK)
for yb in (Y[3] - 0.5, Y[9] - 0.5): ax.axhline(yb, color='#d8d8d8', lw=0.8)
ax.axvline(0, color=INK2, lw=0.8); ax.set_xlim(-12.6, 12.6); ax.grid(axis='y', visible=False)
ax.set_xlabel('95% interval for the gain, in units of the\nregistered interval half-width (tick: observed gain)')
ax.set_title('B  Refit bootstrap', loc='left', fontsize=8.5)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=1, fontsize=7)
for e in ('pdf', 'png'): fig.savefig(f'{OUT}/fig9_hybrid_refit.{e}')

plt.close('all')

# -------------------- Figure 10: sampling design and unequal costs
s = pd.read_csv(f'{S}/sim_design_cost.csv'); s['az'] = s.z.abs().clip(lower=0.02)
P = pd.read_csv(f'{PH}/posthoc4_design_cost.csv'); d = pd.read_csv(DERIVED); d = d[d.delta == 0]
P = P.merge(d[['claim', 'z']], on='claim'); P = P[P.blind]; P['az'] = P.z.abs().clip(lower=0.02)
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw={'wspace': 0.36, 'width_ratios': [1.25, 1]})
ax = axs[0]
ax.scatter(s.az, s.cert / s.pv, s=4, color=AQUA, alpha=0.35, lw=0, label='Simulated comparisons')
ax.scatter(P.az, P.cert / P.pv_median, s=26, marker='D', color=INK, edgecolor='white', lw=0.6, label='NHANES blind claims', zorder=4)
ax.axhline(1, ls='--', color=GRAY, lw=0.8); ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xticks([0.03, 0.1, 0.3, 1, 3, 10]); ax.set_xticklabels(['0.03', '0.1', '0.3', '1', '3', '10'])
ax.set_yticks([0.5, 1, 2, 5, 10]); ax.set_yticklabels(['0.5', '1', '2', '5', '10']); ax.minorticks_off(); ax.set_ylim(0.4, 14)
ax.set_xlabel('|Gain| in standard errors'); ax.set_ylabel('Certificate budget ÷ predicted-variance test budget')
ax.set_title('A  Better-designed weighted test', loc='left', fontsize=8.5); ax.legend(loc='upper left', fontsize=7, markerscale=2)
ax = axs[1]
groups = [('Certificate', 'indep_cert_aware', 'indep_cert_blind', 'cost_cert_aware', 'cost_cert_blind'),
          ('Weighted test', 'indep_wtd_aware', 'indep_wtd_blind', 'cost_wtd_aware', 'cost_wtd_blind')]
pos = 0
for gname, sa, sb, na, nb in groups:
    for lab, col, rr in (('independent', BLUE, s[sa] / s[sb]), ('rising with disagreement', ORANGE, s[sa.replace('indep', 'corr')] / s[sb.replace('indep', 'corr')])):
        bp = ax.boxplot(100 * (1 - rr), positions=[pos], widths=0.55, showfliers=False, patch_artist=True,
                        medianprops=dict(color=INK, lw=1), boxprops=dict(facecolor=col, alpha=0.35, edgecolor=col), whiskerprops=dict(color=col), capprops=dict(color=col))
        if lab == 'independent':
            ax.scatter(np.full(len(P), pos) + np.random.default_rng(1).uniform(-0.12, 0.12, len(P)), 100 * (1 - P[na] / P[nb]), s=14, marker='D', color=INK, edgecolor='white', lw=0.4, zorder=4)
        pos += 1
    pos += 0.6
ax.axhline(0, color=GRAY, lw=0.8, ls='--')
ax.set_xticks([0.5, 3.1]); ax.set_xticklabels(['Certificate', 'Weighted test']); ax.grid(axis='x', visible=False)
ax.set_ylabel('Cost saved by cost-aware ordering (%)')
ax.set_title('B  Unequal checking costs', loc='left', fontsize=8.5)
ax.legend(handles=[Patch(facecolor=BLUE, alpha=0.35, edgecolor=BLUE, label='Simulated, costs independent'),
                   Patch(facecolor=ORANGE, alpha=0.35, edgecolor=ORANGE, label='Simulated, costs rise with disagreement'),
                   Line2D([], [], marker='D', ls='', color=INK, label='NHANES, simulated independent costs')], loc='lower left', fontsize=6.5)
ax.set_ylim(-45, 45)
for e in ('pdf', 'png'): fig.savefig(f'{OUT}/fig10_design_cost.{e}')

plt.close('all')
