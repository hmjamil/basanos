import pandas as pd, numpy as np, matplotlib as mpl, matplotlib.pyplot as plt, sys
R = sys.argv[1]; OUT = sys.argv[2]
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = '#257de0', '#f47230', '#00b894', '#8a8a8a', '#191919', '#666666'
mpl.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': '#bdbdbd', 'axes.linewidth': 0.6,
    'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'grid.color': '#ececec',
    'grid.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})
def save(fig, name):
    for e in ('pdf', 'png'): fig.savefig(f'{OUT}/{name}.{e}')
    plt.close(fig)
CYC = {'2015-2016': '2015–16', '2017-2020': '2017–20', '2021-2023': '2021–23'}
FAM = {'F1': 'Iron', 'F2': 'Glycemia', 'F3': 'Albuminuria'}
ADD = {('F1', 1): '+ ferritin', ('F1', 2): '+ hsCRP', ('F2', 1): '+ fasting glucose', ('F2', 2): '+ insulin', ('F3', 1): '+ HbA1c', ('F3', 2): '+ hsCRP'}
def lab(r, nb=True): return f"{FAM[r.family]} {CYC[r.cycle]}, {ADD[(r.family, r.step)]}" + ('' if r.blind or not nb else ' *')
d = pd.read_csv(f'{R}/derived.csv'); a2 = pd.read_csv(f'{R}/A2_A2b_fragility.csv')
order = sorted(d.index, key=lambda i: (list(FAM).index(d.family[i]), d.cycle[i], d.step[i]))
d = d.loc[order].reset_index(drop=True)

# Figure 1: budgets
fig, ax = plt.subplots(figsize=(7.0, 0.34 * len(d) + 1.3))
for i, r in d.iterrows():
    y = len(d) - 1 - i; n = r.n
    ax.plot([r.cs_resid_p10 / n, r.cs_resid_p90 / n], [y - 0.17] * 2, color=ORANGE, lw=1.6, solid_capstyle='round')
    ax.plot(r.cs_resid_median / n, y - 0.17, 'o', ms=5, color=ORANGE, mec='white', mew=0.8, label='Statistical test, random review order' if i == 0 else None)
    ax.plot([r.det_random_p10 / n, r.det_random_p90 / n], [y + 0.17] * 2, color=GRAY, lw=1.6, solid_capstyle='round')
    ax.plot(r.det_random_median / n, y + 0.17, 'o', ms=5, color=GRAY, mec='white', mew=0.8, label='Certificate, random review order' if i == 0 else None)
    ax.plot([r.wcs_p10 / n, min(r.wcs_p90, n) / n], [y - 0.34] * 2, color=AQUA, lw=1.6, solid_capstyle='round')
    ax.plot(min(r.wcs_median, n) / n, y - 0.34, 's', ms=4.5, color=AQUA, mec='white', mew=0.8, label='Statistical test, disagreement-weighted draws (post hoc)' if i == 0 else None)
    ax.plot(r.det_disagreement / n, y, 'D', ms=5, color=BLUE, mec='white', mew=0.8, label='Certificate, targeted review order' if i == 0 else None)
    ax.plot(r.hindsight / n, y, '|', ms=9, mew=1.6, color=INK, label='Best possible order (hindsight)' if i == 0 else None)
for yb in (5.5, 11.5): ax.axhline(yb, color='#d8d8d8', lw=0.8)
ax.set_yticks(range(len(d))); ax.set_yticklabels([lab(r) for _, r in d.iterrows()][::-1], fontsize=7)
ax.set_xlim(0, 1.03); ax.set_xlabel('Outcomes reviewed before the claim is settled (fraction of the test cohort)')
ax.grid(axis='y', visible=False)
ax.legend(loc='upper center', bbox_to_anchor=(0.42, -0.1), ncol=2, fontsize=7)
save(fig, 'fig1_budgets')

# Figure 2: (A) certificate vs weighted test by standardized gain; (B) exploratory concentration
b = d[d.blind]
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw={'wspace': 0.42})
ax = axs[0]
cens = b.wcs_censored > 0
ax.scatter(b.z[~cens], b.R_weighted[~cens], s=34, color=BLUE, edgecolor='white', lw=0.8, zorder=3)
ax.scatter(b.z[cens], b.R_weighted[cens], s=34, color='white', edgecolor=BLUE, lw=1.3, zorder=3, label='Weighted test unresolved in most runs')
ax.axhline(1, color=INK2, lw=0.8, ls='--')
ax.text(18, 1.08, 'weighted test cheaper', fontsize=6.5, color=INK2, ha='right', va='bottom')
ax.text(18, 0.93, 'certificate cheaper', fontsize=6.5, color=INK2, ha='right', va='top')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(0.045, 20)
ax.set_xticks([0.1, 0.3, 1, 3, 10]); ax.set_xticklabels(['0.1', '0.3', '1', '3', '10'])
ax.set_yticks([0.5, 1, 2, 5, 10]); ax.set_yticklabels(['0.5', '1', '2', '5', '10'])
ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter()); ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
ax.set_xlabel('|Gain| in bootstrap standard errors'); ax.set_ylabel('Certificate budget ÷ weighted-test budget')
ax.set_title('A  Both methods targeted (post hoc)', loc='left', fontsize=8.5, color=INK)
ax.legend(loc='upper left', fontsize=6.5)
ax = axs[1]
big = b.z > 5
ax.scatter(b.conc50[~big], b.R_adaptive[~big], s=34, color=BLUE, edgecolor='white', lw=0.8, zorder=3, label='Small or moderate gain')
ax.scatter(b.conc50[big], b.R_adaptive[big], s=40, marker='D', color=ORANGE, edgecolor='white', lw=0.8, zorder=3, label='Large gain (fasting glucose)')
ax.axhline(1, color=INK2, lw=0.8, ls='--')
ax.set_yscale('log'); ax.set_yticks([0.125, 0.25, 0.5, 1, 2]); ax.set_yticklabels(['0.125', '0.25', '0.5', '1', '2'])
ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
ax.set_xlabel("Share of participants carrying half of\nthe models' disagreement")
ax.set_ylabel('Certificate budget ÷ uniform-test budget')
ax.set_xlim(0.03, 0.185); ax.set_title('B  Targeting vs uniform review (exploratory)', loc='left', fontsize=8.5, color=INK)
ax.legend(loc='lower right', fontsize=6.5)
save(fig, 'fig2_regimes')

# Figure 3: fragility
a = a2.merge(d[['family', 'cycle', 'step', 'z']], on=['family', 'cycle', 'step'])
a = a.loc[sorted(a.index, key=lambda i: (list(FAM).index(a.family[i]), a.cycle[i], a.step[i]))].reset_index(drop=True)
a['se'] = (a.boot_hi - a.boot_lo) / (2 * 1.96)
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.9), gridspec_kw={'wspace': 1.05, 'width_ratios': [1, 1.15]})
ax = axs[0]
for _, r in a.iterrows():
    col = BLUE if r.boot_significant else GRAY
    ax.plot(r.m_max + 1, r.k_star + 1, 'o' if r.blind else 's', ms=6, color=col if r.blind else 'white', mec=col, mew=1.3, zorder=3)
ax.plot([1, 200], [1, 200], color=INK2, lw=0.8, ls='--')
ax.text(150, 95, 'k* = m', fontsize=6.5, color=INK2, ha='right')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(2.5, 200); ax.set_ylim(1.5, 100)
ax.set_xlabel('Labels changed by a documented\nassay difference, m (+1)'); ax.set_ylabel('Label errors needed to overturn the gain, k* (+1)')
ax.set_title('A  Points below the line: k* ≤ m', loc='left', fontsize=8.5, color=INK)
ax.plot([], [], 'o', color=BLUE, label='Bootstrap interval excludes 0'); ax.plot([], [], 'o', color=GRAY, label='Interval includes 0')
ax.plot([], [], 's', color='white', mec=INK2, label='Non-blind cell'); ax.legend(fontsize=6.5, loc='upper center', bbox_to_anchor=(0.45, -0.3), ncol=1)
ax = axs[1]
for i, r in a.iterrows():
    y = len(a) - 1 - i
    ax.plot(r.gain / r.se, y, 'o', ms=4.5, color=BLUE if r.boot_significant else GRAY, zorder=3)
    for c in ('gain_up', 'gain_down', 'gain_method'):
        if pd.notna(r.get(c)):
            v = r[c] / r.se
            ax.plot(v, y, 'x', ms=5, mew=1.3, color=ORANGE, zorder=4)
for v in (-1.96, 1.96): ax.axvline(v, color='#cfcfcf', lw=0.8, ls=':')
ax.axvline(0, color=INK2, lw=0.8)
ax.set_xscale('symlog', linthresh=2); ax.set_xticks([-2, 0, 2, 5, 10]); ax.set_xticklabels(['−2', '0', '2', '5', '10'])
ax.set_yticks(range(len(a))); ax.set_yticklabels([lab(r) for _, r in a.iterrows()][::-1], fontsize=6.5); ax.grid(axis='y', visible=False)
for yb in (5.5, 11.5): ax.axhline(yb, color='#d8d8d8', lw=0.8)
ax.set_xlabel('Gain in standard-error units\n(dot: as recorded; ×: relabeled by assay difference)')
ax.set_title('B  Gains under documented assay differences', loc='left', fontsize=8.5, color=INK)
save(fig, 'fig3_fragility')

# Supplementary: A3 shared, A4 prevalence, A5 dev size
a3 = pd.read_csv(f'{R}/A3_shared.csv'); a3 = a3[a3.delta == 0].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(6.0, 0.36 * len(a3) + 1.1))
for i, r in a3.iterrows():
    y = len(a3) - 1 - i
    for p, col, mk, l in (('alternating', BLUE, 'o', 'Alternate between claims'), ('joint_width', ORANGE, 'D', 'Joint width reduction'),
                          ('joint_progress', AQUA, 's', 'Joint expected progress'), ('random_median', GRAY, 'o', 'Random order (median)')):
        ax.plot(r[p] / r.n, y, mk, ms=5.5, color=col, mec='white', mew=0.8, label=l if i == 0 else None)
    ax.plot(r.hindsight_joint / r.n, y, '|', ms=10, mew=1.6, color=INK, label='Best possible order (hindsight)' if i == 0 else None)
ax.set_yticks(range(len(a3))); ax.set_yticklabels([f"{FAM[f]} {CYC[c]}" + ('' if b else ' *') for f, c, b in zip(a3.family, a3.cycle, a3.blind)][::-1])
ax.set_xlim(0, 1.03); ax.set_xlabel('Reviews to settle both nested claims (fraction of test cohort)'); ax.grid(axis='y', visible=False)
ax.legend(loc='upper center', bbox_to_anchor=(0.45, -0.17), ncol=3, fontsize=6.5)
save(fig, 'figS1_shared')
a4 = pd.read_csv(f'{R}/A4_cardinality.csv'); a4 = a4[a4.delta == 0].copy()
a4 = a4.loc[sorted(a4.index, key=lambda i: (list(FAM).index(a4.family[i]), a4.cycle[i], a4.step[i]))].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(6.0, 0.27 * len(a4) + 1.1))
for i, r in a4.iterrows():
    y = len(a4) - 1 - i
    ax.plot([r.constrained / r.n, r.unconstrained / r.n], [y, y], color='#d0d0d0', lw=1.2)
    ax.plot(r.unconstrained / r.n, y, 'o', ms=5.5, color=BLUE, mec='white', mew=0.8, label='Every possible outcome allowed' if i == 0 else None)
    ax.plot(r.constrained / r.n, y, 'D', ms=5, color=ORANGE, mec='white', mew=0.8, label='Prevalence restricted (95%)' if i == 0 else None)
ax.set_yticks(range(len(a4))); ax.set_yticklabels([lab(r) for _, r in a4.iterrows()][::-1], fontsize=7); ax.set_xlim(0, 1.03)
for yb in (5.5, 11.5): ax.axhline(yb, color='#d8d8d8', lw=0.8)
ax.set_xlabel('Reviews needed, targeted order (fraction of test cohort)'); ax.grid(axis='y', visible=False)
ax.legend(loc='upper center', bbox_to_anchor=(0.4, -0.1), ncol=2, fontsize=7)
save(fig, 'figS2_prevalence')
f2 = pd.read_csv(f'{R}/A5_A2_dev250.csv')
m5 = a2[['family', 'cycle', 'step', 'gain', 'k_star']].merge(f2[['family', 'cycle', 'step', 'gain', 'k_star', 'boot_significant']], on=['family', 'cycle', 'step'], suffixes=('_full', '_250'))
fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.0), gridspec_kw={'wspace': 0.45})
ax = axs[0]; ax.plot(m5.k_star_full + 1, m5.k_star_250 + 1, 'o', ms=5.5, color=BLUE, mec='white', mew=0.8)
ax.plot([1.5, 100], [1.5, 100], color=INK2, lw=0.8, ls='--'); ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel('k* + 1, full development set'); ax.set_ylabel('k* + 1, 250-participant development set')
ax.set_title('A  Fragility', loc='left', fontsize=8.5, color=INK)
ax = axs[1]; ax.axhline(0, color=INK2, lw=0.8); ax.axvline(0, color=INK2, lw=0.8)
ax.plot(m5.gain_full, m5.gain_250, 'o', ms=5.5, color=BLUE, mec='white', mew=0.8)
ax.set_xscale('symlog', linthresh=1e-3); ax.set_yscale('symlog', linthresh=1e-3)
ax.set_xlabel('Gain, full development set'); ax.set_ylabel('Gain, 250-participant development set')
ax.set_title('B  Gain (points off-diagonal quadrants: sign reversed)', loc='left', fontsize=8.5, color=INK)
save(fig, 'figS3_devsize')
print('ok')
