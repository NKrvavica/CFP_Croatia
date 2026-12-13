# -*- coding: utf-8 -*-
"""
step2e_figure_S2_selected_pairs.py

Figure S2 of the Supplement: daily rainfall P and daily maximum surge S with
the pairs selected for the joint probability (CEP) at four locations, the two
with the highest CEP and the two with the highest compound hazard index H.

The selection is the same as in step2_copula_jrp.py: days on which both
drivers exceed their Q_SEL quantile, declustered to one day per run of
consecutive days (largest sum of ranks); the selection quantile is lowered in
steps of 0.01 down to Q_SEL_MIN if fewer than N_MIN pairs remain.

Each panel shows all paired days (grey), the selected pairs (blue) and the
selection quantiles (dashed), with the number of pairs, Kendall tau within the
pairs, CEP and H of the location.

Inputs
    processed_data/Step1/paired_daily_P_S_1981_2023.csv (not distributed)
    processed_data/Step6/composite_index.csv
Output
    figures/Figure_S2.png


"""

import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

# Repository root: this script lives in <root>/code
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# =============================================================================
# INPUTS
# =============================================================================
STEP1_DIR = os.path.join(ROOT, 'processed_data', 'Step1')
STEP6_DIR = os.path.join(ROOT, 'processed_data', 'Step6')
FIG_DIR = os.path.join(ROOT, 'figures')
PERIOD = (1981, 2023)
# two highest CEP (Supetar, Rovinj) and two highest H (Rijeka, Cres)
LOCATIONS = ['Supetar', 'Rovinj', 'Rijeka', 'Cres']
GROUP = {'Supetar': 'highest CEP', 'Rovinj': 'highest CEP',
         'Rijeka': 'highest H', 'Cres': 'highest H'}
Q_SEL = 0.95
Q_SEL_MIN = 0.90
N_MIN = 20
MASK = {'Skradin': [('1987-12-01', '1988-02-29')]}
DPI = 300
FONT_SIZE = 9

plt.rcParams.update({'font.family': 'sans-serif', 'font.size': FONT_SIZE})


# =============================================================================
# FUNCTIONS (selection identical to step2_copula_jrp.py)
# =============================================================================
def select_pairs(P, S):
    rank = stats.rankdata(P) + stats.rankdata(S)
    for q in np.arange(Q_SEL, Q_SEL_MIN - 1e-9, -0.01):
        pt, st = np.quantile(P, q), np.quantile(S, q)
        idx = np.flatnonzero((P > pt) & (S > st))
        if len(idx) == 0:
            continue
        groups = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        keep = np.array([g[np.argmax(rank[g])] for g in groups])
        if len(keep) >= N_MIN:
            break
    return keep, pt, st, q


# =============================================================================
# MAIN
# =============================================================================
p0, p1 = PERIOD
D = pd.read_csv(os.path.join(STEP1_DIR, f'paired_daily_P_S_{p0}_{p1}.csv'), parse_dates=['date'])
R = pd.read_csv(os.path.join(STEP6_DIR, 'composite_index.csv')).set_index('location')

fig, axes = plt.subplots(2, 2, figsize=(7.5, 6.5))
for k, (ax, loc) in enumerate(zip(axes.ravel(), LOCATIONS)):
    g = D[D.location == loc].sort_values('date').reset_index(drop=True)
    for a, b in MASK.get(loc, []):
        g.loc[(g.date >= a) & (g.date <= b), ['P_mm', 'S_m']] = np.nan
    g = g.dropna(subset=['P_mm', 'S_m']).reset_index(drop=True)
    P, S = g.P_mm.values, g.S_m.values
    keep, pt, st, qs = select_pairs(P, S)
    tau = stats.kendalltau(P[keep], S[keep])[0]
    cep, h = R.loc[loc, 'CEP_pct'], R.loc[loc, 'H']

    ax.scatter(P, S, s=2, c='0.75', lw=0, rasterized=True, label='all days')
    ax.scatter(P[keep], S[keep], s=9, c='#1f6fb4', lw=0, label=f'selected pairs (q > {qs:.2f})')
    ax.axvline(pt, color='#1f6fb4', ls='--', lw=0.8)
    ax.axhline(st, color='#1f6fb4', ls='--', lw=0.8)
    ax.set_xlim(left=0)
    ax.set_title(f'({chr(97 + k)}) {loc}, {GROUP[loc]}', loc='left', fontsize=FONT_SIZE)
    ax.text(0.97, 0.04, f'n = {len(keep)}, τ = {tau:.2f}\nCEP = {cep:.1f} % per year\nH = {h:.2f}',
            transform=ax.transAxes, ha='right', va='bottom', fontsize=FONT_SIZE - 1,
            bbox=dict(fc='white', ec='none', alpha=0.8, pad=1.5))
    if k >= 2:
        ax.set_xlabel('Daily rainfall P (mm)')
    if k % 2 == 0:
        ax.set_ylabel('Daily maximum surge S (m)')
    print(loc, len(keep), round(pt, 1), round(st, 3), round(tau, 3), round(cep, 2), round(h, 2))

h, l = axes[0, 0].get_legend_handles_labels()
l[1] = 'selected pairs (both above the 0.95 quantile)'
fig.legend(h, l, loc='lower center', ncol=2, frameon=False, fontsize=FONT_SIZE - 1, markerscale=1.5)
fig.tight_layout(rect=(0, 0.05, 1, 1))
os.makedirs(FIG_DIR, exist_ok=True)
fig.savefig(os.path.join(FIG_DIR, 'Figure_S2.png'), dpi=DPI, bbox_inches='tight', pad_inches=0.05)
plt.close(fig)
