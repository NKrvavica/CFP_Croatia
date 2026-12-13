# -*- coding: utf-8 -*-
"""
step8b_figure_S6_hazard_exposure.py

Figure S6 of the Supplement: compound hazard index H against the scaled
exposure E~ = E / P95(E) on a logarithmic axis, one point per location, with
dashed isolines of CFP (geometric mean of the percentile ranks of H and E).

Input
    processed_data/Step6/composite_index.csv (step6_composite_index.py)
Output
    figures/Figure_S6.png


"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.ticker import FixedLocator, NullLocator

# Repository root: this script lives in <root>/code
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# =============================================================================
# INPUTS
# =============================================================================
BASE = os.path.join(ROOT, 'processed_data')
COMPOSITE_FILE = os.path.join(BASE, 'Step6', 'composite_index.csv')
OUT_FILES = [os.path.join(ROOT, 'figures', 'Figure_S6.png')]
CFP_ISOLINES = [0.2, 0.4, 0.6, 0.8]   # dashed isolines of CFP (main variant, ranks)
W_EXP = 0.5                           # weight of E in CFP, as in step6_composite_index.py
FIGSIZE = (7.2, 4.4)                         # NHESS full page width, inches
FONT_SIZES = (9, 8, 7)                       # base, annotation, ticks (pt)
DPI = 400

# display names with diacritics
NAMES = {'Porec': 'Poreč', 'Mali_Losinj': 'Mali Lošinj', 'Sibenik': 'Šibenik',
         'Komiza': 'Komiža', 'Korcula': 'Korčula', 'Ploce': 'Ploče'}
# regions: colour (colour-blind safe, Okabe-Ito) and marker shape
REG_STYLE = {'Istria':     ('#0072B2', 'o'),
             'Kvarner':    ('#D55E00', 's'),
             'N Dalmatia': ('#009E73', '^'),
             'C Dalmatia': ('#CC79A7', 'D'),
             'S Dalmatia': ('#7A5C00', 'v')}
REG_LABEL = {'Istria': 'Istria', 'Kvarner': 'Kvarner', 'N Dalmatia': 'northern Dalmatia',
             'C Dalmatia': 'central Dalmatia', 'S Dalmatia': 'southern Dalmatia'}
# label offsets in points (dx, dy); default (4, 0) to the right
LABEL_OFFSET = {'Zadar': (-5, 0), 'Split': (-5, 0), 'Rijeka': (-5, 0),
                'Korcula': (4, 3), 'Rab': (4, -3), 'Umag': (-5, 0), 'Pula': (-5, 0),
                'Skradin': (4, 4)}

# =============================================================================
# FIGURE
# =============================================================================
R = pd.read_csv(COMPOSITE_FILE)
R = R[R['CFP'].notna()]
R['nE'] = R['E'] / np.percentile(R['E'], 95)   # E~ (composite_index.csv nE holds ranks)
x, y = R['nE'].values, R['H'].values

b, a, t = FONT_SIZES
plt.rcParams.update({'font.size': b, 'axes.labelsize': b, 'legend.fontsize': a,
                     'xtick.labelsize': t, 'ytick.labelsize': t,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'xtick.direction': 'out', 'ytick.direction': 'out',
                     'legend.frameon': False, 'savefig.dpi': DPI,
                     'savefig.bbox': 'tight'})
fig, ax = plt.subplots(figsize=FIGSIZE)
ax.set_xscale('log')
xlim = (0.015, 2.0)
ylim = (0.45, 1.0)
ax.set_xlim(*xlim)
ax.set_ylim(*ylim)

# CFP isolines of the main variant, CFP = rH^(1-w) * rE^w with percentile ranks
# r = rank / N. Between the locations the percentile rank is interpolated
# linearly, so the isolines are approximate between data points.
def prank(v, data):
    d = np.sort(np.asarray(data, float))
    return np.interp(v, d, np.arange(1, len(d) + 1) / len(d))


xx = np.logspace(np.log10(xlim[0]), np.log10(xlim[1]), 400)
yy = np.linspace(ylim[0], ylim[1], 400)
XX, YY = np.meshgrid(xx, yy)
ZZ = prank(YY, R['H']) ** (1 - W_EXP) * prank(XX, R['nE']) ** W_EXP
if CFP_ISOLINES:
    cs = ax.contour(XX, YY, ZZ, levels=CFP_ISOLINES, colors='0.6',
                    linestyles='--', linewidths=0.7, zorder=1)
    # label each isoline at its right end, just outside the axes
    for lev, segs in zip(cs.levels, cs.allsegs):
        if not segs:
            continue
        v = np.vstack(segs)
        x_end, y_end = v[np.argmax(v[:, 0])]
        ax.annotate(f'CFP = {lev:.1f}', (x_end, y_end), xytext=(3, 0),
                    textcoords='offset points', fontsize=t, color='#6B6B6B',
                    ha='left', va='center', annotation_clip=False)

for reg, (col, mk) in REG_STYLE.items():
    s = R['region'] == reg
    ax.scatter(R.loc[s, 'nE'], R.loc[s, 'H'], s=26, color=col, marker=mk,
               edgecolor='white', linewidth=0.4, zorder=3, label=REG_LABEL[reg])

for _, r in R.iterrows():
    dx, dy = LABEL_OFFSET.get(r['location'], (4, 0))
    ax.annotate(NAMES.get(r['location'], r['location']), (r['nE'], r['H']),
                xytext=(dx, dy), textcoords='offset points', fontsize=t,
                ha='left' if dx >= 0 else 'right', va='center', zorder=4,
                path_effects=[pe.withStroke(linewidth=2.5, foreground='white')])

ticks = [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2]
ax.xaxis.set_major_locator(FixedLocator(ticks))
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xticklabels([f'{v:g}' for v in ticks])
ax.set_xlabel('Scaled exposure of the low-lying built environment, $\\tilde{E}$')
ax.set_ylabel('Compound hazard index, $H$')
ax.legend(loc='upper left', handletextpad=0.3, borderaxespad=0.2)

for f in OUT_FILES:
    if os.path.dirname(f):
        os.makedirs(os.path.dirname(f), exist_ok=True)
    fig.savefig(f)
plt.show()
