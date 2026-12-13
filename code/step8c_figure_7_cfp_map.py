# -*- coding: utf-8 -*-
"""
step8c_figure_7_cfp_map.py

Figure 7: map of the compound flood potential (CFP).

Colour: CFP (geometric mean of the percentile ranks of H and E,
step6_composite_index.py). Circle area: exposure of the low-lying built
environment, E~ = E / P95(E), on a logarithmic scale (area linear in
log10 E~ between SIZE_MIN and SIZE_MAX). Coastline, extent and label offsets
as in step8_figures.py.

Inputs
    processed_data/Step6/composite_index.csv
    processed_data/GIS_results/cfp_locations.csv
    data/gis/Countries_poly.shp
Output
    figures/Figure_7.png


"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, ListedColormap
import geopandas as gpd
from cmcrameri import cm as cmc

# Repository root: this script lives in <root>/code
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# =============================================================================
# INPUTS
# =============================================================================
BASE = os.path.join(ROOT, 'processed_data')
COMPOSITE_FILE = os.path.join(BASE, 'Step6', 'composite_index.csv')
LOC_FILE = os.path.join(BASE, 'GIS_results', 'cfp_locations.csv')
COUNTRY_SHP = os.path.join(ROOT, 'data', 'gis', 'Countries_poly.shp')
OUT_FILES = [os.path.join(ROOT, 'figures', 'Figure_7.png')]
EXTENT = (13.2, 18.7, 42.4, 45.7)          # lon min, lon max, lat min, lat max
CMAP_TOP = 0.72                             # upper end of lajolla used (cut at orange; 1 = pale yellow)
CMAP = ListedColormap(cmc.lajolla(np.linspace(0, CMAP_TOP, 256)), name='lajolla_cut')  # high = light, as in Figure 6
CFP_RANGE = (0.0, 1.0)                      # colour scale of CFP
SIZE_MIN, SIZE_MAX = 2.6, 110               # marker area (pt^2) at the smallest / largest E~ (log scale)
ALPHA = 0.75                                # opacity of the circle fill (edges opaque)
SIZE_LEGEND = [0.05, 0.1, 0.25, 0.5, 1.0]         # E~ values shown in the size legend
FIGSIZE = (7.2, 5.6)                        # NHESS full page width, inches
FONT_SIZES = (9, 8, 7)                      # base, legend, ticks and labels (pt)
DPI = 400
# label offsets in points (dx, dy), as in Figure 6; default (5, 2)
LABEL_OFFSET = {'Rijeka': (-7, 6), 'Dubrovnik': (-8, -9), 'Kraljevica': (6, 5), 'Crikvenica': (6, 0),
                'Mali Lošinj': (-6, -3), 'Novalja': (6, 3), 'Korčula': (-5, -9),
                'Šibenik': (6, -6), 'Skradin': (6, 2), 'Hvar': (-4, 7), 'Umag': (5, 4)}

# =============================================================================
# DATA
# =============================================================================
R = pd.read_csv(COMPOSITE_FILE).set_index('location')
L = pd.read_csv(LOC_FILE).set_index('name')
R = R[R['CFP'].notna()].join(L[['name_hr', 'lon', 'lat']], how='left')
assert R[['lon', 'lat']].notna().all().all(), 'location coordinates missing'
R['Et'] = R['E'] / np.percentile(R['E'], 95)
lo, hi = np.log10(R['Et'].min()), np.log10(R['Et'].max())


def size_of(et):
    return SIZE_MIN + (SIZE_MAX - SIZE_MIN) * (np.log10(et) - lo) / (hi - lo)


LAND = gpd.read_file(COUNTRY_SHP).to_crs(4326).clip(
    (EXTENT[0] - 0.5, EXTENT[2] - 0.5, EXTENT[1] + 0.5, EXTENT[3] + 0.5))

# =============================================================================
# FIGURE
# =============================================================================
b, a, t = FONT_SIZES
plt.rcParams.update({'font.size': b, 'axes.labelsize': b, 'legend.fontsize': a,
                     'xtick.labelsize': t, 'ytick.labelsize': t,
                     'savefig.dpi': DPI, 'savefig.bbox': 'tight'})
fig, ax = plt.subplots(figsize=FIGSIZE)
LAND.plot(ax=ax, facecolor='0.9', edgecolor='0.55', linewidth=0.3, zorder=1)
ax.set_xlim(EXTENT[:2])
ax.set_ylim(EXTENT[2:])
ax.set_aspect(1 / np.cos(np.radians(44)))
ax.set_xlabel('Longitude (°E)', fontsize=b)
ax.set_ylabel('Latitude (°N)', fontsize=b)

norm = Normalize(*CFP_RANGE)
order = R.sort_values('Et', ascending=False).index      # small circles on top
fill = CMAP(norm(R.loc[order, 'CFP'].values))
fill[:, 3] = ALPHA
ax.scatter(R.loc[order, 'lon'], R.loc[order, 'lat'], s=size_of(R.loc[order, 'Et']),
           facecolor=fill, edgecolor='k', linewidth=0.5, zorder=3)
sc = plt.cm.ScalarMappable(norm=norm, cmap=CMAP)
for loc, r in R.iterrows():
    dx, dy = LABEL_OFFSET.get(r['name_hr'], (5, 2))
    ax.annotate(r['name_hr'], (r['lon'], r['lat']), xytext=(dx, dy),
                textcoords='offset points', fontsize=t, zorder=4,
                ha='right' if dx < 0 else 'left')

cb = fig.colorbar(sc, ax=ax, shrink=0.75, pad=0.02)
cb.set_label('Compound flood potential, CFP')
cb.ax.tick_params(labelsize=t)

handles = [ax.scatter([], [], s=size_of(v), facecolor='white', edgecolor='k', linewidth=0.5)
           for v in SIZE_LEGEND]
ax.legend(handles, [f'{v:g}' for v in SIZE_LEGEND], title='Exposure $\\tilde{E}$',
          loc='upper right', ncol=1, frameon=False, handletextpad=0.5,
          labelspacing=0.8, borderpad=0.8)

for f in OUT_FILES:
    if os.path.dirname(f):
        os.makedirs(os.path.dirname(f), exist_ok=True)
    fig.savefig(f)
plt.show()
