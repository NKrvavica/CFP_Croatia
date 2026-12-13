# -*- coding: utf-8 -*-
"""
step8_figures.py

Figures 1 to 6 of the paper and Figures S1, S3 and S4 of the Supplement.

Main text (figures/)
  Figure_1  study area (Sect. 2.1)
  Figure_2  dependence (Sect. 3.2): (a) Kendall tau of rainfall on surge
            peaks, (b) season-adjusted LMF
  Figure_3  compound event potential (Sect. 3.3): (a) map, (b) CEP along the
            coast with 90 % interval, empirical frequency and factor over
            independence (top axis), (c) coefficient of tail dependence eta
  Figure_4  season and spatial extent (Sect. 3.4): (a) cold- to warm-season
            LMF ratio, (b) monthly distribution of event types,
            (c) co-occurrence against distance, (d) number of locations per
            coastal event
  Figure_5  change 1961-2023 (Sect. 3.5): (a) decomposition per location,
            (b) LMF and (c) Kendall tau in moving 30-year windows
  Figure_6  compound hazard index (Sect. 3.6): (a) map, (b) H as stacked bars
            from H_min (all components at their minimum); the segments divide
            H - H_min in proportion to each component's share of ln(H / H_min)
Supplement (figures/)
  Figure_S1 validation at the four tide gauges (panels from validation_surge.py)
  Figure_S3 chi(q) and chibar(q) by region
  Figure_S4 sensitivity of the factor over independence (from step2b_sensitivity.py)
Figure S2 is drawn by step2e_figure_S2_selected_pairs.py, Figure S6 by
step8b_figure_S6_hazard_exposure.py and Figure 7 by step8c_figure_7_cfp_map.py.

Inputs: processed_data (Steps 2 to 7, Validation) and the base maps in
data/gis (Countries_poly.shp for the coastline, naturalearth_lowres.shp for
the locator map of Figure 1).
Colour maps: Scientific colour maps (Crameri; package cmcrameri): batlow
(Fig. 2a), imola (2b), lipari (3a), vik (4a, diverging), lajolla (6a).


"""
import os
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import geopandas as gpd
from cmcrameri import cm as cmc

# Repository root: this script lives in <root>/code
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# =============================================================================
# INPUTS
# =============================================================================
BASE = os.path.join(ROOT, 'processed_data')
OUT_DIR = os.path.join(ROOT, 'figures')
LOC_FILE = os.path.join(BASE, 'GIS_results', 'cfp_locations.csv')
GAUGE_FILE = os.path.join(BASE, 'GIS_results', 'cfp_gauges.csv')
CEP_FILE = os.path.join(BASE, 'Step6', 'cep_main_map.csv')
TAIL_FILE = os.path.join(BASE, 'Step2', 'tail_chi_chibar.csv')
SEASON_FILE = os.path.join(BASE, 'Step3', 'season_monthly_counts.csv')
EVENTS_FILE = os.path.join(BASE, 'Step5', 'coherence_events.csv')
PAIRS_FILE = os.path.join(BASE, 'Step5', 'coherence_pairs.csv')
COH_FILE = os.path.join(BASE, 'Step5', 'coherence_summary.csv')
SIG_FILE = os.path.join(BASE, 'Step4', 'trend_dependence_change_significance.csv')
ROB_FILE = os.path.join(BASE, 'Step4', 'change_robustness_locations.csv')
MW_FILE = os.path.join(BASE, 'Step4', 'trend_moving_windows.csv')
H_FILE = os.path.join(BASE, 'Step6', 'composite_index.csv')
VALIDATION_PNG = [os.path.join(BASE, 'Validation', f) for f in (
    'fig_validation_Bakar.png', 'fig_validation_Golubinka_vs_Zadar.png',
    'fig_validation_Prosika.png', 'fig_validation_Ustava_usce.png')]
SENS_PNG = os.path.join(BASE, 'Step2', 'fig_sensitivity.png')
CEP_IND = 100 * 365.25 * (1 - 0.997) ** 2          # % per year under independence
H_WEIGHTS = (1 / 3, 1 / 3, 1 / 3)                   # CEP, P1, S1
ALPHA = 0.05
EXTENT = (13.3, 18.6, 42.4, 45.65)
COUNTRY_SHP = os.path.join(ROOT, 'data', 'gis', 'Countries_poly.shp')
# Natural Earth 1:110m countries (WGS84) for the locator map of Figure 1
EUROPE_SHP = os.path.join(ROOT, 'data', 'gis', 'naturalearth_lowres.shp')
INSET_EXTENT = (-11.0, 35.0, 34.0, 62.0)   # lon min, lon max, lat min, lat max
INSET_POS = (0.695, 0.665, 0.30, 0.33)     # locator map in axes fraction: x0, y0, w, h
DPI = 300
FONT_SCALE = 1.15        # multiplies all font sizes
MARKER_SCALE = 1.3       # multiplies the marker area of location points on maps
# Scientific colour maps (Crameri, cmcrameri package), one per map panel
CMAP = {'fig2a': cmc.batlow, 'fig2b': cmc.imola, 'fig3a': cmc.lipari,
        'fig4a': cmc.vik, 'fig6a': cmc.lajolla}
REGION_ORDER = ['Istria', 'Kvarner', 'N Dalmatia', 'C Dalmatia', 'S Dalmatia']
REGION_LABEL = {'Istria': 'Istria', 'Kvarner': 'Kvarner',
                'N Dalmatia': 'Northern Dalmatia', 'C Dalmatia': 'Central Dalmatia',
                'S Dalmatia': 'Southern Dalmatia'}
REGION_COLOR = {'Istria': '#0072B2', 'Kvarner': '#E69F00', 'N Dalmatia': '#009E73',
                'C Dalmatia': '#CC79A7', 'S Dalmatia': '#D55E00'}
TYPE_LABEL = {'joint': 'Joint', 'P_only': 'Rainfall only', 'S_only': 'Surge only'}
TYPE_COLOR = {'joint': 'k', 'P_only': '#0072B2', 'S_only': '#D55E00'}
LABEL_OFFSET = {'Rijeka': (4, 7),
                'Kraljevica': (6, 3), 'Crikvenica': (6, -5),
                'Mali Lošinj': (-5, -3), 'Novalja': (6, 3), 'Korčula': (-5, -9),
                'Šibenik': (6, -6), 'Skradin': (6, 2), 'Hvar': (-4, 7)}
# overrides for the smaller maps of Figures 2 to 6
SMALL_OFFSET = {'Umag': (5, 4), 'Kraljevica': (6, 5), 'Crikvenica': (6, 0)}
GAUGE_OFFSET = {'Bakar': (-6, -10), 'Golubinka': (-6, -10), 'Prosika': (-6, -10),
                'Ustava': (6, -10)}

os.makedirs(OUT_DIR, exist_ok=True)
plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 8 * FONT_SCALE,
                     'axes.titlesize': 8.5 * FONT_SCALE, 'axes.titlelocation': 'left'})

# =============================================================================
# DATA
# =============================================================================
L = pd.read_csv(LOC_FILE)
L['region'] = pd.Categorical(L.region, REGION_ORDER, ordered=True)
L = L.sort_values('region', kind='stable').reset_index(drop=True)  # along the coast
CEPF = pd.read_csv(CEP_FILE).set_index('location')
L['CEP_emp'] = CEPF.loc[L.name, 'CEP_emp_pct'].values
G = pd.read_csv(GAUGE_FILE, encoding='utf-8-sig')
G['name'] = G['name'].replace({'Ustava usce': 'Ustava', 'Ustava_usce': 'Ustava'})
# country polygons in WGS84, clipped to a frame slightly larger than the map
LAND = gpd.read_file(COUNTRY_SHP).to_crs(4326).clip(
    (EXTENT[0] - 0.5, EXTENT[2] - 0.5, EXTENT[1] + 0.5, EXTENT[3] + 0.5))


def halign(off):
    """Horizontal alignment of a label: third element of the offset if given,
    otherwise right for labels to the left of the point."""
    return off[2] if len(off) > 2 else ('right' if off[0] < 0 else 'left')


def base_map(ax, ylabel=True):
    LAND.plot(ax=ax, facecolor='0.9', edgecolor='0.55', linewidth=0.3, zorder=1)
    ax.set_xlim(EXTENT[:2])
    ax.set_ylim(EXTENT[2:])
    ax.set_aspect(1 / np.cos(np.radians(44)))
    fs = plt.rcParams['font.size']          # geopandas sets its own axis labels
    ax.set_xlabel('Longitude (°E)', fontsize=fs)
    ax.set_ylabel('Latitude (°N)' if ylabel else '', fontsize=fs)


def map_points(ax, val, cmap, norm, sig=None, label=False, s=42):
    """Filled markers where sig is True (or no sig given), open where False,
    crosses where val is missing."""
    s = s * MARKER_SCALE
    v = np.asarray(val, float)
    ok = np.isfinite(v)
    filled = ok if sig is None else ok & np.asarray(sig, bool)
    opened = ok & ~filled
    ax.scatter(L.lon[filled], L.lat[filled], c=v[filled], cmap=cmap, norm=norm,
                    s=s, edgecolor='k', linewidth=0.5, zorder=3)
    if opened.any():
        col = (plt.get_cmap(cmap) if isinstance(cmap, str) else cmap)(norm(v[opened]))
        ax.scatter(L.lon[opened], L.lat[opened], facecolor='white', edgecolor=col,
                   s=s, linewidth=1.6, zorder=3)
    if (~ok).any():
        ax.scatter(L.lon[~ok], L.lat[~ok], marker='x', c='0.5', s=14 * MARKER_SCALE, lw=0.8, zorder=3)
    if label:
        for _, r in L.iterrows():
            off = {**LABEL_OFFSET, **SMALL_OFFSET}.get(r.name_hr, (5, 2))
            ax.annotate(r.name_hr, (r.lon, r.lat), fontsize=5.5 * FONT_SCALE, zorder=4, xytext=off[:2],
                        textcoords='offset points', ha=halign(off))
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    return sm


def cbar(fig, ax, sm, label):
    cb = fig.colorbar(sm, ax=ax, shrink=0.75, pad=0.02)
    cb.set_label(label)
    cb.ax.tick_params(labelsize=7 * FONT_SCALE)
    return cb


def strip_axis(ax):
    """Vertical strip with locations along the coast from top to bottom,
    regions shaded."""
    y = np.arange(len(L))[::-1]
    for reg in REGION_ORDER:
        yy = y[(L.region == reg).values]
        ax.axhspan(yy.min() - 0.5, yy.max() + 0.5, color=REGION_COLOR[reg],
                   alpha=0.12, lw=0)
    ax.set_ylim(-0.6, len(L) - 0.4)
    return y


def save(fig, name):
    fig.savefig(os.path.join(OUT_DIR, name), dpi=DPI, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)

MAP_RATIO = (EXTENT[3] - EXTENT[2]) / ((EXTENT[1] - EXTENT[0]) * np.cos(np.radians(44)))


def ax_in(fig, x, y, w, h):
    """Axes placed in inches from the lower left corner of the figure, so that
    frames of different panels can be given exactly the same height or width."""
    W, H = fig.get_size_inches()
    return fig.add_axes([x / W, y / H, w / W, h / H])


def cbar_in(fig, sm, x, y, w, h, label):
    cb = fig.colorbar(sm, cax=ax_in(fig, x, y, w, h))
    cb.set_label(label)
    cb.ax.tick_params(labelsize=7 * FONT_SCALE)
    return cb



# =============================================================================
# FIGURE 1: study area
# =============================================================================
fig, ax = plt.subplots(figsize=(7.5, 5.6))
base_map(ax)
for reg in REGION_ORDER:
    d = L[L.region == reg]
    ax.scatter(d.lon, d.lat, s=38 * MARKER_SCALE, c=REGION_COLOR[reg], edgecolor='k', linewidth=0.5, zorder=3)
    t = d[d.trend_set.astype(bool)]
    ax.scatter(t.lon, t.lat, s=95 * MARKER_SCALE, facecolor='none', edgecolor='k', linewidth=0.8, zorder=2)
for _, r in L.iterrows():
    off = LABEL_OFFSET.get(r.name_hr, (5, 2))
    ax.annotate(r.name_hr, (r.lon, r.lat), xytext=off[:2], textcoords='offset points',
                fontsize=6.5 * FONT_SCALE, zorder=4, ha=halign(off))
ax.scatter(G.lon, G.lat, marker='s', s=40 * MARKER_SCALE, c='w', edgecolor='k', linewidth=0.8, zorder=5)
for _, r in G.iterrows():
    dx, dy = GAUGE_OFFSET.get(r['name'], (-6, -10))
    ax.annotate(r['name'], (r.lon, r.lat), xytext=(dx, dy), textcoords='offset points',
                fontsize=6.5 * FONT_SCALE, style='italic', ha='right' if dx < 0 else 'left', zorder=5)
ax.text(15.35, 44.8, 'Croatia', fontsize=9 * FONT_SCALE, color='0.4', ha='center')
ax.text(17.6, 44.05, 'Bosnia and\nHerzegovina', fontsize=8 * FONT_SCALE, color='0.55', ha='center')
ax.text(13.75, 43.95, 'Adriatic Sea', fontsize=9 * FONT_SCALE, color='0.4', style='italic')
h = [Line2D([], [], marker='o', ls='', mfc=REGION_COLOR[r], mec='k', ms=6,
            label=REGION_LABEL[r]) for r in REGION_ORDER]
h += [Line2D([], [], marker='o', ls='', mfc='none', mec='k', ms=9,
             label='Rainfall record from 1961 (trend analysis)'),
      Line2D([], [], marker='s', ls='', mfc='w', mec='k', ms=6, label='Tide gauge (validation)')]
ax.legend(handles=h, loc='lower left', fontsize=7 * FONT_SCALE)
# locator map: position of Croatia in Europe, with the frame of the main map
EU = gpd.read_file(EUROPE_SHP).to_crs(4326)
ins = ax.inset_axes(INSET_POS)
ins.set_facecolor('w')
EU.plot(ax=ins, facecolor='0.88', edgecolor='0.6', linewidth=0.2)
EU[EU['name'] == 'Croatia'].plot(ax=ins, facecolor='0.25', edgecolor='0.25', linewidth=0.2)
ins.add_patch(plt.Rectangle((EXTENT[0], EXTENT[2]), EXTENT[1] - EXTENT[0], EXTENT[3] - EXTENT[2],
                            fill=False, edgecolor='#D55E00', linewidth=1.0, zorder=3))
ins.set_xlim(INSET_EXTENT[:2])
ins.set_ylim(INSET_EXTENT[2:])
ins.set_aspect(1 / np.cos(np.radians(48)), adjustable='datalim', anchor='NE')
ins.set_xticks([])
ins.set_yticks([])
ins.set_xlabel('')
ins.set_ylabel('')
for sp in ins.spines.values():
    sp.set_linewidth(0.6)
fig.tight_layout()
save(fig, 'Figure_1.png')

# =============================================================================
# FIGURE 2: dependence. (a) Kendall tau of rainfall on surge peaks,
# (b) season adjusted LMF. Both maps have the same frame size.
# =============================================================================
MW_, MH_ = 5.0, 5.0 * MAP_RATIO
fig = plt.figure(figsize=(12.9, MH_ + 0.95))
ax = ax_in(fig, 0.6, 0.5, MW_, MH_)
base_map(ax)
ntau = plt.Normalize(np.floor(L.tau_S.min() * 50) / 50, np.ceil(L.tau_S.max() * 50) / 50)
sm = map_points(ax, L.tau_S, CMAP['fig2a'], ntau, sig=L.tauS_sig.fillna(0))  # names in Fig. 1
ax.set_title('(a) Kendall τ, rainfall on surge peaks')
cbar_in(fig, sm, 0.6 + MW_ + 0.12, 0.5, 0.15, MH_, 'Kendall τ')
ax = ax_in(fig, 6.95, 0.5, MW_, MH_)
base_map(ax, ylabel=False)
sm = map_points(ax, L.LMF95_adj, CMAP['fig2b'],
                plt.Normalize(np.floor(L.LMF95_adj.min() * 2) / 2, np.ceil(L.LMF95_adj.max() * 2) / 2))
ax.set_title('(b) Season adjusted LMF, q = 0.95')
cbar_in(fig, sm, 6.95 + MW_ + 0.12, 0.5, 0.15, MH_, 'LMF')
save(fig, 'Figure_2.png')

# =============================================================================
# FIGURE 3: compound event potential. The map frame (a) has the same height
# as the frames of (b) and (c).
# =============================================================================
PH = 4.8                                   # frame height of all three panels
MW_ = PH / MAP_RATIO
fig = plt.figure(figsize=(13.6, PH + 1.9))
y0 = 1.15
ax = ax_in(fig, 0.6, y0, MW_, PH)
base_map(ax)
ncep = plt.Normalize(np.floor(L.CEP_pct.min()), np.ceil(L.CEP_pct.max()))
sm = map_points(ax, L.CEP_pct, CMAP['fig3a'], ncep, label=True, s=48)
ax.set_title('(a) Compound event potential', y=1.09)
cbar_in(fig, sm, 0.6 + MW_ + 0.12, y0, 0.15, PH, 'CEP (% per year)')
x2 = 0.6 + MW_ + 1.75
a2 = ax_in(fig, x2, y0, 2.5, PH)
y = strip_axis(a2)
a2.errorbar(L.CEP_pct, y, xerr=[L.CEP_pct - L.CEP_lo, L.CEP_hi - L.CEP_pct], fmt='o',
            color='k', ms=3.5, lw=0.8, capsize=1.5, label='Model, 90 % interval')
a2.scatter(L.CEP_emp, y, marker='x', c='0.45', s=16, lw=0.8, zorder=3, label='Empirical')
a2.axvline(CEP_IND, color='0.3', ls='--', lw=0.8, label='Independence')
a2.set_xscale('log')
a2.set_xlim(0.2, 20)
a2.set_yticks(y)
a2.set_yticklabels(L.name_hr, fontsize=7 * FONT_SCALE)
a2.set_xlabel('CEP (% per year)')
top = a2.secondary_xaxis('top', functions=(lambda x: x / CEP_IND, lambda f: f * CEP_IND))
top.set_xlabel('Times more frequent than under independence')
top.tick_params(labelsize=7 * FONT_SCALE)
a2.legend(fontsize=6.5 * FONT_SCALE, loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
a2.set_title('(b)', y=1.09)
a3 = ax_in(fig, x2 + 2.5 + 0.25, y0, 2.5, PH)
a3.sharey(a2)
strip_axis(a3)
a3.errorbar(L.eta, y + 0.15, xerr=[L.eta - L.eta_lo, L.eta_hi - L.eta], fmt='o', color='k',
            ms=3.5, lw=0.8, capsize=1.5, label='All days')
a3.errorbar(L.eta_c, y - 0.15, xerr=[L.eta_c - L.eta_c_lo, L.eta_c_hi - L.eta_c], fmt='s',
            color='#0072B2', ms=3, lw=0.8, capsize=1.5, label='Cold season')
a3.axvline(1, color='0.3', ls='--', lw=0.8)
a3.axvline(0.5, color='0.3', ls=':', lw=0.8)
a3.set_xlim(0.4, 1.05)
a3.set_xlabel('Coefficient of tail dependence η (90 % interval)')
a3.text(0.99, len(L) - 1.5, 'asymptotic\ndependence', ha='right', fontsize=6 * FONT_SCALE, color='0.3')
a3.text(0.51, len(L) - 1.5, 'independence', ha='left', fontsize=6 * FONT_SCALE, color='0.3')
plt.setp(a3.get_yticklabels(), visible=False)
a3.legend(fontsize=6.5 * FONT_SCALE, loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
a3.set_title('(c)', y=1.09)
save(fig, 'Figure_3.png')

# =============================================================================
# FIGURE 4: season and spatial extent.
# (a) upper left: map of the seasonal contrast of dependence;
# (b) upper right: monthly distribution of events;
# (c) lower left: co occurrence against distance (same width as the map);
# (d) lower right: coastal joint events. Frames of (a) and (b) have the same height.
# =============================================================================
sc = pd.read_csv(SEASON_FILE)
ev = pd.read_csv(EVENTS_FILE)
pr = pd.read_csv(PAIRS_FILE)
coh = pd.read_csv(COH_FILE).set_index('item')
CW = 4.8                                   # column width
TH = CW * MAP_RATIO                        # top row frame height (map)
BH = 3.4                                   # bottom row frame height
xL, xR = 0.75, 0.75 + CW + 1.55
yB, yT = 0.6, 0.6 + BH + 0.85
fig = plt.figure(figsize=(xR + CW + 0.3, yT + TH + 0.45))
a2 = ax_in(fig, xL, yT, CW, TH)
base_map(a2)
sm = map_points(a2, L.LMF_ratio, CMAP['fig4a'], TwoSlopeNorm(1.0, vmin=0.6, vmax=1.65))
cbar_in(fig, sm, xL + CW + 0.12, yT, 0.15, TH, 'LMF cold season / LMF warm season')
a2.set_title('(a) Seasonal contrast of dependence')
a1 = ax_in(fig, xR, yT, CW, TH)
months = [str(m) for m in range(1, 13)]
for typ in ['joint', 'P_only', 'S_only']:
    v = sc[sc.type == typ][months].sum().values.astype(float)
    a1.plot(range(1, 13), v / v.sum(), marker='o', ms=3.5, color=TYPE_COLOR[typ],
            label=TYPE_LABEL[typ])
a1.set_xticks(range(1, 13))
a1.set_xticklabels(list('JFMAMJJASOND'))
a1.axvspan(3.5, 9.5, color='0.93', zorder=0)
a1.set_xlabel('Month')
a1.set_ylabel('Share of events (q = 0.99)')
a1.legend(frameon=False, loc='upper center')
a1.set_title('(b) Monthly distribution of events, all locations')
a4 = ax_in(fig, xL, yB, CW, BH)
dd = np.linspace(0, pr.dist_km.max(), 200)
for typ, key, c, lab in (('surge', 'surge', TYPE_COLOR['S_only'], 'Surge'),
                         ('rain', 'rain', TYPE_COLOR['P_only'], 'Rainfall'),
                         ('joint', 'joint', 'k', 'Joint')):
    p = pr[pr.type == typ]
    a4.scatter(p.dist_km, p.p_cond, s=5, color=c, alpha=0.35, lw=0)
    item = f'e_folding_km_{key}'
    if item in coh.index:
        Lk, ak = coh.loc[item, 'value'], coh.loc[item, 'a']
        a4.plot(dd, ak * np.exp(-dd / Lk), color=c, lw=1.6, label=f'{lab}, L = {Lk:.0f} km')
a4.set_xlabel('Distance between locations (km)')
a4.set_ylabel('P(extreme at j within ±1 day | extreme at i)')
a4.legend(fontsize=7 * FONT_SCALE, frameon=False)
a4.set_title('(c) Co occurrence against distance')
a3 = ax_in(fig, xR, yB, CW, BH)
n = ev.n_locations.value_counts().sort_index()
a3.bar(n.index, n.values, color='0.4', width=0.8)
a3.set_xlabel('Number of locations with a joint extreme')
a3.set_ylabel('Number of coastal events')
a3.set_title(f'(d) Coastal joint events, q = 0.99 ({len(ev)} events)')
save(fig, 'Figure_4.png')

# =============================================================================
# FIGURE 5: change 1961-2023. (a) decomposition per location (full width),
# (b) LMF and (c) Kendall tau in moving 30 year windows.
# =============================================================================
SIG = pd.read_csv(SIG_FILE).set_index('location')
ROB = pd.read_csv(ROB_FILE)
ADJ = ROB[ROB.variant == 'seasadj_q95'].set_index('location')
MW = pd.read_csv(MW_FILE)
locs = SIG.index.tolist()
fig = plt.figure(figsize=(12, 8))
gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1], hspace=0.45, wspace=0.22)
b = fig.add_subplot(gs[0, :])
series = [
    ('Rainfall extremes', SIG.dln_rain, SIG.rain_ci05, SIG.rain_ci95, SIG.rain_p_perm, '#0072B2'),
    ('Surge extremes (model)', SIG.dln_surge, SIG.surge_ci05, SIG.surge_ci95, SIG.surge_p_perm, '#D55E00'),
    ('Dependence (LMF)', SIG.dln_dependence, SIG.dependence_ci05, SIG.dependence_ci95,
     SIG.dependence_p_perm, 'k'),
    ('Dependence, season adjusted', ADJ.loc[locs, 'dln_LMF'], ADJ.loc[locs, 'ci05'],
     ADJ.loc[locs, 'ci95'], ADJ.loc[locs, 'p_perm'], '0.55')]
x = np.arange(len(locs))
for (lab, v, lo, hi, p, c), o in zip(series, np.linspace(-0.3, 0.3, 4)):
    v, lo, hi, p = [np.asarray(q, float) for q in (v, lo, hi, p)]
    b.errorbar(x + o, v, yerr=[v - lo, hi - v], fmt='none', ecolor=c, lw=0.8, capsize=1.2)
    s_ = p < ALPHA
    b.scatter(x[s_] + o, v[s_], color=c, s=16, zorder=3, label=lab)
    b.scatter(x[~s_] + o, v[~s_], facecolor='white', edgecolor=c, s=16, zorder=3)
b.axhline(0, color='0.5', lw=0.6)
names = L.set_index('name').name_hr
b.set_xticks(x)
b.set_xticklabels([names.get(l, l) for l in locs], rotation=45, ha='right')
b.set_xlim(-0.6, len(locs) - 0.4)
b.set_ylabel('Change in ln, 1992–2023 vs 1961–1991')
lo_, hi_ = b.get_ylim()
b.set_ylim(lo_, hi_ + 0.22 * (hi_ - lo_))      # room for the legend above the bars
b.legend(fontsize=7 * FONT_SCALE, ncol=4, loc='upper left', frameon=False)
b.set_title('(a) Contributions to the change in joint days (filled: p < 0.05)')
for k, (col, lab) in enumerate([('LMF', 'LMF (q = 0.95)'),
                                ('tau_condS', 'Kendall τ, rainfall on surge peaks')]):
    c = fig.add_subplot(gs[1, k])
    for reg in REGION_ORDER:
        m = MW[MW.region == reg].groupby('centre')[col].mean()
        c.plot(m.index, m.values, color=REGION_COLOR[reg], lw=1.3, label=REGION_LABEL[reg])
    c.set_xlabel('Centre of 30 year window')
    c.set_ylabel(lab)
    c.set_title('(b) Dependence in moving windows' if k == 0 else '(c) Kendall τ in moving windows')
    if k == 0:
        c.legend(fontsize=6.5 * FONT_SCALE, frameon=False)
save(fig, 'Figure_5.png')

# =============================================================================
# FIGURE 6: compound hazard index. (a) map; (b) stacked bars, exact for the
# geometric mean:
# ln(H / H_min) = sum_i w_i ln(x_i / x_i,min) with every term >= 0, where
# x_i,min is the lowest scaled component over the locations and
# H_min = prod_i x_i,min ** w_i. Each bar: grey base H_min, then the three
# components in proportion to their terms, ending exactly at H.
# =============================================================================
HH = pd.read_csv(H_FILE).set_index('location').loc[L.name]
nH = plt.Normalize(np.floor(HH.H.min() * 10) / 10, np.ceil(HH.H.max() * 10) / 10)
SEG_COLOR = {'CEP': '#404040', 'P1': '#0072B2', 'S1': '#D55E00'}
X = HH[['nCEP', 'nP', 'nS']].values
xmin = X.min(axis=0)
w = np.array(H_WEIGHTS)
H_min = float(np.prod(xmin ** w))
terms = w * np.log(X / xmin)                       # n x 3, all >= 0
tot = terms.sum(axis=1)
share = np.divide(terms, tot[:, None], out=np.zeros_like(terms), where=tot[:, None] > 0)
seg = share * (HH.H.values - H_min)[:, None]       # linear segments above H_min
PH = 5.4                                   # frame height of (a) and (b)
MW_ = PH / MAP_RATIO
fig = plt.figure(figsize=(MW_ + 7.9, PH + 1.35))
y0 = 0.95
ax = ax_in(fig, 0.6, y0, MW_, PH)
base_map(ax)
sm = map_points(ax, HH.H.values, CMAP['fig6a'], nH, label=True, s=48)
cbar_in(fig, sm, 0.6 + MW_ + 0.12, y0, 0.15, PH, 'Compound hazard index H')
ax.set_title('(a) Compound hazard index H')
b = ax_in(fig, 0.6 + MW_ + 1.75, y0, 5.0, PH)
y = strip_axis(b)
for reg in REGION_ORDER:
    yy = y[(L.region == reg).values]
    b.text(1.01, yy.mean(), REGION_LABEL[reg].replace(' ', '\n'), rotation=90,
           ha='left', va='center', fontsize=7 * FONT_SCALE, transform=b.get_yaxis_transform())
left = np.full(len(L), H_min)
for k, (key, lab) in enumerate((('CEP', 'Joint probability, CEP'), ('P1', 'Rainfall, P1'),
                                ('S1', 'Storm surge, S1'))):
    b.barh(y, seg[:, k], left=left, height=0.62, color=SEG_COLOR[key], label=lab)
    left = left + seg[:, k]
b.set_yticks(y)
b.set_yticklabels(L.name_hr, fontsize=7.5 * FONT_SCALE)
b.set_xlim(H_min, np.ceil(HH.H.max() * 10) / 10 + 0.02)
b.set_xlabel(f'Compound hazard index H (axis starts at H_min = {H_min:.2f}, all components at their minimum)')
b.legend(fontsize=7 * FONT_SCALE, loc='upper center', bbox_to_anchor=(0.5, -0.09), ncol=3, frameon=False)
b.set_title('(b)')
save(fig, 'Figure_6.png')
print('H_min =', round(H_min, 3), ' mean shares CEP/P1/S1 =',
      np.round(terms.sum(0) / terms.sum(), 2))

# =============================================================================
# SUPPLEMENT
# =============================================================================
# Figure S1: validation, four gauges stacked
imgs = [plt.imread(p) for p in VALIDATION_PNG]
fig, axs = plt.subplots(len(imgs), 1, figsize=(7.5, 7.5 * 0.3 * len(imgs)))
for i, (ax, im) in enumerate(zip(axs, imgs)):
    ax.imshow(im)
    ax.axis('off')
    for j, xf in enumerate((0.0, 0.335, 0.67)):
        ax.text(xf * im.shape[1], 0, f'({"abcdefghijkl"[3 * i + j]})', fontsize=9 * FONT_SCALE,
                fontweight='bold', va='bottom')
fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.01, hspace=0.12)
save(fig, 'Figure_S1.png')

# Figure S3: chi and chibar by region
T = pd.read_csv(TAIL_FILE)
T = T[T.season == 'all']
fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
for ax, meas, lab in zip(axs, ('chi', 'chibar'), ('χ(q)', 'χ̄(q)')):
    for reg in REGION_ORDER:
        g = T[(T.region == reg) & (T.measure == meas)].groupby('q')
        m, lo, hi = g.value.mean(), g.q05.mean(), g.q95.mean()
        ax.fill_between(m.index, lo, hi, color=REGION_COLOR[reg], alpha=0.15, lw=0)
        ax.plot(m.index, m.values, marker='o', ms=3, color=REGION_COLOR[reg],
                label=REGION_LABEL[reg])
    ax.set_xlabel('Quantile q')
    ax.set_ylabel(lab)
axs[1].axhline(1, color='0.3', ls='--', lw=0.8)
axs[1].set_ylim(-0.05, 1.05)
axs[0].legend(fontsize=6.5 * FONT_SCALE, frameon=False)
axs[0].set_title('(a) Conditional exceedance probability χ(q)')
axs[1].set_title('(b) χ̄(q); 1 = asymptotic dependence')
fig.tight_layout()
save(fig, 'Figure_S3.png')

# Figure S4: sensitivity of the factor over independence (drawn by step2b_sensitivity.py)
shutil.copyfile(SENS_PNG, os.path.join(OUT_DIR, 'Figure_S4.png'))
print('written to', OUT_DIR)
