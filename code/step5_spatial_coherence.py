# -*- coding: utf-8 -*-
"""
step5_spatial_coherence.py

Spatial coherence of joint rainfall and storm surge extremes along the
Croatian coast, 1981 to 2023, 26 locations (Sects. 2.7 and 3.4,
Supplement S5).

1. Local joint event days: P > P_Q and S > S_Q on the same DHMZ day.
2. Coastal events: the joint days of all locations are pooled and grouped into
   one event when they are separated by at most GAP_DAYS days. For each event:
   dates, number of locations, regions, largest distance between affected
   locations (footprint), peak rainfall and surge.
3. Pairwise co occurrence: for each pair (i, j), the probability that j has an
   extreme within +/- LAG_DAYS days given that i has one. Computed for joint
   events, rainfall extremes alone and surge extremes alone, and fitted with
   p(d) = a exp(-d / L) to obtain the e folding distance L.

Outputs (processed_data/Step5)
    coherence_events.csv         one row per coastal event
    coherence_pairs.csv          pairwise conditional probabilities and distance
    coherence_summary.csv        footprint classes and e folding distances
    fig_coherence.png


"""

import os
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

# Repository root: this script lives in <root>/code
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# =============================================================================
# INPUTS
# =============================================================================
STEP1_DIR = os.path.join(ROOT, 'processed_data', 'Step1')
OUT_DIR = os.path.join(ROOT, 'processed_data', 'Step5')
PERIOD = (1981, 2023)
Q = 0.99                 # event threshold (daily quantile, per location)
GAP_DAYS = 1             # joint days at most this far apart form one coastal event
LAG_DAYS = 1             # tolerance for pairwise co occurrence
N_TOP = 30               # events listed on screen
REGIONS = {
    'Istria': ['Umag', 'Porec', 'Rovinj', 'Pula'],
    'Kvarner': ['Rijeka', 'Kraljevica', 'Crikvenica', 'Senj', 'Cres', 'Mali_Losinj', 'Rab'],
    'N Dalmatia': ['Novalja', 'Pag', 'Zadar', 'Biograd', 'Sibenik', 'Skradin'],
    'C Dalmatia': ['Split', 'Supetar', 'Hvar', 'Jelsa', 'Komiza', 'Makarska'],
    'S Dalmatia': ['Korcula', 'Ploce', 'Dubrovnik'],
}


FOOTPRINT_CLASSES = [(1, 1), (2, 3), (4, 9), (10, 99)]
os.makedirs(OUT_DIR, exist_ok=True)
REG_OF = {l: r for r, ls in REGIONS.items() for l in ls}
ORDER = [l for ls in REGIONS.values() for l in ls]


def haversine(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dlmb = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def expdecay(d, a, L):
    return a * np.exp(-d / L)


# =============================================================================
# DATA
# =============================================================================
p0, p1 = PERIOD
D = pd.read_csv(os.path.join(STEP1_DIR, f'paired_daily_P_S_{p0}_{p1}.csv'), parse_dates=['date'])
dep = pd.read_csv(os.path.join(STEP1_DIR, 'dependence_step1.csv')).set_index('location')
idx = pd.date_range(f'{p0}-01-01', f'{p1}-12-31', freq='D')
P = D.pivot(index='date', columns='location', values='P_mm').reindex(index=idx, columns=ORDER)
S = D.pivot(index='date', columns='location', values='S_m').reindex(index=idx, columns=ORDER)
ok = P.notna() & S.notna()
Pq, Sq = P.where(ok).quantile(Q), S.where(ok).quantile(Q)
PE = (P > Pq) & ok
SE = (S > Sq) & ok
JE = PE & SE
lat, lon = dep.loc[ORDER, 'lat'].values, dep.loc[ORDER, 'lon'].values
DIST = haversine(lat[:, None], lon[:, None], lat[None, :], lon[None, :])

# =============================================================================
# 2. COASTAL EVENTS
# =============================================================================
any_j = JE.any(axis=1)
days = np.flatnonzero(any_j.values)
groups, cur = [], [days[0]]
for d in days[1:]:
    if d - cur[-1] <= GAP_DAYS + 1:
        cur.append(d)
    else:
        groups.append(cur)
        cur = [d]
groups.append(cur)
ev = []
for g in groups:
    sub = JE.iloc[g[0]:g[-1] + 1]
    locs = [l for l in ORDER if sub[l].any()]
    ii = [ORDER.index(l) for l in locs]
    regs = sorted({REG_OF[l] for l in locs}, key=list(REGIONS).index)
    win = slice(idx[g[0]], idx[g[-1]])
    ev.append(dict(start=idx[g[0]].date(), end=idx[g[-1]].date(), n_days=g[-1] - g[0] + 1,
                   n_locations=len(locs), n_regions=len(regs), regions=';'.join(regs),
                   footprint_km=round(DIST[np.ix_(ii, ii)].max(), 0),
                   locations=';'.join(locs),
                   P_max_mm=round(P.loc[win, locs].max().max(), 1),
                   S_max_m=round(S.loc[win, locs].max().max(), 3),
                   month=idx[g[0]].month))
EV = pd.DataFrame(ev).sort_values(['n_locations', 'S_max_m'], ascending=False)
EV.to_csv(os.path.join(OUT_DIR, 'coherence_events.csv'), index=False)

# =============================================================================
# 3. PAIRWISE CO OCCURRENCE
# =============================================================================
def dilate(M, k):
    out = M.copy()
    for s in range(1, k + 1):
        out |= M.shift(s, fill_value=False) | M.shift(-s, fill_value=False)
    return out


prow = []
for name, M in [('joint', JE), ('rain', PE), ('surge', SE)]:
    Md = dilate(M, LAG_DAYS)
    for i, li in enumerate(ORDER):
        ni = M[li].sum()
        for j, lj in enumerate(ORDER):
            if j <= i or ni == 0:
                continue
            nj = M[lj].sum()
            both_ok = ok[li] & ok[lj]
            pij = (M[li] & Md[lj] & both_ok).sum() / max((M[li] & both_ok).sum(), 1)
            pji = (M[lj] & Md[li] & both_ok).sum() / max((M[lj] & both_ok).sum(), 1)
            prow.append(dict(type=name, loc_i=li, loc_j=lj, dist_km=round(DIST[i, j], 1),
                             p_cond=round(0.5 * (pij + pji), 3), n_i=int(ni), n_j=int(nj)))
PR = pd.DataFrame(prow)
PR.to_csv(os.path.join(OUT_DIR, 'coherence_pairs.csv'), index=False)

summ = []
fits = {}
for name, g in PR.groupby('type'):
    popt, pcov = curve_fit(expdecay, g.dist_km, g.p_cond, p0=[0.8, 100], maxfev=10000)
    fits[name] = popt
    summ.append(dict(item=f'e_folding_km_{name}', value=round(popt[1], 0),
                     se=round(np.sqrt(pcov[1, 1]), 0), a=round(popt[0], 2),
                     p_cond_below_50km=round(g[g.dist_km < 50].p_cond.mean(), 2),
                     p_cond_above_200km=round(g[g.dist_km > 200].p_cond.mean(), 2)))
for lo, hi in FOOTPRINT_CLASSES:
    m = EV.n_locations.between(lo, hi)
    summ.append(dict(item=f'events_with_{lo}_to_{hi}_locations', value=int(m.sum()),
                     se=np.nan, a=round(m.mean(), 3)))
summ.append(dict(item='events_total', value=len(EV), se=np.nan, a=np.nan))
summ.append(dict(item='events_multi_region', value=int((EV.n_regions > 1).sum()), se=np.nan,
                 a=round((EV.n_regions > 1).mean(), 3)))
SU = pd.DataFrame(summ)
SU.to_csv(os.path.join(OUT_DIR, 'coherence_summary.csv'), index=False)

print(SU.to_string(index=False))
print(EV.head(N_TOP)[['start', 'end', 'n_locations', 'regions', 'footprint_km', 'P_max_mm', 'S_max_m']]
      .to_string(index=False))

# =============================================================================
# FIGURE
# =============================================================================
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
cnt = EV.n_locations.value_counts().sort_index()
ax[0].bar(cnt.index, cnt.values, color='0.4')
ax[0].set_xlabel('number of locations with a joint extreme')
ax[0].set_ylabel('number of coastal events')
ax[0].set_title(f'Coastal joint events, q = {Q}, {p0} to {p1}', fontsize=9)
dd = np.linspace(0, PR.dist_km.max(), 100)
for name, c in [('surge', 'tab:red'), ('rain', 'tab:blue'), ('joint', 'k')]:
    g = PR[PR.type == name]
    ax[1].scatter(g.dist_km, g.p_cond, s=6, color=c, alpha=0.35)
    ax[1].plot(dd, expdecay(dd, *fits[name]), color=c, lw=2,
               label=f'{name}, L = {fits[name][1]:.0f} km')
ax[1].set_xlabel('distance (km)')
ax[1].set_ylabel(f'P(extreme at j within {LAG_DAYS} d | extreme at i)')
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'fig_coherence.png'), dpi=200)
plt.show()
