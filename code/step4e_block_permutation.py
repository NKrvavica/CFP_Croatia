# -*- coding: utf-8 -*-
"""
step4e_block_permutation.py

Block permutation check of the field significance of the change between
1961-1991 and 1992-2023 (Sect. 2.8, Supplement S6). Part A of
step4b_significance.py is repeated with whole years replaced by circular
blocks of 1, 5 and 10 consecutive years, to account for decadal persistence
in rainfall or surge.

For each location, with thresholds fixed over the whole period (Q), the log
ratios of the second to the first half are computed for the rainfall
exceedance frequency pP, the surge exceedance frequency pS, the LMF and the
number of joint days. The same block permutation is applied to all
locations, which preserves the spatial correlation between them (Livezey and
Chen, 1983). Field significance is assessed (i) by the number of locally
significant locations and (ii) by the mean log ratio over all locations.

Inputs (not distributed, see README)
    data/rainfall/*.tab, data/coexmed/QC_surge/*.nc
Output
    processed_data/Step4/trend_field_significance_block_permutation.csv


"""

import os
import numpy as np
import pandas as pd
import xarray as xr

# Repository root: this script lives in <root>/code
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# =============================================================================
# INPUTS
# =============================================================================
RAIN_DIR = os.path.join(ROOT, 'data', 'rainfall')
SURGE_DIR = os.path.join(ROOT, 'data', 'coexmed', 'QC_surge')
OUT_DIR = os.path.join(ROOT, 'processed_data', 'Step4')
PERIOD = (1961, 2023)
SPLIT_YEAR = 1992            # first half: PERIOD[0] .. SPLIT_YEAR-1
Q = 0.95
N_PERM = 2000
ALPHA = 0.05
SEED = 42
DAY_START_UTC_HOUR = 6
RUNMEAN_HOURS = 8766             # centred running mean removed from hourly surge (365.25 d)
RUNMEAN_MIN_FRAC = 0.5           # minimum share of valid hours in the window
MIN_YEAR_COMPLETENESS = 0.8
MASK = {'Skradin': [('1987-12-01', '1988-02-29')]}

LOCATIONS = [
    ('Umag', 'umag_1955_2022', 'Location_Umag', 'Istria'),
    ('Rovinj', 'rovinj_1950_2023', 'Location_Rovinj', 'Istria'),
    ('Pula', 'pula_1963_2023', 'Location_Pula', 'Istria'),
    ('Rijeka', 'rijeka_1950_2023', 'Location_Rijeka', 'Kvarner'),
    ('Kraljevica', 'hreljin_1950_2023', 'Location_Kraljevica', 'Kvarner'),
    ('Crikvenica', 'crikvenica_1950_2023', 'Location_Crikvenica', 'Kvarner'),
    ('Senj', 'senj_1950_2023', 'Location_Senj', 'Kvarner'),
    ('Mali_Losinj', 'mali_losinj_1961_2023', 'Location_Mali_Losinj', 'Kvarner'),
    ('Novalja', 'novalja_1953_2023', 'Location_Novalja', 'N Dalmatia'),
    ('Zadar', 'zadar_1961_2023', 'Location_Zadar', 'N Dalmatia'),
    ('Sibenik', 'sibenik_1950_2023', 'Location_Sibenik', 'N Dalmatia'),
    ('Skradin', 'skradin_1950_2023', 'River_mout_Skradin', 'N Dalmatia'),
    ('Split', 'split_1950_2023', 'Location_Split', 'C Dalmatia'),
    ('Supetar', 'supetar_1952_2023', 'Location_Supetar', 'C Dalmatia'),
    ('Hvar', 'hvar_1958_2023', 'Location_Hvar', 'C Dalmatia'),
    ('Dubrovnik', 'dubrovnik_1961_2023', 'Location_Dubrovnik', 'S Dalmatia'),
]


REF_DATE = pd.Timestamp('1950-01-01')
os.makedirs(OUT_DIR, exist_ok=True)
rng = np.random.default_rng(SEED)


# =============================================================================
# FUNCTIONS
# =============================================================================
def read_rain(stem):
    f = os.path.join(RAIN_DIR, f'4seaflood_rainfall_{stem}_daily.tab')
    d = pd.read_csv(f, sep='\t', header=0, names=['date', 'P'], parse_dates=['date'])
    d['P'] = pd.to_numeric(d['P'], errors='coerce')
    return d.set_index('date')['P'].asfreq('D')


def read_coex_hourly(stem):
    f = os.path.join(SURGE_DIR, f'4seaflood_coexmed_{stem}_elev_qc_1950-2023.nc')
    with xr.open_dataset(f, decode_times=False) as ds:
        t = (REF_DATE + pd.to_timedelta(ds['time'].values.astype(float), unit='s')).round('h')
        s = pd.Series(ds['elev_wavedpt'].values.astype(float), index=t)
    return s[~s.index.duplicated()].sort_index()


def dhmz_daily_max(s, min_hours=20):
    key = (s.index - pd.Timedelta(hours=DAY_START_UTC_HOUR)).floor('D') + pd.Timedelta(days=1)
    g = s.groupby(key)
    m = g.max()
    m[g.count() < min_hours] = np.nan
    return m.asfreq('D')


def remove_running_mean(s, window_h=None, min_frac=None):
    """Subtract the centred 365 day running mean from an hourly series."""
    window_h = RUNMEAN_HOURS if window_h is None else window_h
    min_frac = RUNMEAN_MIN_FRAC if min_frac is None else min_frac
    h = s.asfreq('h')
    m = h.rolling(window_h, center=True, min_periods=int(min_frac * window_h)).mean()
    return (h - m).reindex(s.index)


def log_ratios(C, first, second):
    """C: array (years, 4) of yearly sums [n, nP, nS, nJ]. Returns dln pP, pS, LMF, N."""
    a, b = C[first].sum(0), C[second].sum(0)
    pa, pb = a[1:] / a[0], b[1:] / b[0]
    lmf_a, lmf_b = pa[2] / (pa[0] * pa[1]), pb[2] / (pb[0] * pb[1])
    return np.array([np.log(pb[0] / pa[0]), np.log(pb[1] / pa[1]),
                     np.log(lmf_b / lmf_a), np.log(pb[2] / pa[2])])


# =============================================================================
# PART A: yearly sums per location
# =============================================================================
p0, p1 = PERIOD
years = np.arange(p0, p1 + 1)
idx = pd.date_range(f'{p0}-01-01', f'{p1}-12-31', freq='D')
COUNTS = {}
for loc, rstem, sstem, reg in LOCATIONS:
    P = read_rain(rstem)
    for a, b in MASK.get(loc, []):
        P.loc[a:b] = np.nan
    P = P.reindex(idx)
    S = dhmz_daily_max(remove_running_mean(read_coex_hourly(sstem))).reindex(idx)
    ok = P.notna() & S.notna()
    comp = ok.groupby(idx.year).mean()
    ok &= pd.Series(idx.year, index=idx).map(comp >= MIN_YEAR_COMPLETENESS).values
    pe = (P > P[ok].quantile(Q)) & ok
    se = (S > S[ok].quantile(Q)) & ok
    C = pd.DataFrame({'n': ok, 'nP': pe, 'nS': se, 'nJ': pe & se}).groupby(idx.year).sum()
    COUNTS[loc] = C.reindex(years, fill_value=0).values.astype(float)
    print('counted', loc)

locs = [l[0] for l in LOCATIONS]
regs = {l[0]: l[3] for l in LOCATIONS}
first = years < SPLIT_YEAR
second = ~first
names = ['rain', 'surge', 'dependence', 'joint']
obs = np.array([log_ratios(COUNTS[l], first, second) for l in locs])     # (loc, 4)


# =============================================================================
# Block permutation (circular blocks of BLOCK_LEN years, block order shuffled)
# =============================================================================
BLOCK_LENS = [1, 5, 10]
ny = len(years); n1 = first.sum()
out = []
for L in BLOCK_LENS:
    perm = np.empty((N_PERM, len(locs), 4))
    for k in range(N_PERM):
        sh = np.roll(np.arange(ny), -rng.integers(ny))
        blocks = [sh[i:i + L] for i in range(0, ny, L)]
        order = np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])
        f_ = np.zeros(ny, bool); f_[order[:n1]] = True
        for j, l in enumerate(locs):
            perm[k, j] = log_ratios(COUNTS[l], f_, ~f_)
    p_loc = (np.abs(perm) >= np.abs(obs)[None]).mean(0)
    ranks = np.abs(perm)
    for m, nm in enumerate(names):
        srt = np.sort(ranks[:, :, m], axis=0)
        pp = np.empty((N_PERM, len(locs)))
        for j in range(len(locs)):
            pp[:, j] = 1 - np.searchsorted(srt[:, j], ranks[:, j, m], side='left') / N_PERM
        k_obs = int((p_loc[:, m] < ALPHA).sum())
        out.append(dict(block_years=L, component=nm, n_local_sig=k_obs,
                        local_sig=';'.join(np.array(locs)[p_loc[:, m] < ALPHA]),
                        p_field_count=round(((pp < ALPHA).sum(1) >= k_obs).mean(), 4),
                        mean_dln=round(obs[:, m].mean(), 3),
                        p_field_mean=round((np.abs(perm[:, :, m].mean(1)) >= abs(obs[:, m].mean())).mean(), 4)))
R = pd.DataFrame(out)
R.to_csv(os.path.join(OUT_DIR, 'trend_field_significance_block_permutation.csv'), index=False)
print(R.to_string(index=False))
