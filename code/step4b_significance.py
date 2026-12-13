# -*- coding: utf-8 -*-
"""
step4b_significance.py

Significance of the changes found in step4_trends.py and an independent check
of the CoExMed surge trend against the Bakar tide gauge.

Part A  Change in dependence between 1961 to 1991 and 1992 to 2023
    For each location, with thresholds fixed over the whole period (Q), the
    log ratios of the second to the first half are computed for
        pP   (rain exceedance probability)
        pS   (surge exceedance probability)
        LMF  (joint probability / (pP pS))
    Inference:
      * block bootstrap by year within each half (N_BOOT) -> 90 % interval
      * permutation test: whole years are randomly reassigned to the two halves
        (N_PERM). The SAME permutation is applied to all locations, which keeps
        the spatial correlation between stations (Livezey and Chen, 1983, type
        field test). Local p value = share of permutations with |stat| >= |obs|.
      * field significance: (i) the number of locally significant stations and
        (ii) the mean log ratio over stations, both compared with their
        permutation distributions.

Part B  Bakar tide gauge versus CoExMed (Kraljevica node), long record
    Observed residual = total sea level minus UTide tide (year by year fit,
    no long period constituents), 365 day running mean removed. The CoExMed series is
    tested both raw and with the 365 day running mean removed.
    Daily maxima on the DHMZ day; for each period in B_PERIODS:
      * modified Mann Kendall and Sen slope of the annual maximum
      * MK of the annual number of days above the Q quantile
      * log ratio of pS between the two halves of the period

Outputs (processed_data/Step4)
    trend_dependence_change_significance.csv
    trend_field_significance.csv
    bakar_vs_coexmed_trends.csv
    bakar_vs_coexmed_annual.csv
    fig_bakar_vs_coexmed.png
    fig_dependence_change.png


"""

import os
import numpy as np
import pandas as pd
import xarray as xr
import utide
from scipy import stats
import matplotlib.pyplot as plt

# Repository root: this script lives in <root>/code
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# =============================================================================
# INPUTS
# =============================================================================
RAIN_DIR = os.path.join(ROOT, 'data', 'rainfall')
SURGE_DIR = os.path.join(ROOT, 'data', 'coexmed', 'QC_surge')
MEAS_DIR = os.path.join(ROOT, 'data', 'tide_gauges')
OUT_DIR = os.path.join(ROOT, 'processed_data', 'Step4')
PERIOD = (1961, 2023)
SPLIT_YEAR = 1992            # first half: PERIOD[0] .. SPLIT_YEAR-1
Q = 0.95
N_BOOT = 1000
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



# Part B
BAKAR_FILE = 'bakar.csv'          # HHI format, UTC+1, flags 1..3 accepted
BAKAR_UTC_OFFSET = 1
BAKAR_LAT = 45.3065
BAKAR_NODE = 'Location_Kraljevica'
B_PERIODS = [(1950, 2022), (1961, 2022)]
LONG_PERIOD_CPH = 1 / 30.0
MIN_YEAR_COVERAGE = 0.6
MAX_ABS_JUMP_M = 0.5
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


def read_hhi(path, utc_off):
    d = pd.read_csv(path, skiprows=1)
    t = pd.to_datetime(dict(year=d.Year, month=d.Month, day=d.Day, hour=d.Hour))
    z = pd.to_numeric(d['Sea Level (cm)'], errors='coerce') / 100.0
    z[~d.Flag.isin([1, 2, 3])] = np.nan
    s = pd.Series(z.values, index=t - pd.Timedelta(hours=utc_off))
    return s[~s.index.duplicated()].sort_index()


def despike(s):
    d1, d2 = s.diff(), -s.diff(-1)
    spike = (d1.abs() > MAX_ABS_JUMP_M) & (d2.abs() > MAX_ABS_JUMP_M) & (np.sign(d1) == np.sign(d2))
    return s.mask(spike)


def tidal_residual(s, lat):
    """Year by year UTide fit without long period constituents."""
    full = s.asfreq('h')
    out = pd.Series(np.nan, index=full.index)
    names = None
    for y, g in full.groupby(full.index.year):
        if g.notna().sum() < MIN_YEAR_COVERAGE * 8760:
            continue
        tt = g.index
        ok = g.notna().values
        if names is None:
            c0 = utide.solve(tt[ok], g.values[ok], lat=lat, method='ols',
                             conf_int='none', verbose=False, constit='auto')
            names = [str(n) for n, f in zip(c0.name, c0.aux.frq) if f >= LONG_PERIOD_CPH]
        coef = utide.solve(tt[ok], g.values[ok], lat=lat, method='ols',
                           conf_int='none', verbose=False, constit=names, trend=False)
        out.loc[g.index] = g.values - utide.reconstruct(tt, coef, verbose=False).h
    return out


def remove_running_mean(s, window_h=None, min_frac=None):
    """Subtract the centred 365 day running mean from an hourly series."""
    window_h = RUNMEAN_HOURS if window_h is None else window_h
    min_frac = RUNMEAN_MIN_FRAC if min_frac is None else min_frac
    h = s.asfreq('h')
    m = h.rolling(window_h, center=True, min_periods=int(min_frac * window_h)).mean()
    return (h - m).reindex(s.index)


def mk_modified(x):
    """Modified Mann Kendall (Hamed and Rao, 1998): z, p, Sen slope."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    s = sum(np.sign(x[j] - x[i]) for i in range(n - 1) for j in range(i + 1, n))
    _, tc = np.unique(x, return_counts=True)
    var_s = (n * (n - 1) * (2 * n + 5) - np.sum(tc * (tc - 1) * (2 * tc + 5))) / 18
    slope = np.median([(x[j] - x[i]) / (j - i) for i in range(n - 1) for j in range(i + 1, n)])
    r = stats.rankdata(x - slope * np.arange(n))
    r = r - r.mean()
    acf = np.array([np.sum(r[:n - k] * r[k:]) / np.sum(r * r) for k in range(1, n - 1)])
    k = np.arange(1, n - 1)
    sig = np.abs(acf) > 1.96 / np.sqrt(n)
    corr = 1 + 2 / (n * (n - 1) * (n - 2)) * np.sum(((n - k) * (n - k - 1) * (n - k - 2) * acf)[sig])
    var_s *= max(corr, 1e-6)
    z = (s - np.sign(s)) / np.sqrt(var_s) if s != 0 else 0.0
    return z, 2 * (1 - stats.norm.cdf(abs(z))), slope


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

# bootstrap by year within each half
i1, i2 = np.flatnonzero(first), np.flatnonzero(second)
boot = np.empty((N_BOOT, len(locs), 4))
for b in range(N_BOOT):
    s1, s2 = rng.choice(i1, len(i1)), rng.choice(i2, len(i2))
    for j, l in enumerate(locs):
        C = COUNTS[l]
        boot[b, j] = log_ratios(np.vstack([C[s1], C[s2]]),
                                np.r_[np.ones(len(s1), bool), np.zeros(len(s2), bool)],
                                np.r_[np.zeros(len(s1), bool), np.ones(len(s2), bool)])

# joint permutation of years (same for all locations)
perm = np.empty((N_PERM, len(locs), 4))
n1 = first.sum()
for k in range(N_PERM):
    pidx = rng.permutation(len(years))
    f_ = np.zeros(len(years), bool)
    f_[pidx[:n1]] = True
    for j, l in enumerate(locs):
        perm[k, j] = log_ratios(COUNTS[l], f_, ~f_)

p_loc = (np.abs(perm) >= np.abs(obs)[None]).mean(0)              # (loc, 4)
rows = []
for j, l in enumerate(locs):
    r = dict(location=l, region=regs[l])
    for m, nm in enumerate(names):
        r[f'dln_{nm}'] = round(obs[j, m], 3)
        r[f'{nm}_ci05'] = round(np.nanpercentile(boot[:, j, m], 5), 3)
        r[f'{nm}_ci95'] = round(np.nanpercentile(boot[:, j, m], 95), 3)
        r[f'{nm}_p_perm'] = round(p_loc[j, m], 4)
    rows.append(r)
SIG = pd.DataFrame(rows)
SIG.to_csv(os.path.join(OUT_DIR, 'trend_dependence_change_significance.csv'), index=False)

# field significance
frows = []
p_perm_loc = np.empty((N_PERM, len(locs), 4))
# local p values of each permutation sample against the permutation distribution
ranks = np.abs(perm)
for m in range(4):
    sorted_abs = np.sort(ranks[:, :, m], axis=0)
    for j in range(len(locs)):
        p_perm_loc[:, j, m] = 1 - np.searchsorted(sorted_abs[:, j], ranks[:, j, m], side='left') / N_PERM
for m, nm in enumerate(names):
    k_obs = int((p_loc[:, m] < ALPHA).sum())
    k_perm = (p_perm_loc[:, :, m] < ALPHA).sum(1)
    mean_obs = obs[:, m].mean()
    mean_perm = perm[:, :, m].mean(1)
    frows.append(dict(component=nm, n_locations=len(locs), n_local_sig=k_obs,
                      p_field_count=round((k_perm >= k_obs).mean(), 4),
                      n_positive=int((obs[:, m] > 0).sum()),
                      mean_dln=round(mean_obs, 3),
                      p_field_mean=round((np.abs(mean_perm) >= abs(mean_obs)).mean(), 4)))
FS = pd.DataFrame(frows)
FS.to_csv(os.path.join(OUT_DIR, 'trend_field_significance.csv'), index=False)
print(FS.to_string(index=False))
print(SIG[['location', 'dln_dependence', 'dependence_ci05', 'dependence_ci95', 'dependence_p_perm',
           'dln_surge', 'surge_p_perm']].to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 4))
x = np.arange(len(locs))
for m, (nm, c, dx) in enumerate(zip(['rain', 'surge', 'dependence'], ['tab:blue', 'tab:red', 'k'], [-0.2, 0, 0.2])):
    lo = SIG[f'dln_{nm}'] - SIG[f'{nm}_ci05']
    hi = SIG[f'{nm}_ci95'] - SIG[f'dln_{nm}']
    ax.errorbar(x + dx, SIG[f'dln_{nm}'], yerr=[lo.clip(lower=0), hi.clip(lower=0)], fmt='o',
                color=c, ms=4, capsize=2, label=nm)
ax.axhline(0, color='grey', lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels(locs, rotation=60, fontsize=8)
ax.set_ylabel(f'log ratio {SPLIT_YEAR} to {p1} vs {p0} to {SPLIT_YEAR - 1}')
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'fig_dependence_change.png'), dpi=200)

# -----------------------------------------------------------------------------
# Robustness: LMF depends on the threshold level. With fixed thresholds and
# fewer surge exceedances in the second half, the effective quantile rises,
# which alone could raise LMF. Recompute dln LMF with thresholds specific to
# each half, and with the CoExMed 365 day running mean removed.
# -----------------------------------------------------------------------------
trows = []
for loc, rstem, sstem, reg in LOCATIONS:
    P = read_rain(rstem)
    for a, b in MASK.get(loc, []):
        P.loc[a:b] = np.nan
    P = P.reindex(idx)
    h = read_coex_hourly(sstem)
    for var, S in [('raw', dhmz_daily_max(h).reindex(idx)),
                   ('filtered', dhmz_daily_max(remove_running_mean(h)).reindex(idx))]:
        ok = P.notna() & S.notna()
        r = dict(location=loc, region=reg, surge=var)
        for mode in ['fixed', 'half_specific']:
            lm = []
            for m in [idx.year < SPLIT_YEAR, idx.year >= SPLIT_YEAR]:
                o = ok & m
                base = ok if mode == 'fixed' else o
                pe = (P > P[base].quantile(Q)) & o
                se = (S > S[base].quantile(Q)) & o
                lm.append((pe & se).sum() * o.sum() / (pe.sum() * se.sum()))
            r[f'dln_LMF_{mode}'] = round(np.log(lm[1] / lm[0]), 3)
        trows.append(r)
TC = pd.DataFrame(trows)
TC.to_csv(os.path.join(OUT_DIR, 'trend_dependence_threshold_check.csv'), index=False)
print(TC.groupby('surge')[['dln_LMF_fixed', 'dln_LMF_half_specific']].mean().round(3))

# =============================================================================
# PART B: Bakar vs CoExMed
# =============================================================================
obs_h = despike(read_hhi(os.path.join(MEAS_DIR, BAKAR_FILE), BAKAR_UTC_OFFSET))
res = remove_running_mean(tidal_residual(obs_h, BAKAR_LAT))
mod_h = read_coex_hourly(BAKAR_NODE)
series = {'Bakar_obs': dhmz_daily_max(res),
          'CoExMed_raw': dhmz_daily_max(mod_h),
          'CoExMed_filtered': dhmz_daily_max(remove_running_mean(mod_h))}
D = pd.DataFrame(series)
both = D.notna().all(axis=1)
D = D[both]
comp = D.groupby(D.index.year).size() / 365.25
good = comp[comp >= MIN_YEAR_COMPLETENESS].index
brows, annual = [], {}
for b0, b1 in B_PERIODS:
    sub = D[(D.index.year >= b0) & (D.index.year <= b1) & D.index.year.isin(good)]
    yy = sub.index.year
    mid = b0 + (b1 - b0 + 1) // 2
    for name in series:
        s = sub[name]
        amax = s.groupby(yy).max()
        thr = s.quantile(Q)
        cnt = (s > thr).groupby(yy).sum() / s.groupby(yy).size() * 365.25
        z1, pv1, sl1 = mk_modified(amax.values)
        z2, pv2, sl2 = mk_modified(cnt.values)
        pS1, pS2 = (s[yy < mid] > thr).mean(), (s[yy >= mid] > thr).mean()
        brows.append(dict(period=f'{b0}-{b1}', series=name, n_years=len(amax),
                          amax_z=round(z1, 2), amax_p=round(pv1, 4),
                          amax_sen_cm_per_decade=round(100 * 10 * sl1, 2),
                          count_z=round(z2, 2), count_p=round(pv2, 4),
                          count_sen_per_decade=round(10 * sl2, 2),
                          dln_pS_halves=round(np.log(pS2 / pS1), 3)))
        if (b0, b1) == B_PERIODS[0]:
            annual[f'{name}_amax'] = amax
            annual[f'{name}_count'] = cnt
BT = pd.DataFrame(brows)
BT.to_csv(os.path.join(OUT_DIR, 'bakar_vs_coexmed_trends.csv'), index=False)
AN = pd.DataFrame(annual)
AN.to_csv(os.path.join(OUT_DIR, 'bakar_vs_coexmed_annual.csv'))
print(BT.to_string(index=False))
print('daily max correlation obs vs model (filtered):',
      round(D['Bakar_obs'].corr(D['CoExMed_filtered']), 3))
print('annual max correlation:', round(AN['Bakar_obs_amax'].corr(AN['CoExMed_filtered_amax']), 3))

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for name, c in zip(series, ['k', 'tab:red', 'tab:orange']):
    ax[0].plot(AN.index, AN[f'{name}_amax'], '.-', color=c, label=name)
    ax[1].plot(AN.index, AN[f'{name}_count'], '.-', color=c, label=name)
ax[0].set_ylabel('annual maximum daily surge (m)')
ax[1].set_ylabel(f'days above the {Q} quantile per year')
for a in ax:
    a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'fig_bakar_vs_coexmed.png'), dpi=200)
plt.show()
