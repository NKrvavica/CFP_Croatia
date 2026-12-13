# -*- coding: utf-8 -*-
"""
step4_trends.py

Temporal change in joint rainfall and storm surge extremes, 1961 to 2023, at
the 16 locations with long DHMZ records (Sects. 2.8 and 3.5).

Pairing as in step1_pairing_qc.py (DHMZ day 06 UTC to 06 UTC, labelled with the
end day; surge = daily maximum of the QC CoExMed series).

Analyses
    1. annual number of joint exceedance days, P > P_Q and S > S_Q on the same
       day (thresholds over the whole period), with the modified Mann Kendall
       test (Hamed and Rao, 1998) and Sen slope; field significance as the
       number of significant locations compared with the number expected by
       chance (binomial)
    2. moving windows (WINDOW years, step 1 year): LMF at Q and Kendall tau of
       rainfall on surge peak days (S > S_Q, declustered, +/- 1 day)
    3. decomposition of the change in joint days between the first and the
       second half of the record. With N = n_days * pP * pS * LMF:
           dlnN = dln pP + dln pS + dln LMF
       i.e. contributions of rainfall extremes, surge extremes and dependence
       (thresholds fixed over the whole period)

Outputs (processed_data/Step4)
    trend_annual_joint_counts.csv     year x location
    trend_mk.csv                      MK statistics per location and variable
    trend_moving_windows.csv          window centre, location, LMF, tau
    trend_decomposition.csv           first vs second half, contributions
    fig_trend_moving.png              moving window LMF and tau by region


"""

import os
import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats
import matplotlib.pyplot as plt

# Repository root: this script lives in <root>/code
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# =============================================================================
# INPUTS
# =============================================================================
RAIN_DIR = os.path.join(ROOT, 'data', 'rainfall')
SURGE_DIR = os.path.join(ROOT, 'data', 'coexmed', 'QC_surge')
OUT_DIR = os.path.join(ROOT, 'processed_data', 'Step4')
PERIOD = (1961, 2023)
Q = 0.95
WINDOW = 30
MIN_YEAR_COMPLETENESS = 0.8
DAY_START_UTC_HOUR = 6
RUNMEAN_HOURS = 8766             # centred running mean removed from hourly surge (365.25 d)
RUNMEAN_MIN_FRAC = 0.5           # minimum share of valid hours in the window
ALPHA = 0.05
MASK = {'Skradin': [('1987-12-01', '1988-02-29')]}

# (location, rainfall stem, surge nc stem, region)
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


# =============================================================================
# FUNCTIONS
# =============================================================================
def read_rain(stem):
    f = os.path.join(RAIN_DIR, f'4seaflood_rainfall_{stem}_daily.tab')
    d = pd.read_csv(f, sep='\t', header=0, names=['date', 'P'], parse_dates=['date'])
    d['P'] = pd.to_numeric(d['P'], errors='coerce')
    return d.set_index('date')['P'].asfreq('D')


def remove_running_mean(s, window_h=None, min_frac=None):
    """Subtract the centred 365 day running mean from an hourly series.
    Removes mean sea level drift and interannual to decadal variability of the
    mean level, which the tide gauges do not confirm in CoExMed (see step4c)."""
    window_h = RUNMEAN_HOURS if window_h is None else window_h
    min_frac = RUNMEAN_MIN_FRAC if min_frac is None else min_frac
    h = s.asfreq('h')
    m = h.rolling(window_h, center=True, min_periods=int(min_frac * window_h)).mean()
    return (h - m).reindex(s.index)

def read_surge_daily(stem):
    f = os.path.join(SURGE_DIR, f'4seaflood_coexmed_{stem}_elev_qc_1950-2023.nc')
    with xr.open_dataset(f, decode_times=False) as ds:
        t = (REF_DATE + pd.to_timedelta(ds['time'].values.astype(float), unit='s')).round('h')
        s = pd.Series(ds['elev_wavedpt'].values.astype(float), index=t)
    s = remove_running_mean(s[~s.index.duplicated()].sort_index())
    key = (s.index - pd.Timedelta(hours=DAY_START_UTC_HOUR)).floor('D') + pd.Timedelta(days=1)
    g = s.groupby(key)
    m = g.max()
    m[g.count() < 20] = np.nan
    return m.asfreq('D')


def mk_modified(x):
    """Modified Mann Kendall (Hamed and Rao, 1998). Returns S, z, p, Sen slope."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    s = sum(np.sign(x[j] - x[i]) for i in range(n - 1) for j in range(i + 1, n))
    _, tie_counts = np.unique(x, return_counts=True)
    var_s = (n * (n - 1) * (2 * n + 5) - np.sum(tie_counts * (tie_counts - 1) * (2 * tie_counts + 5))) / 18
    # variance correction from significant autocorrelation of detrended ranks
    slope = np.median([(x[j] - x[i]) / (j - i) for i in range(n - 1) for j in range(i + 1, n)])
    r = stats.rankdata(x - slope * np.arange(n))
    r = r - r.mean()
    acf = np.array([np.sum(r[:n - k] * r[k:]) / np.sum(r * r) for k in range(1, n - 1)])
    lim = 1.96 / np.sqrt(n)
    k = np.arange(1, n - 1)
    corr = 1 + 2 / (n * (n - 1) * (n - 2)) * np.sum(((n - k) * (n - k - 1) * (n - k - 2) * acf)[np.abs(acf) > lim])
    var_s *= max(corr, 1e-6)
    z = (s - np.sign(s)) / np.sqrt(var_s) if s != 0 else 0.0
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return s, z, p, slope


def tau_on_surge_peaks(P, S, q):
    thr = S.quantile(q)
    peaks = []
    for t in S[S > thr].sort_values(ascending=False).index:
        if all(abs((t - p).days) >= 3 for p in peaks):
            peaks.append(t)
    a = np.array([(S[t], P.loc[t - pd.Timedelta(days=1):t + pd.Timedelta(days=1)].max()) for t in peaks])
    return stats.kendalltau(a[:, 0], a[:, 1])[0] if len(a) > 20 else np.nan


# =============================================================================
# MAIN
# =============================================================================
p0, p1 = PERIOD
idx = pd.date_range(f'{p0}-01-01', f'{p1}-12-31', freq='D')
annual, mk_rows, mw_rows, dec_rows = {}, [], [], []
for loc, rstem, sstem, reg in LOCATIONS:
    P = read_rain(rstem)
    for a, b in MASK.get(loc, []):
        P.loc[a:b] = np.nan
    P = P.reindex(idx)
    S = read_surge_daily(sstem).reindex(idx)
    S[P.isna()] = np.nan
    ok = P.notna() & S.notna()
    comp = ok.groupby(idx.year).mean()
    good_years = comp[comp >= MIN_YEAR_COMPLETENESS].index
    pq, sq = P[ok].quantile(Q), S[ok].quantile(Q)
    pe, se = (P > pq) & ok, (S > sq) & ok
    je = pe & se
    yr = pd.DataFrame({'joint': je, 'pe': pe, 'se': se, 'ok': ok}).groupby(idx.year).sum()
    yr = yr.loc[good_years]
    # scale counts to a full year where a few days are missing
    scale = 365.25 / yr['ok']
    annual[loc] = (yr['joint'] * scale).round(2)
    for var in ['joint', 'pe', 'se']:
        s_, z, p, slope = mk_modified((yr[var] * scale).values)
        mk_rows.append(dict(location=loc, region=reg, variable=var, n_years=len(yr),
                            z=round(z, 2), p=round(p, 4), sen_slope_per_decade=round(slope * 10, 3)))
    # annual maximum surge trend
    smax = S.groupby(idx.year).max().loc[good_years]
    s_, z, p, slope = mk_modified(smax.values)
    mk_rows.append(dict(location=loc, region=reg, variable='S_annual_max', n_years=len(smax),
                        z=round(z, 2), p=round(p, 4), sen_slope_per_decade=round(slope * 10, 4)))

    # moving windows
    for y0 in range(p0, p1 - WINDOW + 2):
        w = (idx.year >= y0) & (idx.year < y0 + WINDOW) & ok
        Pw, Sw = P[w], S[w]
        a_ = (Pw > Pw.quantile(Q)); b_ = (Sw > Sw.quantile(Q))
        lmf = (a_ & b_).mean() / (a_.mean() * b_.mean())
        mw_rows.append(dict(location=loc, region=reg, centre=y0 + WINDOW / 2,
                            LMF=round(lmf, 3), tau_condS=round(tau_on_surge_peaks(Pw, Sw, Q), 3)))

    # decomposition first half vs second half (fixed thresholds)
    half = p0 + (p1 - p0 + 1) // 2
    parts = {}
    for name, m in [('first', idx.year < half), ('second', idx.year >= half)]:
        o = ok & m
        n = o.sum()
        pP, pS, pJ = pe[o].mean(), se[o].mean(), je[o].mean()
        parts[name] = dict(n_days=n, pP=pP, pS=pS, LMF=pJ / (pP * pS), N_per_yr=pJ * 365.25)
    f, s2 = parts['first'], parts['second']
    dlnN = np.log(s2['N_per_yr'] / f['N_per_yr'])
    dec_rows.append(dict(location=loc, region=reg, split_year=half,
                         joint_per_yr_first=round(f['N_per_yr'], 2), joint_per_yr_second=round(s2['N_per_yr'], 2),
                         change_pct=round(100 * (np.exp(dlnN) - 1), 1),
                         contrib_rain=round(np.log(s2['pP'] / f['pP']), 3),
                         contrib_surge=round(np.log(s2['pS'] / f['pS']), 3),
                         contrib_dependence=round(np.log(s2['LMF'] / f['LMF']), 3),
                         dlnN=round(dlnN, 3)))
    print('done', loc)

pd.DataFrame(annual).to_csv(os.path.join(OUT_DIR, 'trend_annual_joint_counts.csv'))
MK = pd.DataFrame(mk_rows)
MK.to_csv(os.path.join(OUT_DIR, 'trend_mk.csv'), index=False)
MW = pd.DataFrame(mw_rows)
MW.to_csv(os.path.join(OUT_DIR, 'trend_moving_windows.csv'), index=False)
DEC = pd.DataFrame(dec_rows)
DEC.to_csv(os.path.join(OUT_DIR, 'trend_decomposition.csv'), index=False)

# field significance: number of significant locations vs binomial expectation
for var in ['joint', 'pe', 'se', 'S_annual_max']:
    sub = MK[MK.variable == var]
    k = int((sub.p < ALPHA).sum())
    p_field = 1 - stats.binom.cdf(k - 1, len(sub), ALPHA)
    print(f'{var}: {k} of {len(sub)} significant, field p = {p_field:.3f}, '
          f'positive z: {(sub.z > 0).sum()}')

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for reg, g in MW.groupby('region'):
    m = g.groupby('centre')[['LMF', 'tau_condS']].mean()
    ax[0].plot(m.index, m.LMF, label=reg)
    ax[1].plot(m.index, m.tau_condS, label=reg)
ax[0].set_ylabel(f'LMF (q = {Q})')
ax[1].set_ylabel('Kendall tau, rainfall on surge peak days')
for a in ax:
    a.set_xlabel(f'centre of {WINDOW} year window')
    a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'fig_trend_moving.png'), dpi=200)
plt.show()
print(DEC.to_string(index=False))
