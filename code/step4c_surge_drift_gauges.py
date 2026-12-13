# -*- coding: utf-8 -*-
"""
step4c_surge_drift_gauges.py

Comparison of the long-term behaviour of the CoExMed surge with the tide
gauges (Sects. 2.3 and 3.5). The comparison shows that the gauges do not
confirm the interannual and decadal changes of the modelled mean level, which
is why a centred 365-day running mean is removed from the surge in all steps.

For each gauge and its CoExMed node:
    observed residual  = total sea level minus UTide tide (year by year fit,
                         no long period constituents)
    model              = CoExMed elev_wavedpt
Series compared (daily maxima on the DHMZ day):
    obs_filtered       observed residual, 365 day running mean removed
    mod_raw            CoExMed without filtering
    mod_filtered       CoExMed, 365 day running mean removed
Statistics, for the gauge's own record and for the period common to all
gauges (COMMON):
    Sen slope and modified MK p of the annual maximum
    log ratio of P(S > q) between the two halves (fixed threshold Q)
    Sen slope of the model annual mean
    correlation of the linearly detrended annual means, observed vs model
    (observed annual mean contains mean sea level, hence the detrending)

Part B: independent test of the dependence change with OBSERVED surge.
    At Bakar (record 1950 to 2022) the change in LMF between 1961 to 1991 and
    1992 to 2022 is computed with the observed residual and with CoExMed, for
    the nearby rainfall stations in BAKAR_RAIN. Permutation test of whole years
    (N_PERM).

Outputs (processed_data/Step4)
    surge_drift_gauges.csv
    bakar_obs_dependence_change.csv
    fig_surge_drift_gauges.png


"""

import os
import re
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
MEAS_DIR = os.path.join(ROOT, 'data', 'tide_gauges')
COEX_DIR = os.path.join(ROOT, 'data', 'coexmed')
OUT_DIR = os.path.join(ROOT, 'processed_data', 'Step4')
# gauge: (file, format, UTC offset of file, CoExMed nc relative to COEX_DIR, lat)
GAUGES = {
    'Bakar': ('bakar.csv', 'hhi', 1,
              os.path.join('QC_surge', '4seaflood_coexmed_Location_Kraljevica_elev_qc_1950-2023.nc'), 45.3065),
    'Golubinka_vs_Zadar': ('golubinka h.csv', 'hv', 1,
                           os.path.join('QC_surge', '4seaflood_coexmed_Location_Zadar_elev_qc_1950-2023.nc'), 44.2565),
    'Prosika': ('prosika h.csv', 'hv', 1,
                '4seaflood_coexmed_Location_Prosika_elev_1950-2023.nc', 43.8442),
    'Ustava_usce': ('ustava usce nizv h.csv', 'hv', 1,
                    '4seaflood_coexmed_Location_Mala_Neretva_elev_1950-2023.nc', 43.0086),
}
LAST_YEAR = 2022
RAIN_DIR = os.path.join(ROOT, 'data', 'rainfall')
BAKAR_RAIN = ['bakar_1951_2023', 'hreljin_1950_2023', 'rijeka_1950_2023']
B_PERIOD = (1961, 2022)
SPLIT_YEAR = 1992
N_PERM = 2000
SEED = 1
COMMON = (1995, 2020)
Q = 0.95
LONG_PERIOD_CPH = 1 / 30.0
MIN_YEAR_COVERAGE = 0.6
MIN_YEAR_COMPLETENESS = 0.8
MAX_ABS_JUMP_M = 0.5
DAY_START_UTC_HOUR = 6
RUNMEAN_HOURS = 8766             # centred running mean removed from hourly surge (365.25 d)
RUNMEAN_MIN_FRAC = 0.5           # minimum share of valid hours in the window
REF_DATE = pd.Timestamp('1950-01-01')
os.makedirs(OUT_DIR, exist_ok=True)


# =============================================================================
# FUNCTIONS
# =============================================================================
def read_hhi(path, utc_off):
    d = pd.read_csv(path, skiprows=1)
    t = pd.to_datetime(dict(year=d.Year, month=d.Month, day=d.Day, hour=d.Hour))
    z = pd.to_numeric(d['Sea Level (cm)'], errors='coerce') / 100.0
    z[~d.Flag.isin([1, 2, 3])] = np.nan
    s = pd.Series(z.values, index=t - pd.Timedelta(hours=utc_off))
    return s[~s.index.duplicated()].sort_index()


def read_hv(path, utc_off):
    rows = []
    with open(path, encoding='cp1250') as f:
        for line in f:
            if line.startswith('Satni') or ';' not in line:
                continue
            parts = line.split(';')
            ts, val = parts[0].strip(), parts[1].strip()
            if not val:
                continue
            m = re.match(r'(\d+)\.\s*(\d+)\.\s*(\d{4})\s+(\d+)', ts)
            if not m:
                continue
            dd, mo, yy, hh = map(int, m.groups())
            rows.append((pd.Timestamp(yy, mo, dd, hh), float(val.replace(',', '.')) / 100.0))
    s = pd.Series(dict(rows)).sort_index()
    s.index = s.index - pd.Timedelta(hours=utc_off)
    return s


def read_coex(path):
    with xr.open_dataset(path, decode_times=False) as ds:
        t = (REF_DATE + pd.to_timedelta(ds['time'].values.astype(float), unit='s')).round('h')
        s = pd.Series(ds['elev_wavedpt'].values.astype(float), index=t)
    return s[~s.index.duplicated()].sort_index()


def despike(s):
    d1, d2 = s.diff(), -s.diff(-1)
    spike = (d1.abs() > MAX_ABS_JUMP_M) & (d2.abs() > MAX_ABS_JUMP_M) & (np.sign(d1) == np.sign(d2))
    return s.mask(spike)


def tidal_residual(s, lat):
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


def dhmz_daily_max(s, min_hours=20):
    key = (s.index - pd.Timedelta(hours=DAY_START_UTC_HOUR)).floor('D') + pd.Timedelta(days=1)
    g = s.groupby(key)
    m = g.max()
    m[g.count() < min_hours] = np.nan
    return m


def mk_modified(x):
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


def detrend(y):
    x = np.arange(len(y))
    b = np.polyfit(x, y, 1)
    return y - np.polyval(b, x)


# =============================================================================
# MAIN
# =============================================================================
rows, annual_means = [], {}
for gauge, (fn, fmt, off, nc, lat) in GAUGES.items():
    path = os.path.join(MEAS_DIR, fn)
    obs = despike(read_hhi(path, off) if fmt == 'hhi' else read_hv(path, off))
    res = tidal_residual(obs, lat)                      # annual mean kept
    mod = read_coex(os.path.join(COEX_DIR, nc))
    hourly = pd.DataFrame({'obs': res, 'mod': mod.reindex(res.index)}).dropna()
    hourly = hourly[hourly.index.year <= LAST_YEAR]
    cov = hourly.groupby(hourly.index.year).size() / 8760
    yrs_ok = cov[cov >= MIN_YEAR_COMPLETENESS].index
    hourly = hourly[hourly.index.year.isin(yrs_ok)]
    am = hourly.groupby(hourly.index.year).mean()
    annual_means[gauge] = am
    daily = pd.DataFrame({'obs_filtered': dhmz_daily_max(remove_running_mean(hourly['obs'])),
                          'mod_raw': dhmz_daily_max(hourly['mod']),
                          'mod_filtered': dhmz_daily_max(remove_running_mean(hourly['mod']))}).dropna()
    periods = {'own': (int(yrs_ok.min()), int(yrs_ok.max())), 'common': COMMON}
    for pname, (a, b) in periods.items():
        d = daily[(daily.index.year >= a) & (daily.index.year <= b)]
        yy = d.index.year
        mid = a + (b - a + 1) // 2
        amy = am.loc[a:b]
        r_am = np.corrcoef(detrend(amy['obs'].values), detrend(amy['mod'].values))[0, 1]
        _, p_am, sl_am = mk_modified(amy['mod'].values)
        for col in d.columns:
            s = d[col]
            amax = s.groupby(yy).max()
            z, p, sl = mk_modified(amax.values)
            thr = s.quantile(Q)
            dln = np.log((s[yy >= mid] > thr).mean() / (s[yy < mid] > thr).mean())
            rows.append(dict(gauge=gauge, period=pname, first=a, last=b, n_years=len(amax),
                             series=col, amax_sen_cm_per_decade=round(1000 * sl, 2),
                             amax_p=round(p, 3), dln_pS_halves=round(dln, 3),
                             mod_annual_mean_sen_cm_per_decade=round(1000 * sl_am, 2),
                             mod_annual_mean_p=round(p_am, 3),
                             r_detrended_annual_mean=round(r_am, 2)))
    print('done', gauge)

R = pd.DataFrame(rows)
R.to_csv(os.path.join(OUT_DIR, 'surge_drift_gauges.csv'), index=False)
print(R.pivot_table(index=['gauge', 'period'], columns='series',
                    values=['amax_sen_cm_per_decade', 'dln_pS_halves']).round(2).to_string())
print(R.drop_duplicates(['gauge', 'period'])[['gauge', 'period', 'first', 'last',
      'mod_annual_mean_sen_cm_per_decade', 'mod_annual_mean_p', 'r_detrended_annual_mean']].to_string(index=False))

fig, ax = plt.subplots(1, len(GAUGES), figsize=(4 * len(GAUGES), 3.5), sharey=True)
for a, (g, am) in zip(ax, annual_means.items()):
    a.plot(am.index, 100 * (am['obs'] - am['obs'].mean()), 'k.-', label='observed residual')
    a.plot(am.index, 100 * (am['mod'] - am['mod'].mean()), '.-', color='tab:red', label='CoExMed')
    a.set_title(g, fontsize=9)
    a.set_xlabel('year')
ax[0].set_ylabel('annual mean anomaly (cm)')
ax[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'fig_surge_drift_gauges.png'), dpi=200)

# =============================================================================
# PART B: dependence change with observed surge at Bakar
# =============================================================================
def read_rain(stem):
    d = pd.read_csv(os.path.join(RAIN_DIR, f'4seaflood_rainfall_{stem}_daily.tab'), sep='\t',
                    header=0, names=['date', 'P'], parse_dates=['date'])
    d['P'] = pd.to_numeric(d['P'], errors='coerce')
    return d.set_index('date')['P']


def dln_lmf(C, f):
    A, B = C[f].sum(0), C[~f].sum(0)
    return np.log((B[3] * B[0] / (B[1] * B[2])) / (A[3] * A[0] / (A[1] * A[2])))


rng = np.random.default_rng(SEED)
fn, fmt, off, nc, lat = GAUGES['Bakar']
res_b = remove_running_mean(tidal_residual(despike(read_hhi(os.path.join(MEAS_DIR, fn), off)), lat))
mod_b = read_coex(os.path.join(COEX_DIR, nc))
brows = []
for stem in BAKAR_RAIN:
    D = pd.DataFrame({'P': read_rain(stem), 'obs': dhmz_daily_max(res_b),
                      'mod_filtered': dhmz_daily_max(remove_running_mean(mod_b)),
                      'mod_raw': dhmz_daily_max(mod_b)}).dropna()
    D = D[(D.index.year >= B_PERIOD[0]) & (D.index.year <= B_PERIOD[1])]
    yrs = np.unique(D.index.year)
    f = yrs < SPLIT_YEAR
    pe = D.P > D.P.quantile(Q)
    for col in ['obs', 'mod_filtered', 'mod_raw']:
        se = D[col] > D[col].quantile(Q)
        C = (pd.DataFrame({'n': 1, 'a': pe, 'b': se, 'j': pe & se}).groupby(D.index.year).sum()
             .reindex(yrs).values.astype(float))
        o = dln_lmf(C, f)
        pp = []
        for _ in range(N_PERM):
            g = np.zeros(len(yrs), bool)
            g[rng.permutation(len(yrs))[:f.sum()]] = True
            pp.append(dln_lmf(C, g))
        brows.append(dict(rain_station=stem, surge=col, n_days=len(D),
                          dln_LMF=round(o, 3), p_perm=round((np.abs(pp) >= abs(o)).mean(), 3)))
BD = pd.DataFrame(brows)
BD.to_csv(os.path.join(OUT_DIR, 'bakar_obs_dependence_change.csv'), index=False)
print(BD.to_string(index=False))
plt.show()
