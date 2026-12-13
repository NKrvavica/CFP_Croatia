# -*- coding: utf-8 -*-
"""
validation_surge.py

Validation of the CoExMed storm surge against measured sea level at four tide
gauges (Sects. 2.4 and 3.1, Supplement S1).

Steps per gauge
    1. read hourly total sea level (Bakar: HHI format, UTC+1, quality flags;
       Croatian Waters gauges: 'dd.mm.yyyy hh;value' in cm, CET)
    2. convert to UTC, remove flagged and implausible values
    3. tidal analysis with UTide, year by year, without long-period
       constituents (frequency below LONG_PERIOD_CPH: SA, SSA, MSM, MM, MSF,
       MF, ...); residual = observed minus tide
    4. remove the centred 365-day running mean from the residual and from
       CoExMed in the same way (removes datum changes, mean sea level rise and
       interannual variability of the mean level)
    5. timing check: cross-correlation of the hourly residual and CoExMed for
       lags of -6 to +6 h
    6. hourly and daily maximum statistics (DHMZ day: 06:00 to 06:00 UTC,
       labelled with the end day)
    7. dependence with rainfall at a nearby DHMZ station, computed in the same
       way from observed and modelled surge on identical days

Model series compared with each gauge
    Bakar        CoExMed series of Kraljevica
    Golubinka    CoExMed series of Zadar (the gauge lies in a sheltered area
                 where the model has few and shallow cells)
    Prosika      CoExMed nodes nearest to the gauge
    Ustava Usce  CoExMed nodes nearest to the gauge (Mala Neretva)

Inputs (not distributed, see README)
    data/tide_gauges/*.csv, data/coexmed/*.nc, data/rainfall/*.tab

Outputs (processed_data/Validation)
    surge_obs_residual_{gauge}.csv   hourly observed residual (m, UTC; not distributed)
    validation_summary.csv           one row per gauge (Table 3)
    validation_lag_xcorr.csv         cross-correlation by lag
    fig_validation_{gauge}.png       time series of the largest event, scatter, QQ plot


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
RAIN_DIR = os.path.join(ROOT, 'data', 'rainfall')
OUT_DIR = os.path.join(ROOT, 'processed_data', 'Validation')

# gauge: (file, format, UTC offset of the file in hours, CoExMed file relative to
#         COEX_DIR, rainfall station file stem, lat)
GAUGES = {
    'Bakar': ('bakar.csv', 'hhi', 1,
              os.path.join('QC_surge', '4seaflood_coexmed_Location_Kraljevica_elev_qc_1950-2023.nc'),
              'bakar_1951_2023', 45.3065),
    'Golubinka_vs_Zadar': ('golubinka h.csv', 'hv', 1,
                           os.path.join('QC_surge', '4seaflood_coexmed_Location_Zadar_elev_qc_1950-2023.nc'),
                           'zadar_1961_2023', 44.2565),
    'Prosika': ('prosika h.csv', 'hv', 1,
                '4seaflood_coexmed_Location_Prosika_elev_1950-2023.nc',
                'biograd_1981_2023', 43.8442),
    'Ustava_usce': ('ustava usce nizv h.csv', 'hv', 1,
                    '4seaflood_coexmed_Location_Mala_Neretva_elev_1950-2023.nc',
                    'ploce_1978_2023', 43.0086),
}

PERIOD = (1981, 2020)
LONG_PERIOD_CPH = 1 / 30.0       # constituents slower than 1 cycle / 30 h are excluded
MIN_YEAR_COVERAGE = 0.6          # fraction of hours needed to run UTide for a year
MAX_ABS_JUMP_M = 0.5             # hourly jumps larger than this are treated as spikes
DAY_START_UTC_HOUR = 6           # DHMZ day 07 CET = 06 UTC, labelled with end day
RUNMEAN_HOURS = 8766             # centred running mean removed from hourly surge (365.25 d)
RUNMEAN_MIN_FRAC = 0.5           # minimum share of valid hours in the window
Q_DEP = 0.95
LAGS_H = range(-6, 7)
REF_DATE = pd.Timestamp('1950-01-01')
# event shown in the figure: rank of the observed daily maximum among events
# separated by more than EVENT_SEP_DAYS (1 = largest)
EVENT_RANK = {}
EVENT_SEP_DAYS = 10
# periods of observed records set to missing before the analysis. Prosika:
# the observed residual lies 0.2-0.45 m above the model for weeks, with a
# remaining tidal oscillation, in December 1990 and October-November 1992; no
# such offset occurs in wetter months (e.g. October-November 1993, November
# 2019), so a measurement problem is assumed and both periods are excluded.
MASK_OBS = {'Prosika': [('1990-12-01', '1991-01-03'), ('1992-10-07', '1992-11-30')]}
os.makedirs(OUT_DIR, exist_ok=True)


# =============================================================================
# READERS
# =============================================================================
def read_hhi(path, utc_off):
    d = pd.read_csv(path, skiprows=1)
    t = pd.to_datetime(dict(year=d.Year, month=d.Month, day=d.Day, hour=d.Hour))
    z = pd.to_numeric(d['Sea Level (cm)'], errors='coerce') / 100.0
    z[~d.Flag.isin([1, 2, 3])] = np.nan          # drop doubtful (4) and missing (9)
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


def read_rain(stem):
    f = os.path.join(RAIN_DIR, f'4seaflood_rainfall_{stem}_daily.tab')
    d = pd.read_csv(f, sep='\t', header=0, names=['date', 'P'], parse_dates=['date'])
    d['P'] = pd.to_numeric(d['P'], errors='coerce')
    return d.set_index('date')['P'].asfreq('D')


# =============================================================================
# PROCESSING HELPERS
# =============================================================================
def despike(s):
    """Remove isolated spikes: points that jump more than MAX_ABS_JUMP_M from
    both neighbours in opposite directions."""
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
        tt = g.index   # UTide 0.4 expects datetimes (numeric days fail silently)
        ok = g.notna().values
        if names is None:  # constituent list from an auto fit, minus long period
            c0 = utide.solve(tt[ok], g.values[ok], lat=lat, method='ols',
                             conf_int='none', verbose=False, constit='auto')
            names = [str(n) for n, f in zip(c0.name, c0.aux.frq) if f >= LONG_PERIOD_CPH]
        coef = utide.solve(tt[ok], g.values[ok], lat=lat, method='ols',
                           conf_int='none', verbose=False, constit=names,
                           trend=False)
        tide = utide.reconstruct(tt, coef, verbose=False).h
        out.loc[g.index] = g.values - tide
    return out, names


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


def dep_metrics(P, S):
    ok = P.notna() & S.notna()
    P, S = P[ok], S[ok]
    pe, se = P > P.quantile(Q_DEP), S > S.quantile(Q_DEP)
    lmf = (pe & se).mean() / (pe.mean() * se.mean())
    u, v = P.rank(pct=True), S.rank(pct=True)
    chi = ((u > Q_DEP) & (v > Q_DEP)).sum() / (u > Q_DEP).sum()
    # tau of rainfall on days of surge above Q_DEP (declustered, 3 days)
    thr = S.quantile(Q_DEP)
    peaks = []
    for t in S[S > thr].sort_values(ascending=False).index:
        if all(abs((t - p).days) >= 3 for p in peaks):
            peaks.append(t)
    smp = np.array([(S[t], P.loc[t - pd.Timedelta(days=1):t + pd.Timedelta(days=1)].max())
                    for t in peaks])
    tau = stats.kendalltau(smp[:, 0], smp[:, 1])[0] if len(smp) > 20 else np.nan
    return dict(n=len(P), LMF95=lmf, chi95=chi, tau_condS=tau)


# =============================================================================
# MAIN
# =============================================================================
p0, p1 = PERIOD
summary, xcorr_rows = [], []
for gauge, (fn, fmt, off, coex_nc, rain_stem, lat) in GAUGES.items():
    path = os.path.join(MEAS_DIR, fn)
    obs = read_hhi(path, off) if fmt == 'hhi' else read_hv(path, off)
    obs = despike(obs.loc[f'{p0 - 1}-12-31':f'{p1 + 1}-01-01'])
    for a, b in MASK_OBS.get(gauge, []):
        obs.loc[a:b] = np.nan
    res, names = tidal_residual(obs, lat)
    res = res.loc[f'{p0}-01-01':f'{p1}-12-31']
    mod = read_coex(os.path.join(COEX_DIR, coex_nc)).loc[f'{p0}-01-01':f'{p1}-12-31']
    H = pd.DataFrame({'obs': res, 'mod': mod}).dropna()
    H['obs'] = remove_running_mean(H['obs'])
    H['mod'] = remove_running_mean(H['mod'])
    H['obs'].to_csv(os.path.join(OUT_DIR, f'surge_obs_residual_{gauge}.csv'),
                    header=['surge_obs_m'], float_format='%.4f')

    # timing check
    for lag in LAGS_H:
        r = H['obs'].corr(H['mod'].shift(lag))
        xcorr_rows.append(dict(gauge=gauge, lag_h=lag, r=round(r, 4)))
    best_lag = max(LAGS_H, key=lambda L: H['obs'].corr(H['mod'].shift(L)))

    # hourly statistics
    e = H['mod'] - H['obs']
    rec = dict(gauge=gauge, years=round(len(H) / 8766, 1), first=H.index.min().date(),
               last=H.index.max().date(), n_constituents=len(names),
               best_lag_h=best_lag, r_hourly=round(H.obs.corr(H['mod']), 3),
               rmse_hourly_m=round(np.sqrt((e ** 2).mean()), 3),
               std_obs=round(H.obs.std(), 3), std_mod=round(H['mod'].std(), 3))

    # daily maxima on DHMZ day
    Dd = pd.DataFrame({'obs': dhmz_daily_max(H['obs']), 'mod': dhmz_daily_max(H['mod'])}).dropna()
    rec.update(r_daily_max=round(Dd.obs.corr(Dd['mod']), 3),
               spearman_daily_max=round(stats.spearmanr(Dd.obs, Dd['mod'])[0], 3))
    for q in [0.95, 0.99, 0.999]:
        rec[f'q{q}_obs'] = round(Dd.obs.quantile(q), 3)
        rec[f'q{q}_mod'] = round(Dd['mod'].quantile(q), 3)
    # agreement of extreme days: share of observed top 5% days also top 5% in model
    to = Dd.obs > Dd.obs.quantile(Q_DEP)
    tm = Dd['mod'] > Dd['mod'].quantile(Q_DEP)
    rec['hit_rate_top5pct'] = round((to & tm).sum() / to.sum(), 3)

    # dependence with rainfall from observed and modelled surge, same days
    P = read_rain(rain_stem)
    idx = Dd.index.intersection(P.dropna().index)
    mo = dep_metrics(P[idx], Dd.obs[idx])
    mm = dep_metrics(P[idx], Dd['mod'][idx])
    rec.update(rain_station=rain_stem, n_days_dep=mo['n'],
               LMF95_obs=round(mo['LMF95'], 2), LMF95_mod=round(mm['LMF95'], 2),
               chi95_obs=round(mo['chi95'], 3), chi95_mod=round(mm['chi95'], 3),
               tau_condS_obs=round(mo['tau_condS'], 3), tau_condS_mod=round(mm['tau_condS'], 3))
    summary.append(rec)

    # figure
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    rank = EVENT_RANK.get(gauge, 1)
    peaks = []
    for t in Dd.obs.sort_values(ascending=False).index:
        if all(abs((t - p).days) > EVENT_SEP_DAYS for p in peaks):
            peaks.append(t)
        if len(peaks) == rank:
            break
    top = peaks[-1]
    w = H.loc[top - pd.Timedelta(days=5):top + pd.Timedelta(days=5)]
    ax[0].plot(w.index, w.obs, 'k', label='observed residual')
    ax[0].plot(w.index, w['mod'], 'r', label='CoExMed')
    ax[0].set_title(f'{gauge}: ' + ('largest' if rank == 1 else 'second largest' if rank == 2 else f'rank {rank}') + ' observed event')
    ax[0].legend(fontsize=8)
    ax[0].tick_params(axis='x', rotation=45)
    ax[1].plot(Dd.obs, Dd['mod'], '.', ms=2, alpha=0.4)
    lim = [min(Dd.min()), max(Dd.max())]
    ax[1].plot(lim, lim, 'k--', lw=0.8)
    ax[1].set_xlabel('observed daily max (m)')
    ax[1].set_ylabel('CoExMed daily max (m)')
    ax[1].set_title(f'r = {rec["r_daily_max"]}')
    qs = np.linspace(0.5, 0.9995, 200)
    ax[2].plot(Dd.obs.quantile(qs), Dd['mod'].quantile(qs), 'o', ms=3)
    ax[2].plot(lim, lim, 'k--', lw=0.8)
    ax[2].set_xlabel('observed quantile (m)')
    ax[2].set_ylabel('CoExMed quantile (m)')
    ax[2].set_title('QQ of daily maxima')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f'fig_validation_{gauge}.png'), dpi=150)
    plt.close(fig)
    print('done', gauge)

S = pd.DataFrame(summary)
S.to_csv(os.path.join(OUT_DIR, 'validation_summary.csv'), index=False)
pd.DataFrame(xcorr_rows).to_csv(os.path.join(OUT_DIR, 'validation_lag_xcorr.csv'), index=False)
print(S.T.to_string())
