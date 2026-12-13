# -*- coding: utf-8 -*-
"""
step1_pairing_qc.py

Step 1: pairing of DHMZ daily rainfall with the daily maximum CoExMed storm
surge, data quality checks and basic dependence statistics (Sects. 2.3 and
2.5 of the paper).

    A. pairing of daily rainfall with the surge daily maximum on the DHMZ
       rainfall day
    B. data quality checks: runs of zero rainfall, missing days per month,
       homogeneity of annual rainfall totals and annual surge maxima
       (Pettitt and SNHT tests)
    C. dependence statistics: Kendall tau on conditional samples, joint
       exceedance counts, likelihood multiplication factor (LMF), chi
    D. diagnostics: LMF for surge shifted by -2 to +2 days (alignment check)
       and the season-adjusted LMF

DHMZ day convention
    The rainfall total labelled with date D is the amount from 07:00 CET on
    D-1 to 07:00 CET on D, i.e. 06:00 UTC on D-1 to 06:00 UTC on D (CET is
    used all year). The surge daily maximum for date D is therefore taken over
    the hourly values with 06:00 UTC on D-1 <= t < 06:00 UTC on D. CoExMed
    times are in UTC.

Inputs (not distributed, see README)
    data/rainfall/4seaflood_rainfall_{station}_daily.tab
    data/coexmed/QC_surge/4seaflood_coexmed_{location}_elev_qc_1950-2023.nc

Outputs (processed_data/Step1)
    paired_daily_P_S_{P0}_{P1}.csv     long table: date, location, P, S (not distributed)
    qc_rainfall_zero_runs.csv          zero runs >= ZERO_RUN_FLAG days
    qc_rainfall_missing_months.csv     number of missing days per location and month
    qc_homogeneity.csv                 Pettitt and SNHT on annual P total and annual S max
    diag_alignment_seasonality.csv     LMF by lag and season-adjusted LMF
    dependence_step1.csv               dependence statistics per location
    fig_step1_dependence.png           statistics ordered along the coast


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
OUT_DIR = os.path.join(ROOT, 'processed_data', 'Step1')

PERIOD = (1981, 2023)            # common analysis period
SURGE_HOMOG_PERIOD = (1950, 2023)  # period for the surge change point test
DAY_START_UTC_HOUR = 6           # 07 h CET
RUNMEAN_HOURS = 8766             # centred running mean removed from hourly surge (365.25 d)
RUNMEAN_MIN_FRAC = 0.5           # minimum share of valid hours in the window
LABEL_WITH_END_DAY = True        # DHMZ: total labelled with the day it ends
MIN_HOURS_PER_DAY = 20           # surge days with fewer hours are set to NaN
MIN_DAY_COMPLETENESS = 0.8       # yearly completeness used in the homogeneity test
ZERO_RUN_FLAG = 60               # days; zero runs at least this long are flagged
Q_JOINT = [0.95, 0.99]           # quantiles for joint exceedance counts and chi
Q_COND = 0.95                    # threshold for conditional sampling
DECLUSTER_DAYS = 3               # minimum separation of conditioning events
LAGS = [0, 1]                    # half window in days for conditional sampling
ALPHA = 0.05
# periods set to missing before pairing (documented data problems)
MASK = {'Skradin': [('1987-12-01', '1988-02-29')]}   # zero run while Sibenik recorded 267 mm

# (location, rainfall file stem, surge nc file, lat, lon); ordered roughly
# from north west to south east along the coast
LOCATIONS = [
    ('Umag', 'umag_1955_2022', 'Location_Umag', 45.4315, 13.5221),
    ('Porec', 'porec_1981_2023', 'Location_Porec', 45.2266, 13.5974),
    ('Rovinj', 'rovinj_1950_2023', 'Location_Rovinj', 45.0819, 13.6402),
    ('Pula', 'pula_1963_2023', 'Location_Pula', 44.8643, 13.8456),
    ('Rijeka', 'rijeka_1950_2023', 'Location_Rijeka', 45.3279, 14.4484),
    ('Kraljevica', 'hreljin_1950_2023', 'Location_Kraljevica', 45.2728, 14.5704),
    ('Crikvenica', 'crikvenica_1950_2023', 'Location_Crikvenica', 45.1754, 14.6902),
    ('Senj', 'senj_1950_2023', 'Location_Senj', 44.9909, 14.9027),
    ('Cres', 'cres_1981_2023', 'Location_Cres', 44.9597, 14.4064),
    ('Mali_Losinj', 'mali_losinj_1961_2023', 'Location_Mali_Losinj', 44.5315, 14.4707),
    ('Rab', 'rab_1978_2023', 'Location_Rab', 44.7565, 14.7603),
    ('Novalja', 'novalja_1953_2023', 'Location_Novalja', 44.5573, 14.8854),
    ('Pag', 'pag_1978_2023', 'Location_Pag', 44.4451, 15.0562),
    ('Zadar', 'zadar_1961_2023', 'Location_Zadar', 44.1193, 15.2389),
    ('Biograd', 'biograd_1981_2023', 'Location_Biograd', 43.9393, 15.4490),
    ('Sibenik', 'sibenik_1950_2023', 'Location_Sibenik', 43.7330, 15.8995),
    ('Skradin', 'skradin_1950_2023', 'River_mout_Skradin', 43.8166, 15.9232),
    ('Split', 'split_1950_2023', 'Location_Split', 43.5145, 16.4539),
    ('Supetar', 'supetar_1952_2023', 'Location_Supetar', 43.3820, 16.5505),
    ('Hvar', 'hvar_1958_2023', 'Location_Hvar', 43.1723, 16.4437),
    ('Jelsa', 'jelsa_1981_2023', 'Location_Jelsa', 43.1617, 16.6926),
    ('Komiza', 'komiza_1981_2023', 'Location_Komiza', 43.0449, 16.0908),
    ('Makarska', 'makarska_1981_2023', 'Location_Makarska', 43.2957, 17.0214),
    ('Korcula', 'korcula_1981_2023', 'Location_Korcula', 42.9594, 17.1343),
    ('Ploce', 'ploce_1978_2023', 'Location_Ploce', 43.0513, 17.4375),
    ('Dubrovnik', 'dubrovnik_1961_2023', 'Location_Dubrovnik', 42.6497, 18.0927),
]



REF_DATE = pd.Timestamp('1950-01-01')
os.makedirs(OUT_DIR, exist_ok=True)


# =============================================================================
# READERS
# =============================================================================
def read_rain(stem):
    """DHMZ daily rainfall (mm); blank cells are missing values."""
    f = os.path.join(RAIN_DIR, f'4seaflood_rainfall_{stem}_daily.tab')
    d = pd.read_csv(f, sep='\t', header=0, names=['date', 'P'], parse_dates=['date'])
    d['P'] = pd.to_numeric(d['P'], errors='coerce')
    return d.set_index('date')['P'].asfreq('D')


def remove_running_mean(s, window_h=None, min_frac=None):
    """Subtract the centred 365 day running mean from an hourly series.
    Removes mean sea level drift and interannual to decadal variability of the
    mean level, which the tide gauges do not confirm in CoExMed (see step4c_surge_drift_gauges.py)."""
    window_h = RUNMEAN_HOURS if window_h is None else window_h
    min_frac = RUNMEAN_MIN_FRAC if min_frac is None else min_frac
    h = s.asfreq('h')
    m = h.rolling(window_h, center=True, min_periods=int(min_frac * window_h)).mean()
    return (h - m).reindex(s.index)

def read_surge_daily(name):
    """Surge daily maximum on the DHMZ day (m) after removal of the 365 day
    running mean, plus the RAW hourly series (used in the homogeneity test)."""
    f = os.path.join(SURGE_DIR, f'4seaflood_coexmed_{name}_elev_qc_1950-2023.nc')
    with xr.open_dataset(f, decode_times=False) as ds:
        t = (REF_DATE + pd.to_timedelta(ds['time'].values.astype(float), unit='s')).round('h')
        s = pd.Series(ds['elev_wavedpt'].values.astype(float), index=t)
    s = s[~s.index.duplicated()].sort_index()
    sf = remove_running_mean(s)                 # paired surge: running mean removed
    key = (sf.index - pd.Timedelta(hours=DAY_START_UTC_HOUR)).floor('D')
    if LABEL_WITH_END_DAY:
        key = key + pd.Timedelta(days=1)
    g = sf.groupby(key)
    dmax = g.max()
    dmax[g.count() < MIN_HOURS_PER_DAY] = np.nan
    return dmax.asfreq('D'), s


# =============================================================================
# HOMOGENEITY TESTS
# =============================================================================
def pettitt(x):
    """Pettitt change point test; returns (index of change, approximate p)."""
    x = np.asarray(x, float)
    n = len(x)
    r = stats.rankdata(x)
    k = np.arange(1, n)
    u = 2 * np.cumsum(r)[:-1] - k * (n + 1)
    kmax = int(np.argmax(np.abs(u)))
    K = np.abs(u[kmax])
    p = 2 * np.exp(-6 * K ** 2 / (n ** 3 + n ** 2))
    return kmax + 1, min(p, 1.0)


def snht(x, n_sim=2000, seed=1):
    """Alexandersson SNHT for a single shift; p from Monte Carlo on white noise."""
    x = np.asarray(x, float)
    z = (x - x.mean()) / x.std(ddof=1)
    n = len(z)

    def tstat(z):
        c = np.cumsum(z)
        k = np.arange(1, len(z))
        z1 = c[:-1] / k
        z2 = (c[-1] - c[:-1]) / (len(z) - k)
        T = k * z1 ** 2 + (len(z) - k) * z2 ** 2
        return T.max(), int(np.argmax(T)) + 1

    T0, k0 = tstat(z)
    rng = np.random.default_rng(seed)
    sims = np.array([tstat(rng.standard_normal(n))[0] for _ in range(n_sim)])
    return k0, float((sims >= T0).mean())


# =============================================================================
# DEPENDENCE HELPERS
# =============================================================================
def decluster_peaks(series, thr, sep):
    """Indices of independent peaks above thr, at least sep days apart."""
    s = series.dropna()
    exc = s[s > thr]
    peaks = []
    for t, v in exc.sort_values(ascending=False).items():
        if all(abs((t - p).days) >= sep for p in peaks):
            peaks.append(t)
    return sorted(peaks)


def conditional_sample(cond, other, q, lag, sep):
    """Two-column sample: peaks of cond above quantile q (declustered), paired
    with the maximum of other within +/- lag days."""
    thr = cond.quantile(q)
    peaks = decluster_peaks(cond, thr, sep)
    rows = []
    for t in peaks:
        w = other.loc[t - pd.Timedelta(days=lag): t + pd.Timedelta(days=lag)]
        if w.notna().any():
            rows.append((cond.loc[t], w.max()))
    return np.array(rows)


def chi_empirical(u, v, q):
    """Empirical chi(q) = P(V > q | U > q) on uniform margins."""
    m = (u > q)
    return float(((u > q) & (v > q)).sum() / m.sum()) if m.sum() else np.nan


# =============================================================================
# MAIN LOOP
# =============================================================================
p0, p1 = PERIOD
long_rows, zero_rows, miss_rows, hom_rows, dep_rows = [], [], [], [], []

for name, rstem, snc, lat, lon in LOCATIONS:
    P_all = read_rain(rstem)
    for a, b in MASK.get(name, []):
        P_all.loc[a:b] = np.nan
    S_all, S_hourly = read_surge_daily(snc)

    # ---- A. pairing ---------------------------------------------------------
    idx = pd.date_range(f'{p0}-01-01', f'{p1}-12-31', freq='D')
    P = P_all.reindex(idx)
    S = S_all.reindex(idx)
    S[P.isna()] = np.nan                    # pair only where rainfall exists
    long_rows.append(pd.DataFrame({'date': idx, 'location': name,
                                   'P_mm': P.values, 'S_m': S.values}))

    # ---- B1. zero runs in rainfall (full record) ----------------------------
    z = (P_all == 0).astype(int)
    grp = (z.diff() != 0).cumsum()
    for _, block in z.groupby(grp):
        if block.iloc[0] == 1 and len(block) >= ZERO_RUN_FLAG:
            zero_rows.append(dict(location=name, start=block.index[0].date(),
                                  end=block.index[-1].date(), days=len(block),
                                  in_period=bool(block.index[-1].year >= p0 and
                                                 block.index[0].year <= p1)))

    # ---- B2. missing days by calendar month in the period ---------------------
    mm = P.isna().groupby(P.index.month).sum()
    miss_rows.append(dict(location=name, **{f'm{m:02d}': int(mm.get(m, 0)) for m in range(1, 13)},
                          total=int(P.isna().sum())))

    # ---- B3. homogeneity ----------------------------------------------------
    comp = P_all.notna().groupby(P_all.index.year).mean()
    good = comp[comp >= MIN_DAY_COMPLETENESS].index
    Pann = P_all.groupby(P_all.index.year).sum(min_count=1).loc[good]
    Pann = Pann.loc[p0:p1]
    a0, a1 = SURGE_HOMOG_PERIOD
    Sann = S_hourly.loc[f'{a0}-01-01':f'{a1}-12-31']
    Sann = Sann.groupby(Sann.index.year).max()
    for var, ser in [('P_annual_total', Pann), ('S_annual_max', Sann)]:
        kp, pp = pettitt(ser.values)
        ks, ps = snht(ser.values)
        hom_rows.append(dict(location=name, variable=var, n_years=len(ser),
                             pettitt_year=int(ser.index[kp]), pettitt_p=round(pp, 4),
                             snht_year=int(ser.index[ks]), snht_p=round(ps, 4)))

    # ---- C. dependence statistics ------------------------------------------
    ok = P.notna() & S.notna()
    Pv, Sv = P[ok], S[ok]
    rec = dict(location=name, lat=lat, lon=lon, n_days=int(ok.sum()),
               P_q95=round(Pv.quantile(0.95), 1), P_q99=round(Pv.quantile(0.99), 1),
               S_q95=round(Sv.quantile(0.95), 3), S_q99=round(Sv.quantile(0.99), 3))
    # conditional samples (Kendall tau)
    for lag in LAGS:
        for cname, cond, other in [('P', Pv, Sv), ('S', Sv, Pv)]:
            smp = conditional_sample(cond, other, Q_COND, lag, DECLUSTER_DAYS)
            if len(smp) >= 20:
                tau, pv = stats.kendalltau(smp[:, 0], smp[:, 1])
            else:
                tau, pv = np.nan, np.nan
            rec[f'tau_cond{cname}_lag{lag}'] = round(tau, 3)
            rec[f'p_cond{cname}_lag{lag}'] = round(pv, 4)
            rec[f'n_cond{cname}_lag{lag}'] = len(smp)
    # joint exceedances, LMF and chi on the same day
    u = Pv.rank(pct=True)
    v = Sv.rank(pct=True)
    years = len(Pv) / 365.25
    for q in Q_JOINT:
        pthr, sthr = Pv.quantile(q), Sv.quantile(q)
        joint = int(((Pv > pthr) & (Sv > sthr)).sum())
        expected = ((Pv > pthr).mean() * (Sv > sthr).mean()) * len(Pv)
        tag = int(round(q * 100))
        rec[f'joint{tag}_per_decade'] = round(joint / years * 10, 2)
        rec[f'LMF{tag}'] = round(joint / expected, 2) if expected > 0 else np.nan
        rec[f'chi{tag}'] = round(chi_empirical(u, v, q), 3)
    dep_rows.append(rec)
    print('done', name)

# =============================================================================
# WRITE
# =============================================================================
pd.concat(long_rows).to_csv(os.path.join(OUT_DIR, f'paired_daily_P_S_{p0}_{p1}.csv'),
                            index=False, float_format='%.4f')
pd.DataFrame(zero_rows).to_csv(os.path.join(OUT_DIR, 'qc_rainfall_zero_runs.csv'), index=False)
pd.DataFrame(miss_rows).to_csv(os.path.join(OUT_DIR, 'qc_rainfall_missing_months.csv'), index=False)
H = pd.DataFrame(hom_rows)
H.to_csv(os.path.join(OUT_DIR, 'qc_homogeneity.csv'), index=False)
D = pd.DataFrame(dep_rows)
# Benjamini-Hochberg on the same day conditional tau p values
for col in ['p_condP_lag0', 'p_condS_lag0', 'p_condP_lag1', 'p_condS_lag1']:
    p = D[col].values
    order = np.argsort(p)
    m = np.sum(~np.isnan(p))
    bh = np.full_like(p, np.nan, dtype=float)
    ranked = p[order] * m / (np.arange(1, len(p) + 1))
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    bh[order] = np.minimum(ranked, 1)
    D[col.replace('p_', 'q_bh_')] = np.round(bh, 4)
# ---- D. alignment and seasonality diagnostics -------------------------------
# LMF at q = 0.95 for surge shifted by -2..+2 days relative to rainfall:
# with a correct DHMZ day convention the maximum must be at shift 0.
# shift -1 means rainfall on D paired with surge on D+1.
# LMF95_season_adj uses the expected count under independence WITHIN each
# calendar month, so that a common seasonal cycle does not inflate the LMF.
diag = []
for df in long_rows:
    g = df.set_index('date')
    Pd, Sd = g['P_mm'], g['S_m']
    r = {'location': df['location'].iloc[0]}
    for sh in [-2, -1, 0, 1, 2]:
        Ss = Sd.shift(sh)
        ok = Pd.notna() & Ss.notna()
        pe = Pd[ok] > Pd[ok].quantile(0.95)
        se = Ss[ok] > Ss[ok].quantile(0.95)
        r[f'LMF95_shift{sh:+d}'] = round((pe & se).mean() / (pe.mean() * se.mean()), 2)
    ok = Pd.notna() & Sd.notna()
    pe = Pd[ok] > Pd[ok].quantile(0.95)
    se = Sd[ok] > Sd[ok].quantile(0.95)
    mon = pe.index.month
    expct = sum(pe[mon == k].mean() * se[mon == k].mean() * (mon == k).sum() for k in range(1, 13))
    r['LMF95_season_adj'] = round((pe & se).sum() / expct, 2)
    diag.append(r)
DG = pd.DataFrame(diag)
DG.to_csv(os.path.join(OUT_DIR, 'diag_alignment_seasonality.csv'), index=False)
D = D.merge(DG[['location', 'LMF95_season_adj']], on='location')
D.to_csv(os.path.join(OUT_DIR, 'dependence_step1.csv'), index=False)

# =============================================================================
# FIGURE: metrics along the coast
# =============================================================================
fig, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
x = np.arange(len(D))
for lag, mk in zip(LAGS, ['o', 's']):
    for c, col in [('P', 'tab:blue'), ('S', 'tab:red')]:
        tau = D[f'tau_cond{c}_lag{lag}']
        sig = D[f'q_bh_cond{c}_lag{lag}'] < ALPHA
        ax[0].plot(x, tau, mk, mfc='none', color=col, label=f'conditioned on {c}, lag ±{lag} d')
        ax[0].plot(x[sig], tau[sig], mk, color=col)
ax[0].axhline(0, color='k', lw=0.5)
ax[0].set_ylabel('Kendall τ')
ax[0].legend(fontsize=8, ncol=2)
ax[0].set_title('Filled markers: significant after Benjamini–Hochberg (α = 0.05)', fontsize=9)
for q, col in zip(Q_JOINT, ['tab:green', 'tab:purple']):
    tag = int(round(q * 100))
    ax[1].plot(x, D[f'LMF{tag}'], 'o-', color=col, label=f'q = {q}')
    ax[2].plot(x, D[f'chi{tag}'], 'o-', color=col, label=f'q = {q}')
    ax[2].axhline(1 - q, color=col, ls=':', lw=0.8)
ax[1].axhline(1, color='k', lw=0.5)
ax[1].set_ylabel('LMF (same day)')
ax[1].legend(fontsize=8)
ax[2].set_ylabel('χ (same day)')
ax[2].set_xticks(x)
ax[2].set_xticklabels(D['location'], rotation=90)
ax[2].set_title('Dotted lines: χ expected under independence', fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'fig_step1_dependence.png'), dpi=200)
plt.show()
print(D[['location', 'tau_condP_lag0', 'tau_condS_lag0', 'LMF95', 'LMF99', 'chi95', 'chi99']].to_string(index=False))
