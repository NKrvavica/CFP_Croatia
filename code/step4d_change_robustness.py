# -*- coding: utf-8 -*-
"""
step4d_change_robustness.py

Robustness of the change in dependence between 1961 to 1991 and 1992 to 2023
(step4b_significance.py) to the seasonal cycle and to the threshold, and
homogeneity of the 16 rainfall series over 1961 to 2023 (Supplement S6).

Part A  Change in dependence, variants
    base_q95     LMF on all days, thresholds = q 0.95 over the whole period
                 (reproduces step4b)
    seasadj_q95  season adjusted LMF: joint days divided by the number
                 expected under independence month by month,
                     LMF_adj = N_J / sum_m n_m pP,m pS,m
                 with pP,m, pS,m the monthly exceedance frequencies of the
                 whole period thresholds WITHIN each half. A shift of extremes
                 between months (e.g. heavy rainfall moving from September to
                 November) changes the expected count, not LMF_adj.
    cold_q95     LMF on cold season days only (October to March), thresholds
                 = q 0.95 of the cold season days of the whole period
    base_q99     as base_q95 with q 0.99
    seasadj_q99  as seasadj_q95 with q 0.99
    Also reported: change in the share of rainfall exceedance days falling in
    the cold season (seasonal shift diagnostic).
    Inference as in step4b: bootstrap by year within each half (N_BOOT) for
    90 % intervals; joint permutation of whole years between halves (N_PERM),
    the same for all locations; field p of the mean log ratio.

Part B  Homogeneity of rainfall 1961 to 2023 (16 stations)
    Pettitt and SNHT on (i) annual totals, (ii) annual maxima and (iii) the
    annual number of days above the whole period 0.95 quantile; years at least
    MIN_YEAR_COMPLETENESS complete. Rainfall only: the surge is the same model
    series as in Step 1 and its homogeneity was tested there.

Outputs (processed_data/Step4)
    change_robustness_locations.csv    dln LMF per location and variant, CI, p
    change_robustness_field.csv        mean dln, n positive, n locally significant, field p
    homogeneity_rain_1961_2023.csv


"""

import os
import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

# Repository root: this script lives in <root>/code
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# =============================================================================
# INPUTS
# =============================================================================
RAIN_DIR = os.path.join(ROOT, 'data', 'rainfall')
SURGE_DIR = os.path.join(ROOT, 'data', 'coexmed', 'QC_surge')
OUT_DIR = os.path.join(ROOT, 'processed_data', 'Step4')
PERIOD = (1961, 2023)
SPLIT_YEAR = 1992
COLD_MONTHS = [10, 11, 12, 1, 2, 3]
N_BOOT = 1000
N_PERM = 2000
ALPHA = 0.05
SEED = 42
DAY_START_UTC_HOUR = 6
RUNMEAN_HOURS = 8766
RUNMEAN_MIN_FRAC = 0.5
MIN_YEAR_COMPLETENESS = 0.8
INHOM_P = 0.05                   # a station is flagged when Pettitt AND SNHT give p < INHOM_P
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


def remove_running_mean(s):
    h = s.asfreq('h')
    m = h.rolling(RUNMEAN_HOURS, center=True, min_periods=int(RUNMEAN_MIN_FRAC * RUNMEAN_HOURS)).mean()
    return (h - m).reindex(s.index)


def dhmz_daily_max(s, min_hours=20):
    key = (s.index - pd.Timedelta(hours=DAY_START_UTC_HOUR)).floor('D') + pd.Timedelta(days=1)
    g = s.groupby(key)
    m = g.max()
    m[g.count() < min_hours] = np.nan
    return m.asfreq('D')


def pettitt(x):
    x = np.asarray(x, float)
    n = len(x)
    r = stats.rankdata(x)
    k = np.arange(1, n)
    u = 2 * np.cumsum(r)[:-1] - k * (n + 1)
    kmax = int(np.argmax(np.abs(u)))
    K = np.abs(u[kmax])
    return kmax + 1, min(2 * np.exp(-6 * K ** 2 / (n ** 3 + n ** 2)), 1.0)


def snht(x, n_sim=2000, seed=1):
    x = np.asarray(x, float)
    z = (x - x.mean()) / x.std(ddof=1)
    n = len(z)

    def tstat(z):
        c = np.cumsum(z)
        k = np.arange(1, len(z))
        T = k * (c[:-1] / k) ** 2 + (len(z) - k) * ((c[-1] - c[:-1]) / (len(z) - k)) ** 2
        return T.max(), int(np.argmax(T)) + 1

    T0, k0 = tstat(z)
    r = np.random.default_rng(seed)
    sims = np.array([tstat(r.standard_normal(n))[0] for _ in range(n_sim)])
    return k0, float((sims >= T0).mean())


def counts_ym(P, S, ok, q, months=None):
    """Counts per (year, month): n, nP, nS, nJ, thresholds over the whole period
    (restricted to `months` if given)."""
    sel = ok.copy()
    if months is not None:
        sel &= P.index.month.isin(months)
    pt, st = P[sel].quantile(q), S[sel].quantile(q)
    pe, se = (P > pt) & sel, (S > st) & sel
    df = pd.DataFrame({'n': sel, 'nP': pe, 'nS': se, 'nJ': pe & se})
    g = df.groupby([P.index.year, P.index.month]).sum()
    full = pd.MultiIndex.from_product([np.arange(PERIOD[0], PERIOD[1] + 1), np.arange(1, 13)])
    return g.reindex(full, fill_value=0).values.astype(float).reshape(-1, 12, 4)


def lmf(C, seasonal):
    """C: (years, 12, 4) summed over the years of one half."""
    a = C.sum(0)                                           # (12, 4)
    if not seasonal:
        t = a.sum(0)
        return t[3] / (t[1] * t[2] / t[0])
    n = a[:, 0]
    with np.errstate(invalid='ignore', divide='ignore'):
        exp = np.nansum(np.where(n > 0, a[:, 1] * a[:, 2] / n, 0.0))
    return a[:, 3].sum() / exp


def dln(C, f, s, seasonal):
    with np.errstate(divide='ignore', invalid='ignore'):
        r = np.log(lmf(C[s], seasonal) / lmf(C[f], seasonal))
    return r if np.isfinite(r) else np.nan


# =============================================================================
# DATA
# =============================================================================
p0, p1 = PERIOD
years = np.arange(p0, p1 + 1)
idx = pd.date_range(f'{p0}-01-01', f'{p1}-12-31', freq='D')
VAR = {'base_q95': (0.95, None, False), 'seasadj_q95': (0.95, None, True),
       'cold_q95': (0.95, COLD_MONTHS, False),
       'base_q99': (0.99, None, False), 'seasadj_q99': (0.99, None, True)}
CNT = {v: {} for v in VAR}
HOM, SHIFT = [], []
first = years < SPLIT_YEAR
for loc, rstem, sstem, reg in LOCATIONS:
    P = read_rain(rstem)
    for a, b in MASK.get(loc, []):
        P.loc[a:b] = np.nan
    P = P.reindex(idx)
    S = dhmz_daily_max(remove_running_mean(read_coex_hourly(sstem))).reindex(idx)
    ok = P.notna() & S.notna()
    comp = ok.groupby(idx.year).mean()
    ok &= pd.Series(idx.year, index=idx).map(comp >= MIN_YEAR_COMPLETENESS).values
    for v, (q, months, _) in VAR.items():
        CNT[v][loc] = counts_ym(P, S, ok, q, months)
    # seasonal shift of rainfall exceedances (q 0.95, all days)
    C = CNT['base_q95'][loc]
    cold = np.isin(np.arange(1, 13), COLD_MONTHS)
    sh = [C[m][:, cold, 1].sum() / C[m][:, :, 1].sum() for m in (first, ~first)]
    SHIFT.append(dict(location=loc, cold_share_rain_1=round(sh[0], 3), cold_share_rain_2=round(sh[1], 3)))
    # homogeneity of rainfall
    okP = P.notna()
    compP = okP.groupby(idx.year).mean()
    yy = compP.index[compP >= MIN_YEAR_COMPLETENESS]
    Pv = P[okP]
    thr = Pv.quantile(0.95)
    series = {'annual_total': P.groupby(idx.year).sum().loc[yy] / compP.loc[yy],
              'annual_max': P.groupby(idx.year).max().loc[yy],
              'days_above_q95': (P > thr).groupby(idx.year).sum().loc[yy] / compP.loc[yy]}
    for nm, x in series.items():
        kp, pp = pettitt(x.values)
        ks, ps = snht(x.values)
        HOM.append(dict(location=loc, series=nm, n_years=len(x), first=int(yy.min()), last=int(yy.max()),
                        pettitt_year=int(x.index[kp]), pettitt_p=round(pp, 4),
                        snht_year=int(x.index[ks]), snht_p=round(ps, 4)))
    print('done', loc)

locs = [l[0] for l in LOCATIONS]
regs = {l[0]: l[3] for l in LOCATIONS}

# =============================================================================
# INFERENCE
# =============================================================================
i1, i2 = np.flatnonzero(first), np.flatnonzero(~first)
n1 = int(first.sum())
obs = {v: np.array([dln(CNT[v][l], first, ~first, VAR[v][2]) for l in locs]) for v in VAR}
boot = {v: np.empty((N_BOOT, len(locs))) for v in VAR}
for b in range(N_BOOT):
    s1, s2 = rng.choice(i1, len(i1)), rng.choice(i2, len(i2))
    fb = np.r_[np.ones(len(s1), bool), np.zeros(len(s2), bool)]
    for v in VAR:
        for j, l in enumerate(locs):
            C = CNT[v][l]
            boot[v][b, j] = dln(np.concatenate([C[s1], C[s2]]), fb, ~fb, VAR[v][2])
perm = {v: np.empty((N_PERM, len(locs))) for v in VAR}
for k in range(N_PERM):
    f_ = np.zeros(len(years), bool)
    f_[rng.permutation(len(years))[:n1]] = True
    for v in VAR:
        for j, l in enumerate(locs):
            perm[v][k, j] = dln(CNT[v][l], f_, ~f_, VAR[v][2])

rows, frows = [], []
for v in VAR:
    o, P_ = obs[v], perm[v]
    with np.errstate(invalid='ignore'):
        p_loc = (np.abs(P_) >= np.abs(o)[None]).sum(0) / np.isfinite(P_).sum(0)
    for j, l in enumerate(locs):
        rows.append(dict(variant=v, location=l, region=regs[l], dln_LMF=round(o[j], 3),
                         ci05=round(np.nanpercentile(boot[v][:, j], 5), 3),
                         ci95=round(np.nanpercentile(boot[v][:, j], 95), 3),
                         p_perm=round(p_loc[j], 4)))
    mperm = np.nanmean(P_, 1)
    frows.append(dict(variant=v, mean_dln=round(np.nanmean(o), 3),
                      mean_ci05=round(np.nanpercentile(np.nanmean(boot[v], 1), 5), 3),
                      mean_ci95=round(np.nanpercentile(np.nanmean(boot[v], 1), 95), 3),
                      n_positive=int((o > 0).sum()), n_local_sig=int((p_loc < ALPHA).sum()),
                      p_field_mean=round((np.abs(mperm) >= abs(np.nanmean(o))).mean(), 4)))
# field test without the stations flagged as inhomogeneous (both tests, any series)
H = pd.DataFrame(HOM)
flag = sorted(H[(H.pettitt_p < INHOM_P) & (H.snht_p < INHOM_P)].location.unique())
keep = np.array([l not in flag for l in locs])
for v in ['base_q95', 'seasadj_q95']:
    o = obs[v][keep]
    mperm = np.nanmean(perm[v][:, keep], 1)
    frows.append(dict(variant=v + '_homogeneous', mean_dln=round(np.nanmean(o), 3),
                      mean_ci05=round(np.nanpercentile(np.nanmean(boot[v][:, keep], 1), 5), 3),
                      mean_ci95=round(np.nanpercentile(np.nanmean(boot[v][:, keep], 1), 95), 3),
                      n_positive=int((o > 0).sum()), n_local_sig=np.nan,
                      p_field_mean=round((np.abs(mperm) >= abs(np.nanmean(o))).mean(), 4)))
print('flagged as inhomogeneous:', flag)
R = pd.DataFrame(rows).merge(pd.DataFrame(SHIFT), on='location')
R.to_csv(os.path.join(OUT_DIR, 'change_robustness_locations.csv'), index=False)
F = pd.DataFrame(frows)
F.to_csv(os.path.join(OUT_DIR, 'change_robustness_field.csv'), index=False)
H.to_csv(os.path.join(OUT_DIR, 'homogeneity_rain_1961_2023.csv'), index=False)
print(F.to_string(index=False))
print(pd.DataFrame(SHIFT).to_string(index=False))
print(H[(H.pettitt_p < 0.05) | (H.snht_p < 0.05)].to_string(index=False))
