# -*- coding: utf-8 -*-
"""
step6_composite_index.py

Compound hazard index H and compound flood potential CFP for the 26 locations,
1981 to 2023 (Sects. 2.9, 2.10, 3.6 and 3.7, Supplement S7 and S8).

Definitions
    CEP   compound event potential, 100 / JRP (% per year): annual rate of
          events in which daily rainfall and daily maximum surge exceed their
          one-year levels (daily quantile Q_STEP2) on the same day;
          Akaike-weighted copula average of step2_copula_jrp.py.
    H     compound hazard index, weighted geometric mean of CEP, P1 and S1
          (daily rainfall and daily maximum surge at the same one-year level;
          MAG_LEVEL = '10yr' uses the 10-year levels P10, S10 instead):
              H = nCEP^wC * nP^wP * nS^wS,   wC + wP + wS = 1
    E     exposure index of the low-lying built environment, read from
          EXPOSURE_FILE (mean of the building footprint area and the road
          length below 5 m within 5 km, each divided by its 95th percentile).
    CFP   compound flood potential, weighted geometric mean of the percentile
          ranks of H and E (CFP_NORM = 'rank'):
              CFP = rH^(1 - W_EXP) * rE^W_EXP,   rX = rank(X) / N
          CFP_A (alternative construction): H and E / P95(E), with the weight
          of E chosen so that H and E contribute equally to the variance of
          ln CFP (W_EXP_A).
    H and CFP are relative indices for comparing locations; vulnerability is
    not included.

Normalisation of the components (NORM)
    'p95'          n = x / P95(x), P95 = 95th percentile over the locations
                   (main variant, as Feng et al., 2023). In a geometric mean
                   any division by a constant gives the same ranking; the
                   influence of each component is set by the spread of ln x.
    'logminmax01'  n = 0.1 + 0.9 (ln x - min ln x) / (max ln x - min ln x)
    'minmax01'     n = 0.1 + 0.9 (x - min) / (max - min)
    'ratio_max'    n = x / max(x)
    'rank'         n = rank / N
    The min-max forms have a floor of 0.1, so that the geometric mean never
    becomes zero.

Alternative index (Supplement S7): joint return period of the 10-year levels
(copula on all days, AIC among ten families) and the 10-year magnitudes
(daily mean surge), each log10 min-max scaled and averaged arithmetically,
in the form of the JRC compound flood potential data set (Vousdoukas et al.,
2018). Columns I_paprotny and I_paprotny_rank.

10-year levels: GPD fitted to declustered peaks above the Q_POT quantile of
the daily series (peaks separated by more than DECLUSTER_DAYS).

Uncertainty and sensitivity
    1. Sampling: block bootstrap by year (same years for all locations) for the
       magnitudes; CEP drawn per location from a log-normal distribution
       matched to the 90 % bootstrap interval of step2_copula_jrp.py, which
       neglects the covariance between the sampling errors of CEP and of the
       magnitudes. Index and rank recomputed in every replicate.
    2. Construction: Monte Carlo over the weights (Dirichlet(1, 1, 1) for the
       hazard weights, W_EXP uniform in W_EXP_RANGE) and the normalisation
       (random choice among NORM_SET).
    Output: median rank and 90 % interval per location for each.
    Contribution of each component to the spread of log H (variance share of
    the weighted log terms).

Exposure file (EXPOSURE_FILE): CSV with columns 'location' and 'E' (positive,
any scale); extra columns are ignored. If the file does not exist, only H is
computed.

Inputs
    processed_data/Step1/paired_daily_P_S_1981_2023.csv (not distributed)
    processed_data/Step2/jrp_step2.csv
    processed_data/Exposure/exposure_index.csv
    data/coexmed/QC_surge/*.nc (alternative index only; not distributed)
Outputs (processed_data/Step6)
    composite_index.csv              components, normalised values, H, E, CFP,
                                     ranks, sensitivity variants
    composite_index_uncertainty.csv  rank intervals, sampling and construction
    composite_index_contrib.csv      variance share of each component in log H
    composite_index_agreement.csv    Spearman correlations between indices and
                                     components
    fig_composite_index.png


"""

import os
import numpy as np
import pandas as pd
import xarray as xr
import pyvinecopulib as pv
from scipy import stats
import matplotlib.pyplot as plt

# Repository root: this script lives in <root>/code
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# =============================================================================
# INPUTS
# =============================================================================
BASE = os.path.join(ROOT, 'processed_data')
STEP1_DIR = os.path.join(BASE, 'Step1')
STEP2_FILE = os.path.join(BASE, 'Step2', 'jrp_step2.csv')
EXPOSURE_FILE = os.path.join(BASE, 'Exposure', 'exposure_index.csv')
SURGE_DIR = os.path.join(ROOT, 'data', 'coexmed', 'QC_surge')
OUT_DIR = os.path.join(BASE, 'Step6')
PERIOD = (1981, 2023)
Q_STEP2 = 0.997                  # level of CEP (about 1 year)
T_YEARS = 10                     # return period of the magnitude components
Q_POT = 0.98                     # GPD threshold quantile of daily values
DECLUSTER_DAYS = 3
W_HAZARD = (1 / 3, 1 / 3, 1 / 3)  # weights of CEP and the two magnitudes in H
W_EXP = 0.5                      # weight of E in CFP (H gets 1 - W_EXP)
CFP_NORM = 'rank'                # scaling of H and E in CFP: 'rank' (main) or one of NORM_SET
NORM = 'p95'                      # divide by the 95th percentile over locations (Feng et al., 2023)
NORM_SET = ('p95', 'logminmax01', 'minmax01', 'rank')
MAG_LEVEL = '1yr'                 # magnitudes at the CEP level ('1yr', daily quantile Q_STEP2) or '10yr'
W_EXP_RANGE = (0.25, 0.75)
N_BOOT = 500                     # sampling bootstrap replicates
N_MC = 5000                      # construction Monte Carlo replicates
SEED = 7
DAY_START_UTC_HOUR = 6
RUNMEAN_HOURS = 8766             # centred running mean removed from hourly surge (365.25 d)
RUNMEAN_MIN_FRAC = 0.5
MASK = {'Skradin': [('1987-12-01', '1988-02-29')]}
FAMILIES = [pv.families.indep, pv.families.gaussian, pv.families.student,
            pv.families.clayton, pv.families.gumbel, pv.families.frank,
            pv.families.joe, pv.families.bb1, pv.families.bb7, pv.families.bb8]
SURGE_STEM = {  # location: CoExMed QC file stem
    'Umag': 'Location_Umag', 'Porec': 'Location_Porec', 'Rovinj': 'Location_Rovinj',
    'Pula': 'Location_Pula', 'Rijeka': 'Location_Rijeka',
    'Kraljevica': 'Location_Kraljevica', 'Crikvenica': 'Location_Crikvenica',
    'Senj': 'Location_Senj', 'Cres': 'Location_Cres', 'Mali_Losinj': 'Location_Mali_Losinj',
    'Rab': 'Location_Rab', 'Novalja': 'Location_Novalja', 'Pag': 'Location_Pag',
    'Zadar': 'Location_Zadar', 'Biograd': 'Location_Biograd', 'Sibenik': 'Location_Sibenik',
    'Skradin': 'River_mout_Skradin', 'Split': 'Location_Split', 'Supetar': 'Location_Supetar',
    'Hvar': 'Location_Hvar', 'Jelsa': 'Location_Jelsa', 'Komiza': 'Location_Komiza',
    'Makarska': 'Location_Makarska', 'Korcula': 'Location_Korcula', 'Ploce': 'Location_Ploce',
    'Dubrovnik': 'Location_Dubrovnik'}
REGIONS = {
    'Istria': ['Umag', 'Porec', 'Rovinj', 'Pula'],
    'Kvarner': ['Rijeka', 'Kraljevica', 'Crikvenica', 'Senj', 'Cres', 'Mali_Losinj', 'Rab'],
    'N Dalmatia': ['Novalja', 'Pag', 'Zadar', 'Biograd', 'Sibenik', 'Skradin'],
    'C Dalmatia': ['Split', 'Supetar', 'Hvar', 'Jelsa', 'Komiza', 'Makarska'],
    'S Dalmatia': ['Korcula', 'Ploce', 'Dubrovnik'],
}


REF_DATE = pd.Timestamp('1950-01-01')
os.makedirs(OUT_DIR, exist_ok=True)
ORDER = [l for ls in REGIONS.values() for l in ls]
REG_OF = {l: r for r, ls in REGIONS.items() for l in ls}
rng = np.random.default_rng(SEED)
rng_e = np.random.default_rng(SEED + 1)   # exposure weights in the CFP Monte Carlo (keeps the H draws unchanged)


# =============================================================================
# FUNCTIONS
# =============================================================================
def remove_running_mean(s, window_h=None, min_frac=None):
    """Subtract the centred 365 day running mean from an hourly series."""
    window_h = RUNMEAN_HOURS if window_h is None else window_h
    min_frac = RUNMEAN_MIN_FRAC if min_frac is None else min_frac
    h = s.asfreq('h')
    m = h.rolling(window_h, center=True, min_periods=int(min_frac * window_h)).mean()
    return (h - m).reindex(s.index)


def surge_daily_mean(stem):
    """Daily mean of the filtered hourly surge (alternative index only)."""
    f = os.path.join(SURGE_DIR, f'4seaflood_coexmed_{stem}_elev_qc_1950-2023.nc')
    with xr.open_dataset(f, decode_times=False) as ds:
        t = (REF_DATE + pd.to_timedelta(ds['time'].values.astype(float), unit='s')).round('h')
        s = pd.Series(ds['elev_wavedpt'].values.astype(float), index=t)
    s = remove_running_mean(s[~s.index.duplicated()].sort_index())
    key = (s.index - pd.Timedelta(hours=DAY_START_UTC_HOUR)).floor('D') + pd.Timedelta(days=1)
    g = s.groupby(key)
    m = g.mean()
    m[g.count() < 20] = np.nan
    return m


def pot_level(x, n_years, T):
    """T year level from a GPD fitted to declustered peaks above the Q_POT quantile.
    x must be time ordered (gaps as NaN are removed before declustering)."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    u = np.quantile(x, Q_POT)
    peaks, last = [], -10 ** 9
    for i in np.flatnonzero(x > u):
        if i - last > DECLUSTER_DAYS:
            peaks.append(x[i])
        else:
            peaks[-1] = max(peaks[-1], x[i])
        last = i
    exc = np.array(peaks) - u
    c, _, s = stats.genpareto.fit(exc, floc=0)
    lam = len(exc) / n_years
    return u + stats.genpareto.ppf(1 - 1 / (lam * T), c, 0, s)


def jrp_full_copula(P, S, T):
    """Joint RP (years) of the T year levels on the same day; copula on all days (AIC)."""
    ok = ~np.isnan(P) & ~np.isnan(S)
    P, S = P[ok], S[ok]
    n = len(P)
    U = np.column_stack([stats.rankdata(P), stats.rankdata(S)]) / (n + 1)
    cop = pv.Bicop.from_data(U, controls=pv.FitControlsBicop(family_set=FAMILIES,
                                                             selection_criterion='aic'))
    u = v = 1 - 1 / (365.25 * T)
    p = max(1 - u - v + float(cop.cdf(np.array([[u, v]]))[0]), 1e-15)
    return 1 / (365.25 * p), f'{str(cop.family).split(".")[-1]}_{cop.rotation}'


def normalise(x, how):
    x = np.asarray(x, float)
    if how == 'p95':
        return x / np.nanpercentile(x, 95)
    if how == 'logminmax01':
        lx = np.log(x)
        return 0.1 + 0.9 * (lx - np.nanmin(lx)) / (np.nanmax(lx) - np.nanmin(lx))
    if how == 'ratio_max':
        return x / np.nanmax(x)
    if how == 'minmax01':
        return 0.1 + 0.9 * (x - np.nanmin(x)) / (np.nanmax(x) - np.nanmin(x))
    if how == 'rank':
        return stats.rankdata(x) / len(x)
    raise ValueError(how)


def hazard(cep, p10, s10, w=W_HAZARD, how=NORM):
    nC, nP, nS = normalise(cep, how), normalise(p10, how), normalise(s10, how)
    return nC ** w[0] * nP ** w[1] * nS ** w[2], nC, nP, nS


def cfp(h, e, w_exp=W_EXP, how=CFP_NORM):
    """CFP = nH^(1 - w) * nE^w. With how = 'rank' both H and E are percentile
    ranks (rank / N); otherwise H is used as it is (already normalised) and
    only E is normalised with how."""
    nE = normalise(e, how)
    nH = normalise(h, 'rank') if how == 'rank' else np.asarray(h, float)
    return nH ** (1 - w_exp) * nE ** w_exp, nE


def equal_influence_weight(h, e95):
    """Weight of E at which (1 - w) ln H and w ln E contribute equally to the
    variance of ln CFP (half of the covariance assigned to each)."""
    ws = np.linspace(0.01, 0.99, 981)
    def share_e(w):
        t = np.c_[(1 - w) * np.log(h), w * np.log(e95)]
        c = np.cov(t.T, bias=True)
        return c.sum(1)[1] / c.sum()
    return float(ws[np.argmin([abs(share_e(w) - 0.5) for w in ws])])


def rank_desc(x):
    return pd.Series(x).rank(ascending=False, method='min').values


def logminmax(v):
    """Min-max scaling of log10(v) to [0, 1] (alternative index)."""
    lv = np.log10(np.asarray(v, float))
    return (lv - lv.min()) / (lv.max() - lv.min())


# =============================================================================
# DATA
# =============================================================================
p0, p1 = PERIOD
D = pd.read_csv(os.path.join(STEP1_DIR, f'paired_daily_P_S_{p0}_{p1}.csv'), parse_dates=['date'])
idx = pd.date_range(f'{p0}-01-01', f'{p1}-12-31', freq='D')
P = D.pivot(index='date', columns='location', values='P_mm').reindex(index=idx, columns=ORDER)
S = D.pivot(index='date', columns='location', values='S_m').reindex(index=idx, columns=ORDER)
for l, spans in MASK.items():
    for a, b in spans:
        P.loc[a:b, l] = np.nan
S = S.where(P.notna())
P = P.where(S.notna())
n_years = len(idx) / 365.25
J = pd.read_csv(STEP2_FILE)
J = J[np.isclose(J.q_level, Q_STEP2)].set_index('location').loc[ORDER]

R = pd.DataFrame(index=ORDER)
R['region'] = [REG_OF[l] for l in ORDER]
R['CEP_pct'] = 100 / J.JRP_avg_yr
R['CEP_lo'] = 100 / J.JRP_avg_q95
R['CEP_hi'] = 100 / J.JRP_avg_q05
R['P10_mm'] = [pot_level(P[l].values, n_years, T_YEARS) for l in ORDER]
R['S10_m'] = [pot_level(S[l].values, n_years, T_YEARS) for l in ORDER]
# one year levels = daily quantile Q_STEP2 of the paired series, the same levels
# as in CEP (identical to xP, xS of Step 2)
R['P1yr_mm'] = [np.nanquantile(P[l].values, Q_STEP2) for l in ORDER]
R['S1yr_m'] = [np.nanquantile(S[l].values, Q_STEP2) for l in ORDER]
MAG = ('P1yr_mm', 'S1yr_m') if MAG_LEVEL == '1yr' else ('P10_mm', 'S10_m')
ALT = ('P10_mm', 'S10_m') if MAG_LEVEL == '1yr' else ('P1yr_mm', 'S1yr_m')

H, nC, nP, nS = hazard(R.CEP_pct, R[MAG[0]], R[MAG[1]])
R['nCEP'], R['nP'], R['nS'], R['H'] = nC, nP, nS, H
R['H_rank'] = rank_desc(H).astype(int)
# sensitivity: magnitudes at the other level
R['H_alt'] = hazard(R.CEP_pct, R[ALT[0]], R[ALT[1]])[0]
R['H_alt_rank'] = rank_desc(R.H_alt).astype(int)

HAS_E = os.path.exists(EXPOSURE_FILE)
if HAS_E:
    EX = pd.read_csv(EXPOSURE_FILE).set_index('location')
    missing = [l for l in ORDER if l not in EX.index]
    assert not missing, f'exposure missing for {missing}'
    R['E'] = EX.loc[ORDER, 'E'].astype(float)
    C, nE = cfp(H, R.E)
    R['nE'], R['CFP'] = nE, C
    R['CFP_rank'] = rank_desc(C).astype(int)
    # sensitivity A: P95 scaling with equal-influence weight of E
    nE95 = normalise(R.E, 'p95')
    W_EXP_A = equal_influence_weight(np.asarray(H, float), nE95)
    R['CFP_A'] = np.asarray(H, float) ** (1 - W_EXP_A) * nE95 ** W_EXP_A
    R['CFP_A_rank'] = rank_desc(R.CFP_A).astype(int)
    print('Equal-influence weight of E (variant A): W_EXP_A =', round(W_EXP_A, 3))
else:
    R['E'] = R['nE'] = R['CFP'] = R['CFP_rank'] = R['CFP_A'] = R['CFP_A_rank'] = np.nan
    print('Exposure file not found, CFP not computed:', EXPOSURE_FILE)

# alternative index (Supplement S7): joint return period of the 10-year levels
# (copula on all days) and the 10-year magnitudes, log min-max scaled and
# averaged arithmetically
Smean = pd.DataFrame({l: surge_daily_mean(SURGE_STEM[l]).reindex(idx) for l in ORDER})
Smean = Smean.where(P.notna())
ref = {l: (pot_level(Smean[l].values, n_years, T_YEARS),) + jrp_full_copula(P[l].values, Smean[l].values, T_YEARS)
       for l in ORDER}
R['S10_mean_m'] = [ref[l][0] for l in ORDER]
R['JRP10_ref_yr'] = [ref[l][1] for l in ORDER]
R['copula_ref'] = [ref[l][2] for l in ORDER]

R['I_paprotny'] = ((1 - logminmax(R.JRP10_ref_yr)) + logminmax(R.P10_mm) + logminmax(R.S10_mean_m)) / 3
R['I_paprotny_rank'] = rank_desc(R.I_paprotny).astype(int)

R.round(5).to_csv(os.path.join(OUT_DIR, 'composite_index.csv'), index_label='location')

# =============================================================================
# CONTRIBUTIONS AND AGREEMENT
# =============================================================================
terms = pd.DataFrame({'CEP': W_HAZARD[0] * np.log(R.nCEP), 'P': W_HAZARD[1] * np.log(R.nP),
                      'S': W_HAZARD[2] * np.log(R.nS)})
cv = terms.cov().values
CT = pd.DataFrame({'share_var_logH': cv.sum(1) / cv.sum()}, index=terms.columns)
if HAS_E:
    nH_cfp = normalise(R.H, 'rank') if CFP_NORM == 'rank' else R.H
    t2 = pd.DataFrame({'H': (1 - W_EXP) * np.log(nH_cfp), 'E': W_EXP * np.log(R.nE)})
    c2 = t2.cov().values
    CT = pd.concat([CT, pd.DataFrame({'share_var_logCFP': c2.sum(1) / c2.sum()}, index=t2.columns)])
CT.round(3).to_csv(os.path.join(OUT_DIR, 'composite_index_contrib.csv'), index_label='component')
cols = [c for c in ['H', 'H_alt', 'CFP', 'CFP_A', 'I_paprotny', 'CEP_pct', 'P1yr_mm', 'S1yr_m', 'P10_mm', 'S10_m', 'E'] if R[c].notna().all()]
AG = R[cols].astype(float).corr(method='spearman').round(2)
AG.to_csv(os.path.join(OUT_DIR, 'composite_index_agreement.csv'))

# =============================================================================
# UNCERTAINTY 1: sampling (bootstrap by year)
# =============================================================================
years = idx.year.values
uy = np.unique(years)
mu = np.log(R.CEP_pct.values)
sd = (np.log(R.CEP_hi.values) - np.log(R.CEP_lo.values)) / (2 * 1.645)
rkH, rkC = [], []
for b in range(N_BOOT):
    ys = rng.choice(uy, len(uy), replace=True)
    sel = np.concatenate([np.flatnonzero(years == y) for y in ys])
    Pb, Sb = P.iloc[sel], S.iloc[sel]
    if MAG_LEVEL == '1yr':
        pm = [np.nanquantile(Pb[l].values, Q_STEP2) for l in ORDER]
        sm = [np.nanquantile(Sb[l].values, Q_STEP2) for l in ORDER]
    else:
        pm = [pot_level(Pb[l].values, n_years, T_YEARS) for l in ORDER]
        sm = [pot_level(Sb[l].values, n_years, T_YEARS) for l in ORDER]
    cep = np.exp(rng.normal(mu, sd))
    hb = hazard(cep, pm, sm)[0]
    rkH.append(rank_desc(hb))
    if HAS_E:
        rkC.append(rank_desc(cfp(hb, R.E)[0]))
    if (b + 1) % 100 == 0:
        print('bootstrap', b + 1)

# =============================================================================
# UNCERTAINTY 2: construction (weights and normalisation)
# =============================================================================
mkH, mkC = [], []
for k in range(N_MC):
    w = rng.dirichlet([1, 1, 1])
    how = NORM_SET[rng.integers(len(NORM_SET))]
    hm = hazard(R.CEP_pct, R[MAG[0]], R[MAG[1]], w, how)[0]
    mkH.append(rank_desc(hm))
    if HAS_E:
        mkC.append(rank_desc(cfp(hm, R.E, rng_e.uniform(*W_EXP_RANGE), how)[0]))

U = pd.DataFrame(index=ORDER)


def summarise(name, arr, point):
    arr = np.array(arr)
    U[f'{name}_rank'] = point
    U[f'{name}_rank_med'] = np.median(arr, 0)
    U[f'{name}_rank_q05'] = np.percentile(arr, 5, axis=0)
    U[f'{name}_rank_q95'] = np.percentile(arr, 95, axis=0)


summarise('H_boot', rkH, R.H_rank.values)
summarise('H_mc', mkH, R.H_rank.values)
if HAS_E:
    summarise('CFP_boot', rkC, R.CFP_rank.values)
    summarise('CFP_mc', mkC, R.CFP_rank.values)
U.to_csv(os.path.join(OUT_DIR, 'composite_index_uncertainty.csv'), index_label='location')

print(R.drop(columns=[c for c in ['copula_ref'] if c in R]).round(3).to_string())
print('\nVariance share in log H (and log CFP)\n', CT.round(2).to_string())
print('\nSpearman agreement\n', AG.to_string())
print('\nRank uncertainty\n', U.round(1).to_string())

# =============================================================================
# FIGURE: index along the coast with component terms and rank intervals
# =============================================================================
main = 'CFP' if HAS_E else 'H'
x = np.arange(len(ORDER))
fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
ax[0].plot(x, R.H, 'ko-', ms=4, lw=0.8, label='hazard index H')
if HAS_E:
    ax[0].plot(x, R.CFP, 's-', color='tab:purple', ms=4, lw=0.8, label='CFP')
for c, col in [('nCEP', 'tab:green'), ('nP', 'tab:blue'), ('nS', 'tab:red')]:
    ax[0].plot(x, R[c], '.', color=col, ms=6, label=c)
if HAS_E:
    ax[0].plot(x, R.nE, '.', color='0.5', ms=6, label='nE')
ax[0].set_ylabel('normalised value')
ax[0].set_ylim(0, 1.05)
ax[0].legend(fontsize=7, ncol=7, loc='lower left')
for k, (name, col) in enumerate([(f'{main}_boot', 'k'), (f'{main}_mc', 'tab:orange')]):
    med = U[f'{name}_rank_med']
    ax[1].errorbar(x + (k - 0.5) * 0.25, med, yerr=[med - U[f'{name}_rank_q05'], U[f'{name}_rank_q95'] - med],
                   fmt='o', color=col, ms=3, capsize=2, lw=0.8,
                   label='sampling' if k == 0 else 'weights and normalisation')
ax[1].invert_yaxis()
ax[1].set_ylabel(f'rank of {main}\nmedian and 90 % interval')
ax[1].legend(fontsize=7)
ax[1].set_xticks(x)
ax[1].set_xticklabels([l.replace('_', ' ') for l in ORDER], rotation=60, fontsize=8)
ax[1].set_xlim(-0.5, len(ORDER) - 0.5)
s0 = 0
for k, (reg, ls) in enumerate(REGIONS.items()):
    for a in ax:
        a.axvspan(s0 - 0.5, s0 + len(ls) - 0.5, color=plt.cm.Pastel1(k), alpha=0.5, lw=0)
    ax[0].text(s0 + len(ls) / 2 - 0.5, 1.02, reg, transform=ax[0].get_xaxis_transform(),
               ha='center', fontsize=8)
    s0 += len(ls)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'fig_composite_index.png'), dpi=300)
plt.show()
