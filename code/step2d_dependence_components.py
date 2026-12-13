# -*- coding: utf-8 -*-
"""
step2d_dependence_components.py

Diagnostics of the joint probability of step2_copula_jrp.py (point estimates
use the same chain with FAMILY_SET 'AI'); Sects. 3.2 and 3.3, Supplement S3.

Part A  Where does the excess over independence come from?
    The model rate of joint events above the levels xP(q), xS(q) is
        r_model = lambda * p_C,   p_C = 1 - u - v + C(u, v)
    lambda = declustered joint exceedances of the selection quantile per year.
    Reference rates under independence are estimated on the SAME declustered
    event basis by Monte Carlo:
        r_ind      circular shift of the surge series by a random lag
                   (N_SHIFT shifts, lag between MIN_LAG days and n - MIN_LAG):
                   keeps the clustering of each series, removes all
                   co occurrence including the shared season
        r_seas     the surge of each year is paired with the rainfall of a
                   randomly drawn other year, day of year kept: removes the
                   storm scale co occurrence but keeps the shared season
    Joint exceedances of the 0.997 levels are too rare for a precise Monte
    Carlo rate, so the shifts are used (i) to measure the clustering of joint
    exceedance days under independence (days per event) and (ii) to obtain
    precise reference rates at the selection quantile.
    Factors:
        F_day      = r_model / (365.25 (1 - q)^2)   day based, as in Step 2
        F_event    = F_day * days per event          event based
        F_sel      = lambda / r_ind,sel   joint exceedance of the selection
                     quantile relative to independence
        F_sel_season = r_seas,sel / r_ind,sel   part of F_sel due to the shared season
        F_sel_storm  = lambda / r_seas,sel      part beyond the season
        F_cop      = p_C / [(1 - u)(1 - v)]     dependence within the selected pairs
        F_margins  = F_day / (F_sel F_cop)      remainder: heavier conditional
                     margins within the selected pairs (also a dependence effect)
        F_day = F_sel * F_cop * F_margins

Part B  Regional contrast of CEP
    Block bootstrap with the SAME resampled years for all locations (N_BOOT),
    CEP = 100 / JRP_avg at q = 0.997; mean ln CEP per region and pairwise
    differences with 90 % intervals and the share of replicates with the
    opposite sign (one sided bootstrap p).

Part C  Sensitivity of eta to the number of order statistics
    Hill estimate of eta from the largest K_FRACS of min(Z_P, Z_S), unit
    Frechet margins, all days.

Outputs (processed_data/Step2)
    dependence_components.csv
    cep_regional_contrast.csv
    cep_bootstrap_common_years.csv
    eta_k_sensitivity.csv

Part B (N_BOOT replicates of the whole chain at all locations) takes most of the run time.
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
import pyvinecopulib as pv

# Repository root: this script lives in <root>/code
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# =============================================================================
# INPUTS
# =============================================================================
STEP1_DIR = os.path.join(ROOT, 'processed_data', 'Step1')
OUT_DIR = os.path.join(ROOT, 'processed_data', 'Step2')
PERIOD = (1981, 2023)
Q = 0.997
Q_SEL = 0.95
Q_SEL_MIN = 0.90
N_MIN = 20
N_SHIFT = 300
MIN_LAG = 60
N_BOOT = 500
K_FRACS = [0.01, 0.02, 0.03, 0.05]
SEED = 11
MASK = {'Skradin': [('1987-12-01', '1988-02-29')]}
FAMILIES = [pv.families.indep, pv.families.gaussian, pv.families.frank]
REGIONS = {
    'Istria': ['Umag', 'Porec', 'Rovinj', 'Pula'],
    'Kvarner': ['Rijeka', 'Kraljevica', 'Crikvenica', 'Senj', 'Cres', 'Mali_Losinj', 'Rab'],
    'N Dalmatia': ['Novalja', 'Pag', 'Zadar', 'Biograd', 'Sibenik', 'Skradin'],
    'C Dalmatia': ['Split', 'Supetar', 'Hvar', 'Jelsa', 'Komiza', 'Makarska'],
    'S Dalmatia': ['Korcula', 'Ploce', 'Dubrovnik'],
}


os.makedirs(OUT_DIR, exist_ok=True)
ORDER = [l for ls in REGIONS.values() for l in ls]
REG_OF = {l: r for r, ls in REGIONS.items() for l in ls}
rng = np.random.default_rng(SEED)


# =============================================================================
# FUNCTIONS (selection and copula chain as in step2_copula_jrp.py)
# =============================================================================
def runs(mask):
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return 0
    return len(np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1))


def select_pairs(P, S):
    rank = stats.rankdata(P) + stats.rankdata(S)
    for q in np.arange(Q_SEL, Q_SEL_MIN - 1e-9, -0.01):
        pt, st = np.quantile(P, q), np.quantile(S, q)
        idx = np.flatnonzero((P > pt) & (S > st))
        if len(idx) == 0:
            continue
        groups = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        keep = np.array([g[np.argmax(rank[g])] for g in groups])
        if len(keep) >= N_MIN:
            break
    return keep, pt, st, q


def chain(P, S, n_years):
    keep, pt, st, qs = select_pairs(P, S)
    xp, xs = P[keep], S[keep]
    cP, _, sP = stats.genpareto.fit(xp - pt, floc=0)
    cS, _, sS = stats.genpareto.fit(xs - st, floc=0)
    U = np.column_stack([stats.rankdata(xp), stats.rankdata(xs)]) / (len(keep) + 1)
    fits = [pv.Bicop.from_data(U, controls=pv.FitControlsBicop(family_set=[f], selection_criterion='aic'))
            for f in FAMILIES]
    aics = np.array([c.aic(U) for c in fits])
    w = np.exp(-0.5 * (aics - aics.min()))
    w /= w.sum()
    lp, ls = np.quantile(P, Q), np.quantile(S, Q)
    u = stats.genpareto.cdf(max(lp - pt, 0), cP, 0, sP)
    v = stats.genpareto.cdf(max(ls - st, 0), cS, 0, sS)
    pC = float(np.sum(w * np.array([max(1 - u - v + float(c.cdf(np.array([[u, v]]))[0]), 1e-12)
                                    for c in fits])))
    lam = len(keep) / n_years
    return dict(lam=lam, u=u, v=v, pC=pC, pt=pt, st=st, lp=lp, ls=ls, q_sel=qs,
                tau_sel=stats.kendalltau(xp, xs)[0], JRP=1 / (lam * pC))


def eta_hill(u, v, k_frac):
    z = np.sort(np.minimum(-1 / np.log(u), -1 / np.log(v)))[::-1]
    k = max(int(k_frac * len(z)), 10)
    return np.mean(np.log(z[:k] / z[k]))


# =============================================================================
# DATA
# =============================================================================
p0, p1 = PERIOD
D = pd.read_csv(os.path.join(STEP1_DIR, f'paired_daily_P_S_{p0}_{p1}.csv'), parse_dates=['date'])
idx = pd.date_range(f'{p0}-01-01', f'{p1}-12-31', freq='D')
P_all = D.pivot(index='date', columns='location', values='P_mm').reindex(index=idx, columns=ORDER)
S_all = D.pivot(index='date', columns='location', values='S_m').reindex(index=idx, columns=ORDER)
for l, spans in MASK.items():
    for a, b in spans:
        P_all.loc[a:b, l] = np.nan
ok_all = P_all.notna() & S_all.notna()
n_years = len(idx) / 365.25
years = idx.year.values
uy = np.unique(years)
doy = np.minimum(idx.dayofyear.values, 365) - 1          # 29 Feb merged with 28 Feb slot

# =============================================================================
# PART A and C
# =============================================================================
rowsA, rowsC = [], []
for l in ORDER:
    m = ok_all[l].values
    P, S = P_all[l].values, S_all[l].values
    e = chain(P[m], S[m], n_years)          # n_years = full period, as in Step 2 (same CEP)
    yrs_eff = m.sum() / 365.25
    # observed declustered events at the levels (on the full calendar, gaps break runs)
    jl = m & (P > e['lp']) & (S > e['ls'])
    r_obs = runs(np.nan_to_num(jl)) / yrs_eff
    # circular shift reference
    r_ind, r_ind_sel, r_ind_day = [], [], []
    n = len(P)
    for k in range(N_SHIFT):
        L = int(rng.integers(MIN_LAG, n - MIN_LAG))
        Ss, ms = np.roll(S, L), np.roll(m, L) & m
        r_ind.append(runs(ms & (P > e['lp']) & (Ss > e['ls'])) / (ms.sum() / 365.25))
        r_ind_sel.append(runs(ms & (P > e['pt']) & (Ss > e['st'])) / (ms.sum() / 365.25))
        r_ind_day.append((ms & (P > e['lp']) & (Ss > e['ls'])).sum() / (ms.sum() / 365.25))
    # seasonal reference: rainfall of year y paired with surge of another year, same day of year
    Pm = np.full((len(uy), 365), np.nan)
    Sm = np.full((len(uy), 365), np.nan)
    yi = np.searchsorted(uy, years)
    Pm[yi, doy] = np.where(m, P, np.nan)
    Sm[yi, doy] = np.where(m, S, np.nan)
    r_seas_sel = []
    for k in range(N_SHIFT):
        perm = rng.permutation(len(uy))
        while np.any(perm == np.arange(len(uy))):
            perm = rng.permutation(len(uy))
        Pp, Sp = Pm.ravel(), Sm[perm].ravel()
        okp = ~np.isnan(Pp) & ~np.isnan(Sp)
        r_seas_sel.append(runs(okp & (np.nan_to_num(Pp) > e['pt']) & (np.nan_to_num(Sp) > e['st'])) / (okp.sum() / 365.25))
    r_model = (1 / e['JRP']) * n_years / yrs_eff        # per year with data
    lam_v = e['lam'] * n_years / yrs_eff
    r_day_an = 365.25 * (1 - Q) ** 2                      # independence, day based (Step 2)
    ris, rss = np.mean(r_ind_sel), np.mean(r_seas_sel)
    clus = np.sum(r_ind_day) / max(np.sum(r_ind), 1e-12)  # days per event under independence
    p_ind = (1 - e['u']) * (1 - e['v'])
    F_day = r_model / r_day_an
    F_sel, F_cop = lam_v / ris, e['pC'] / p_ind
    rowsA.append(dict(location=l, region=REG_OF[l], q_sel=round(e['q_sel'], 2), tau_sel=round(e['tau_sel'], 3),
                      CEP_pct=round(100 / e['JRP'], 3), CEP_emp_pct=round(100 * r_obs, 3),
                      days_per_event_ind=round(clus, 3),
                      F_day=round(F_day, 2), F_event=round(F_day * clus, 2),
                      F_sel=round(F_sel, 2), F_sel_season=round(rss / ris, 2), F_sel_storm=round(lam_v / rss, 2),
                      F_cop=round(F_cop, 3), F_margins=round(F_day / (F_sel * F_cop), 2)))
    u_ = stats.rankdata(P[m]) / (m.sum() + 1)
    v_ = stats.rankdata(S[m]) / (m.sum() + 1)
    rowsC.append(dict(location=l, **{f'eta_k{int(100 * k)}': round(eta_hill(u_, v_, k), 3) for k in K_FRACS}))
    print('A', l)
A = pd.DataFrame(rowsA)
A.to_csv(os.path.join(OUT_DIR, 'dependence_components.csv'), index=False)
C = pd.DataFrame(rowsC)
C.to_csv(os.path.join(OUT_DIR, 'eta_k_sensitivity.csv'), index=False)
print(A.to_string(index=False))
print(C.describe().round(3).to_string())

# =============================================================================
# PART B: common year bootstrap of CEP and regional contrasts
# =============================================================================
by_year = {y: np.flatnonzero(years == y) for y in uy}
B = np.full((N_BOOT, len(ORDER)), np.nan)
for b in range(N_BOOT):
    ys = rng.choice(uy, len(uy), replace=True)
    ii = np.concatenate([by_year[y] for y in ys])
    for j, l in enumerate(ORDER):
        m = ok_all[l].values[ii]
        P, S = P_all[l].values[ii][m], S_all[l].values[ii][m]
        try:
            B[b, j] = 100 / chain(P, S, n_years)['JRP']
        except Exception:
            pass
    if (b + 1) % 20 == 0:
        print('bootstrap', b + 1)
pd.DataFrame(B, columns=ORDER).to_csv(os.path.join(OUT_DIR, 'cep_bootstrap_common_years.csv'), index=False)
point = A.set_index('location').loc[ORDER, 'CEP_pct'].values
lnB, lnP = np.log(B), np.log(point)
regs = list(REGIONS)
rm_p = {r: lnP[[ORDER.index(l) for l in REGIONS[r]]].mean() for r in regs}
rm_b = {r: np.nanmean(lnB[:, [ORDER.index(l) for l in REGIONS[r]]], 1) for r in regs}
rows = []
for r in regs:
    rows.append(dict(contrast=r, mean_CEP_pct=round(np.exp(rm_p[r]), 2),
                     ci05=round(np.exp(np.nanpercentile(rm_b[r], 5)), 2),
                     ci95=round(np.exp(np.nanpercentile(rm_b[r], 95)), 2), p_one_sided=np.nan))
for i, r1 in enumerate(regs):
    for r2 in regs[i + 1:]:
        d = rm_b[r1] - rm_b[r2]
        dp = rm_p[r1] - rm_p[r2]
        rows.append(dict(contrast=f'{r1} / {r2}', mean_CEP_pct=round(np.exp(dp), 2),
                         ci05=round(np.exp(np.nanpercentile(d, 5)), 2),
                         ci95=round(np.exp(np.nanpercentile(d, 95)), 2),
                         p_one_sided=round(np.mean(np.sign(d) != np.sign(dp)), 3)))
RC = pd.DataFrame(rows)
RC.to_csv(os.path.join(OUT_DIR, 'cep_regional_contrast.csv'), index=False)
print(RC.to_string(index=False))
