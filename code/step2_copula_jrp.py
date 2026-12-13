# -*- coding: utf-8 -*-
"""
step2_copula_jrp.py

Step 2: joint return period of the one-year levels of daily rainfall P and
daily maximum storm surge S, and the compound event potential CEP = 1 / JRP
(Sect. 2.6 of the paper), following the selection approach of Bevacqua et al.
(2019).

    1. marginal levels xP(q), xS(q) = daily quantiles q (Q_LEVELS);
       q = 0.997 is exceeded on about one day per year
    2. selection of days on which both variables exceed their Q_SEL quantile;
       runs of consecutive selected days are declustered to the day with the
       largest sum of ranks (if fewer than N_MIN pairs remain, the selection
       quantile is lowered in steps of 0.01 down to Q_SEL_MIN)
    3. generalised Pareto distribution for the excesses of each variable within
       the selected pairs; copula fitted to the pseudo-observations of the
       selected pairs. FAMILY_SET 'AI': independence, Gaussian and Frank
       (no upper tail dependence; main analysis). 'FULL': ten families with
       rotations (sensitivity, Supplement S4).
    4. joint return period
           JRP = 1 / ( lambda * [1 - u - v + C(u, v)] )   [years]
       lambda = selected pairs (events) per year, u, v = conditional GPD
       non-exceedance probabilities of the levels within the selected pairs
    5. reference under independence: JRP_ind = 1 / (365.25 * (1 - q)^2)
    6. factor over independence = JRP_ind / JRP
    7. uncertainty: block bootstrap by year (N_BOOT resamples) of the whole chain
    8. check against the data: declustered number of observed joint events
       above xP(q), xS(q), with its exact Poisson 90 % interval; model and data
       are consistent when the bootstrap interval and the Poisson interval of
       the empirical return period overlap
    9. every family is fitted separately; besides the best family (AIC), the
       Akaike-weighted average (used for CEP) and the range over the families
       within 2 AIC units are reported

Joint probabilities of 10-year levels are not estimated: with 43 years they
would rest almost entirely on the assumed copula.

Input
    processed_data/Step1/paired_daily_P_S_1981_2023.csv (step1_pairing_qc.py)
Outputs
    processed_data/Step2/jrp_step2.csv     per location and level: levels,
                                           copula, JRP with interval, factor
    processed_data/Step2/fig_step2_jrp.png JRP and factor along the coast (q = 0.997)
    With FAMILY_SET = 'FULL' the outputs go to
    processed_data/Step2/copula_FULL_sensitivity.
Columns factor_q05/q95 are the bootstrap interval of the best family; the
interval of the model-averaged estimate is JRP_avg_q05/q95.

(N_BOOT = 500 takes about 50 minutes).
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
import pyvinecopulib as pv
import matplotlib.pyplot as plt

# Repository root: this script lives in <root>/code
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# =============================================================================
# INPUTS
# =============================================================================
STEP1_DIR = os.path.join(ROOT, 'processed_data', 'Step1')
FAMILY_SET = 'AI'                    # 'AI' (main analysis) or 'FULL' (sensitivity)
OUT_DIR = os.path.join(ROOT, 'processed_data', 'Step2')
if FAMILY_SET == 'FULL':
    OUT_DIR = os.path.join(OUT_DIR, 'copula_FULL_sensitivity')
PERIOD = (1981, 2023)
Q_LEVELS = [0.99, 0.997, 0.999]      # daily quantiles defining the marginal levels
Q_SEL = 0.95                         # selection quantile for both variables
Q_SEL_MIN = 0.90
N_MIN = 20                           # minimum number of selected pairs
MIN_YEAR_COMPLETENESS = 0.8
N_BOOT = 500
SEED = 42
# periods set to missing before the analysis (documented data problems)
MASK = {'Skradin': [('1987-12-01', '1988-02-29')]}   # zero run while Sibenik recorded 267 mm
# Copula families. The tail diagnostic (step2c_tail_dependence.py) shows
# asymptotic independence at all locations (eta 0.52 to 0.68, all < 1), so the
# main analysis uses only families without upper tail dependence ('AI').
# 'FULL' (ten families incl. Gumbel, Joe, BB1, BB7, t and rotations) is kept as
# a sensitivity run; it gives an upper bound of the joint probability.
FAMILY_SETS = {
    'AI': [pv.families.indep, pv.families.gaussian, pv.families.frank],
    'FULL': [pv.families.indep, pv.families.gaussian, pv.families.student,
             pv.families.clayton, pv.families.gumbel, pv.families.frank,
             pv.families.joe, pv.families.bb1, pv.families.bb7, pv.families.bb8]}
FAMILIES = FAMILY_SETS[FAMILY_SET]
CONTROLS = pv.FitControlsBicop(family_set=FAMILIES, selection_criterion='aic')

os.makedirs(OUT_DIR, exist_ok=True)
rng = np.random.default_rng(SEED)


# =============================================================================
# FUNCTIONS
# =============================================================================
def select_pairs(P, S):
    """Declustered days with both variables above the selection quantile."""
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


def count_joint_events(P, S, xp, xs):
    """Declustered number of days with P > xp and S > xs."""
    idx = np.flatnonzero((P > xp) & (S > xs))
    if len(idx) == 0:
        return 0
    return len(np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1))


def jrp_chain(P, S, n_years, q_levels):
    """Full estimation chain for one sample; returns dict per level q."""
    ok = ~np.isnan(P) & ~np.isnan(S)
    P, S = P[ok], S[ok]
    keep, pt, st, qs = select_pairs(P, S)
    xp, xs = P[keep], S[keep]
    cP, _, sP = stats.genpareto.fit(xp - pt, floc=0)
    cS, _, sS = stats.genpareto.fit(xs - st, floc=0)
    U = np.column_stack([stats.rankdata(xp), stats.rankdata(xs)]) / (len(keep) + 1)
    # fit every family separately (each with its own rotations); the best one
    # by AIC is the main model, Akaike weights give a model averaged estimate
    fits = []
    for fam in FAMILIES:
        c = pv.Bicop.from_data(U, controls=pv.FitControlsBicop(family_set=[fam],
                                                               selection_criterion='aic'))
        fits.append((c.aic(U), c))
    aics = np.array([a for a, _ in fits])
    w = np.exp(-0.5 * (aics - aics.min()))
    w = w / w.sum()
    best = fits[int(np.argmin(aics))][1]
    near = aics - aics.min() <= 2.0                       # families within 2 AIC units
    lam = len(keep) / n_years
    out = {}
    for q in q_levels:
        lp, ls = np.quantile(P, q), np.quantile(S, q)
        u = stats.genpareto.cdf(max(lp - pt, 0), cP, 0, sP)
        v = stats.genpareto.cdf(max(ls - st, 0), cS, 0, sS)
        p_fam = np.array([max(1 - u - v + float(c.cdf(np.array([[u, v]]))[0]), 1e-12)
                          for _, c in fits])
        p_best = p_fam[int(np.argmin(aics))]
        p_avg = float(np.sum(w * p_fam))
        jrp_ind = 1 / (365.25 * (1 - q) ** 2)
        n_emp = count_joint_events(P, S, lp, ls)
        # exact Poisson 90% interval for the empirical count -> JRP interval
        lo = stats.chi2.ppf(0.05, 2 * n_emp) / 2 if n_emp > 0 else 0.0
        hi = stats.chi2.ppf(0.95, 2 * n_emp + 2) / 2
        out[q] = dict(xP=lp, xS=ls, q_sel=qs, n_pairs=len(keep),
                      tau_sel=stats.kendalltau(xp, xs)[0],
                      family=str(best.family).split('.')[-1], rotation=best.rotation,
                      JRP=1 / (lam * p_best), JRP_avg=1 / (lam * p_avg),
                      JRP_near_min=1 / (lam * p_fam[near].max()),
                      JRP_near_max=1 / (lam * p_fam[near].min()),
                      JRP_ind=jrp_ind, factor=jrp_ind * lam * p_best,
                      factor_avg=jrp_ind * lam * p_avg,
                      n_emp=n_emp, JRP_emp=(n_years / n_emp) if n_emp else np.inf,
                      JRP_emp_lo=n_years / hi, JRP_emp_hi=(n_years / lo) if lo > 0 else np.inf)
    return out


# =============================================================================
# MAIN
# =============================================================================
p0, p1 = PERIOD
D = pd.read_csv(os.path.join(STEP1_DIR, f'paired_daily_P_S_{p0}_{p1}.csv'), parse_dates=['date'])
rows = []
for loc, g in D.groupby('location', sort=False):
    g = g.sort_values('date').reset_index(drop=True)
    for a, b in MASK.get(loc, []):
        m = (g.date >= a) & (g.date <= b)
        g.loc[m, ['P_mm', 'S_m']] = np.nan
    P, S, Y = g.P_mm.values, g.S_m.values, g.date.dt.year.values
    n_years = len(g) / 365.25
    est = jrp_chain(P, S, n_years, Q_LEVELS)

    # block bootstrap by year
    uy = np.unique(Y)
    by_year = {y: np.flatnonzero(Y == y) for y in uy}
    boot = {T: {'JRP': [], 'factor': [], 'JRP_avg': []} for T in Q_LEVELS}
    for b in range(N_BOOT):
        ys = rng.choice(uy, size=len(uy), replace=True)
        idx = np.concatenate([by_year[y] for y in ys])
        try:
            r = jrp_chain(P[idx], S[idx], n_years, Q_LEVELS)
        except Exception:
            continue
        for T in Q_LEVELS:
            boot[T]['JRP'].append(r[T]['JRP'])
            boot[T]['factor'].append(r[T]['factor'])
            boot[T]['JRP_avg'].append(r[T]['JRP_avg'])
    for T in Q_LEVELS:
        e = est[T]
        jb, fb = np.array(boot[T]['JRP']), np.array(boot[T]['factor'])
        ab = np.array(boot[T]['JRP_avg'])
        # model and data consistent if the bootstrap interval and the Poisson
        # interval of the empirical return period overlap
        consistent = (np.nanquantile(jb, 0.05) <= e['JRP_emp_hi']) and (e['JRP_emp_lo'] <= np.nanquantile(jb, 0.95))
        rows.append(dict(location=loc, q_level=T, xP_mm=round(e['xP'], 1), xS_m=round(e['xS'], 3),
                         q_sel=round(e['q_sel'], 2), n_pairs=e['n_pairs'],
                         tau_sel=round(e['tau_sel'], 3), copula=e['family'], rotation=e['rotation'],
                         JRP_yr=round(e['JRP'], 1),
                         JRP_q05=round(np.nanquantile(jb, 0.05), 1), JRP_q95=round(np.nanquantile(jb, 0.95), 1),
                         JRP_ind_yr=round(e['JRP_ind'], 0),
                         factor=round(e['factor'], 1),
                         factor_q05=round(np.nanquantile(fb, 0.05), 1),
                         factor_q95=round(np.nanquantile(fb, 0.95), 1),
                         JRP_avg_yr=round(e['JRP_avg'], 1),
                         JRP_avg_q05=round(np.nanquantile(ab, 0.05), 1),
                         JRP_avg_q95=round(np.nanquantile(ab, 0.95), 1),
                         JRP_dAIC2_min=round(e['JRP_near_min'], 1),
                         JRP_dAIC2_max=round(e['JRP_near_max'], 1),
                         factor_avg=round(e['factor_avg'], 1),
                         n_emp=e['n_emp'], JRP_emp_yr=round(e['JRP_emp'], 1),
                         JRP_emp_lo=round(e['JRP_emp_lo'], 1), JRP_emp_hi=round(e['JRP_emp_hi'], 1),
                         model_data_consistent=bool(consistent),
                         n_boot_ok=len(jb)))
    print('done', loc)

R = pd.DataFrame(rows)
R.to_csv(os.path.join(OUT_DIR, 'jrp_step2.csv'), index=False)

# figure for q = 0.997 (levels exceeded about once per year)
R10 = R[R['q_level'] == 0.997].reset_index(drop=True)
x = np.arange(len(R10))
fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax[0].errorbar(x, R10.JRP_yr, yerr=[(R10.JRP_yr - R10.JRP_q05).clip(lower=0), (R10.JRP_q95 - R10.JRP_yr).clip(lower=0)],
               fmt='o', capsize=3)
ax[0].set_yscale('log')
ax[0].set_ylabel('AND JRP (years)')
ax[0].plot(x, R10.JRP_emp_yr.replace(np.inf, np.nan), 'kx', label='empirical')
ax[0].axhline(R10.JRP_ind_yr.iloc[0], color='grey', ls=':', label='independence')
ax[0].legend(fontsize=8)
ax[0].set_title('Daily P and S both above their 99.7th percentile (about 1 year level), 90% bootstrap interval', fontsize=9)
ax[1].errorbar(x, R10.factor, yerr=[(R10.factor - R10.factor_q05).clip(lower=0), (R10.factor_q95 - R10.factor).clip(lower=0)],
               fmt='o', color='tab:red', capsize=3)
ax[1].set_yscale('log')
ax[1].axhline(1, color='k', lw=0.5)
ax[1].set_ylabel('JRP_ind / JRP')
ax[1].set_xticks(x)
ax[1].set_xticklabels(R10.location, rotation=90)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'fig_step2_jrp.png'), dpi=200)
plt.show()
print(R[['location', 'q_level', 'xP_mm', 'xS_m', 'n_pairs', 'copula', 'JRP_yr', 'JRP_q05', 'JRP_q95',
         'JRP_ind_yr', 'factor', 'n_emp', 'JRP_emp_yr']].to_string(index=False))
