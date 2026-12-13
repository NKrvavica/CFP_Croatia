# -*- coding: utf-8 -*-
"""
step2b_sensitivity.py

Sensitivity of the joint probability results to methodological choices
(Supplement S4). Point estimates only (no bootstrap): the question is whether
the ranking of locations and the regional pattern are preserved.

Variants
    base        selection quantile 0.95, rainfall and surge on the same DHMZ day
    qsel_093    selection quantile 0.93
    qsel_097    selection quantile 0.97
    win_pm1     surge = maximum over D-1, D, D+1 paired with rainfall on D
    AM          annual maxima (two sided conditional sampling, +/- 1 day),
                Kendall tau only (no copula JRP with about 43 pairs)

Metrics per variant and location
    factor_q99, factor_q997   JRP_ind / JRP (Akaike weighted copula average)
    LMF95                     empirical same day likelihood multiplication factor
    chi95                     empirical chi at q = 0.95
    tau_AM_condS, tau_AM_condP  (AM variant)

Outputs (processed_data/Step2)
    sensitivity_metrics.csv        long table: variant, location, metrics
    sensitivity_rank_stability.csv Spearman correlation of location rankings
                                   between base and each variant, per metric
    sensitivity_regions.csv        regional means per variant (factor_q997)
    fig_sensitivity.png            factor_q997 of all variants along the coast

The copula family set (FAMILY_SET) must match step2_copula_jrp.py; the
sensitivity to the family set itself is run with step2_copula_jrp.py
(FAMILY_SET = 'FULL'). fig_sensitivity.png is Figure S4 of the Supplement.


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
OUT_DIR = os.path.join(ROOT, 'processed_data', 'Step2')
PERIOD = (1981, 2023)
Q_LEVELS = [0.99, 0.997]
N_MIN = 20
MASK = {'Skradin': [('1987-12-01', '1988-02-29')]}
REGIONS = {
    'Istria': ['Umag', 'Porec', 'Rovinj', 'Pula'],
    'Kvarner': ['Rijeka', 'Kraljevica', 'Crikvenica', 'Senj', 'Cres', 'Mali_Losinj', 'Rab'],
    'N Dalmatia': ['Novalja', 'Pag', 'Zadar', 'Biograd', 'Sibenik', 'Skradin'],
    'C Dalmatia': ['Split', 'Supetar', 'Hvar', 'Jelsa', 'Komiza', 'Makarska'],
    'S Dalmatia': ['Korcula', 'Ploce', 'Dubrovnik'],
}


# Copula families. The tail diagnostic (step2c_tail_dependence.py) shows
# asymptotic independence at all locations (eta 0.52 to 0.68, all < 1), so the
# main analysis uses only families without upper tail dependence ('AI').
# 'FULL' (ten families incl. Gumbel, Joe, BB1, BB7, t and rotations) is kept as
# a sensitivity run; it gives an upper bound of the joint probability.
FAMILY_SET = 'AI'
FAMILY_SETS = {
    'AI': [pv.families.indep, pv.families.gaussian, pv.families.frank],
    'FULL': [pv.families.indep, pv.families.gaussian, pv.families.student,
             pv.families.clayton, pv.families.gumbel, pv.families.frank,
             pv.families.joe, pv.families.bb1, pv.families.bb7, pv.families.bb8]}
FAMILIES = FAMILY_SETS[FAMILY_SET]
os.makedirs(OUT_DIR, exist_ok=True)


# =============================================================================
# FUNCTIONS
# =============================================================================
def decluster_runs(idx, score):
    groups = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    return np.array([g[np.argmax(score[g])] for g in groups])


def factor_copula(P, S, n_years, q_sel):
    """Akaike weighted JRP_ind / JRP for each level in Q_LEVELS."""
    rank = stats.rankdata(P) + stats.rankdata(S)
    q = q_sel
    while True:
        pt, st = np.quantile(P, q), np.quantile(S, q)
        idx = np.flatnonzero((P > pt) & (S > st))
        keep = decluster_runs(idx, rank) if len(idx) else np.array([], int)
        if len(keep) >= N_MIN or q <= 0.85:
            break
        q -= 0.01
    xp, xs = P[keep], S[keep]
    cP, _, sP = stats.genpareto.fit(xp - pt, floc=0)
    cS, _, sS = stats.genpareto.fit(xs - st, floc=0)
    U = np.column_stack([stats.rankdata(xp), stats.rankdata(xs)]) / (len(keep) + 1)
    fits = []
    for fam in FAMILIES:
        c = pv.Bicop.from_data(U, controls=pv.FitControlsBicop(family_set=[fam],
                                                               selection_criterion='aic'))
        fits.append((c.aic(U), c))
    aics = np.array([a for a, _ in fits])
    w = np.exp(-0.5 * (aics - aics.min()))
    w /= w.sum()
    lam = len(keep) / n_years
    out = {'n_pairs': len(keep), 'q_sel_used': round(q, 2)}
    for ql in Q_LEVELS:
        u = stats.genpareto.cdf(max(np.quantile(P, ql) - pt, 0), cP, 0, sP)
        v = stats.genpareto.cdf(max(np.quantile(S, ql) - st, 0), cS, 0, sS)
        p = np.array([max(1 - u - v + float(c.cdf(np.array([[u, v]]))[0]), 1e-12) for _, c in fits])
        jrp = 1 / (lam * np.sum(w * p))
        out[f'factor_q{str(ql)[2:]}'] = (1 / (365.25 * (1 - ql) ** 2)) / jrp
    return out


def lmf_chi(P, S, q=0.95):
    pe, se = P > np.quantile(P, q), S > np.quantile(S, q)
    lmf = (pe & se).mean() / (pe.mean() * se.mean())
    u, v = stats.rankdata(P) / (len(P) + 1), stats.rankdata(S) / (len(S) + 1)
    chi = ((u > q) & (v > q)).sum() / max((u > q).sum(), 1)
    return lmf, chi


def tau_am(df):
    """Two sided AM conditional sampling (+/- 1 day), Kendall tau."""
    res = {}
    for cond, other, name in [('S', 'P', 'condS'), ('P', 'S', 'condP')]:
        pairs = []
        for _, g in df.groupby(df.index.year):
            if g[cond].notna().mean() < 0.8:
                continue
            t = g[cond].idxmax()
            w = df[other].loc[t - pd.Timedelta(days=1):t + pd.Timedelta(days=1)]
            if w.notna().any():
                pairs.append((g[cond].max(), w.max()))
        a = np.array(pairs)
        res[f'tau_AM_{name}'] = stats.kendalltau(a[:, 0], a[:, 1])[0]
        res[f'p_AM_{name}'] = stats.kendalltau(a[:, 0], a[:, 1])[1]
    return res


# =============================================================================
# MAIN
# =============================================================================
p0, p1 = PERIOD
D = pd.read_csv(os.path.join(STEP1_DIR, f'paired_daily_P_S_{p0}_{p1}.csv'), parse_dates=['date'])
rows = []
for loc, g in D.groupby('location', sort=False):
    g = g.sort_values('date').set_index('date')
    for a, b in MASK.get(loc, []):
        g.loc[a:b, ['P_mm', 'S_m']] = np.nan
    n_years = len(g) / 365.25
    S_win = g['S_m'].rolling(3, center=True, min_periods=2).max()
    variants = {'base': (g['P_mm'], g['S_m'], 0.95),
                'qsel_093': (g['P_mm'], g['S_m'], 0.93),
                'qsel_097': (g['P_mm'], g['S_m'], 0.97),
                'win_pm1': (g['P_mm'], S_win, 0.95)}
    for vname, (Pv, Sv, qs) in variants.items():
        ok = Pv.notna() & Sv.notna()
        P, S = Pv[ok].values, Sv[ok].values
        r = dict(variant=vname, location=loc, **factor_copula(P, S, n_years, qs))
        r['LMF95'], r['chi95'] = lmf_chi(P, S)
        rows.append(r)
    am = tau_am(g.rename(columns={'P_mm': 'P', 'S_m': 'S'}))
    rows.append(dict(variant='AM', location=loc, **am))
    print('done', loc)

M = pd.DataFrame(rows)
M.to_csv(os.path.join(OUT_DIR, 'sensitivity_metrics.csv'), index=False, float_format='%.4f')

# ranking stability against base
base = M[M.variant == 'base'].set_index('location')
stab = []
for v in ['qsel_093', 'qsel_097', 'win_pm1']:
    other = M[M.variant == v].set_index('location')
    for metric in ['factor_q99', 'factor_q997', 'LMF95', 'chi95']:
        rho = stats.spearmanr(base[metric], other.loc[base.index, metric])[0]
        stab.append(dict(variant=v, metric=metric, spearman_with_base=round(rho, 3)))
amv = M[M.variant == 'AM'].set_index('location')
for metric in ['factor_q997', 'LMF95']:
    rho = stats.spearmanr(base[metric], amv.loc[base.index, 'tau_AM_condS'])[0]
    stab.append(dict(variant='AM (tau_condS)', metric=metric, spearman_with_base=round(rho, 3)))
pd.DataFrame(stab).to_csv(os.path.join(OUT_DIR, 'sensitivity_rank_stability.csv'), index=False)

# regional means
reg_of = {l: r for r, ls in REGIONS.items() for l in ls}
M['region'] = M.location.map(reg_of)
R = (M[M.variant != 'AM'].groupby(['variant', 'region'])[['factor_q99', 'factor_q997', 'LMF95']]
     .mean().round(2).reset_index())
R.to_csv(os.path.join(OUT_DIR, 'sensitivity_regions.csv'), index=False)

# figure
fig, ax = plt.subplots(figsize=(10, 4.5))
order = list(base.index)
x = np.arange(len(order))
for v, mk in zip(['base', 'qsel_093', 'qsel_097', 'win_pm1'], ['o', 'v', '^', 's']):
    y = M[M.variant == v].set_index('location').loc[order, 'factor_q997']
    ax.plot(x, y, mk, label=v, mfc='none' if v != 'base' else None)
ax.set_yscale('log')
ax.set_ylabel('JRP_ind / JRP at q = 0.997')
ax.set_xticks(x)
ax.set_xticklabels(order, rotation=90)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'fig_sensitivity.png'), dpi=200)
plt.show()
print(pd.DataFrame(stab).to_string(index=False))
print(R[R.variant == 'base'].to_string(index=False))
