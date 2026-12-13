# -*- coding: utf-8 -*-
"""
step2c_tail_dependence.py

Diagnostic of tail dependence between daily rainfall P and daily maximum surge
S (365-day running mean removed), 26 locations, 1981 to 2023 (Sect. 2.6,
Supplement S3).

Question: are rainfall and surge extremes asymptotically dependent (the
probability of joint exceedance stays proportional to the marginal one as the
level rises) or asymptotically independent (joint exceedances become
relatively rarer at higher levels, although still more frequent than under
independence)? The answer decides which copula families are used in step2_copula_jrp.py and
how far the joint probabilities may be extrapolated.

Measures (Coles et al., 1999; Ledford and Tawn, 1996), U, V = ranks / (n + 1):
    chi(q)    = P(V > q | U > q)
                 -> 0 under asymptotic independence, > 0 under dependence
    chibar(q) = 2 log P(U > q) / log P(U > q, V > q) - 1
                 -> 1 under asymptotic dependence, < 1 under independence
                 (0 for exact independence)
    eta       = coefficient of tail dependence, Hill estimator on
                 Z = min(Z_P, Z_S) with unit Frechet margins, top K_FRAC of Z;
                 chibar = 2 eta - 1; eta = 1: asymptotic dependence,
                 1/2 < eta < 1: positive association, asymptotic independence
Each measure is computed for all days and for the cold season only
(October to March, ranks within the season), which removes the effect of the
common seasonal cycle. Uncertainty: block bootstrap by year (N_BOOT).
The within pair Kendall tau of the Step 2 selection (tau_sel) is added for
comparison with the copula choice.

Outputs (processed_data/Step2)
    tail_chi_chibar.csv       chi, chibar with 90 % intervals per location, q, season
    tail_eta.csv              eta with 90 % interval per location and season
    fig_tail_dependence.png   chi(q), chibar(q) by region; eta per location


"""

import os
import numpy as np
import pandas as pd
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
OUT_DIR = os.path.join(BASE, 'Step2')
PERIOD = (1981, 2023)
Q_GRID = [0.90, 0.925, 0.95, 0.97, 0.98, 0.99, 0.995]
K_FRAC = 0.02          # share of largest Z used in the Hill estimator of eta
COLD = [10, 11, 12, 1, 2, 3]
N_BOOT = 500
SEED = 11
MASK = {'Skradin': [('1987-12-01', '1988-02-29')]}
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
# FUNCTIONS
# =============================================================================
def to_uniform(x):
    return stats.rankdata(x) / (len(x) + 1)


def chi_chibar(u, v, q):
    pu = np.mean(u > q)
    pj = np.mean((u > q) & (v > q))
    chi = pj / pu if pu > 0 else np.nan
    chibar = 2 * np.log(pu) / np.log(pj) - 1 if pj > 0 else np.nan
    return chi, chibar


def eta_hill(u, v, k_frac):
    z = np.minimum(-1 / np.log(u), -1 / np.log(v))
    z = np.sort(z)[::-1]
    k = max(int(k_frac * len(z)), 10)
    return np.mean(np.log(z[:k] / z[k]))


def measures(P, S):
    u, v = to_uniform(P), to_uniform(S)
    out = {('chi', q): chi_chibar(u, v, q)[0] for q in Q_GRID}
    out.update({('chibar', q): chi_chibar(u, v, q)[1] for q in Q_GRID})
    out[('eta', 0)] = eta_hill(u, v, K_FRAC)
    return out


# =============================================================================
# MAIN
# =============================================================================
p0, p1 = PERIOD
D = pd.read_csv(os.path.join(STEP1_DIR, f'paired_daily_P_S_{p0}_{p1}.csv'), parse_dates=['date'])
step2 = pd.read_csv(STEP2_FILE)
tau_sel = step2[np.isclose(step2.q_level, 0.997)].set_index('location')['tau_sel']
rows_c, rows_e = [], []
for loc in ORDER:
    g = D[D.location == loc].set_index('date').sort_index()
    for a, b in MASK.get(loc, []):
        g.loc[a:b, ['P_mm', 'S_m']] = np.nan
    g = g.dropna(subset=['P_mm', 'S_m'])
    for season, sel in [('all', np.ones(len(g), bool)), ('cold', g.index.month.isin(COLD))]:
        h = g[sel]
        P, S, Y = h.P_mm.values, h.S_m.values, h.index.year.values
        est = measures(P, S)
        uy = np.unique(Y)
        by_y = {y: np.flatnonzero(Y == y) for y in uy}
        boot = []
        for _ in range(N_BOOT):
            idx = np.concatenate([by_y[y] for y in rng.choice(uy, len(uy))])
            boot.append(measures(P[idx], S[idx]))
        B = pd.DataFrame(boot)
        for q in Q_GRID:
            for m in ['chi', 'chibar']:
                rows_c.append(dict(location=loc, region=REG_OF[loc], season=season, measure=m, q=q,
                                   value=round(est[(m, q)], 4),
                                   q05=round(B[(m, q)].quantile(0.05), 4),
                                   q95=round(B[(m, q)].quantile(0.95), 4)))
        rows_e.append(dict(location=loc, region=REG_OF[loc], season=season,
                           eta=round(est[('eta', 0)], 3),
                           eta_q05=round(B[('eta', 0)].quantile(0.05), 3),
                           eta_q95=round(B[('eta', 0)].quantile(0.95), 3),
                           tau_sel_step2=round(tau_sel.get(loc, np.nan), 3)))
    print('done', loc)

C = pd.DataFrame(rows_c)
C.to_csv(os.path.join(OUT_DIR, 'tail_chi_chibar.csv'), index=False)
E = pd.DataFrame(rows_e)
E['class'] = np.where(E.eta_q95 < 1, 'asymptotically independent', 'cannot reject dependence')
E.to_csv(os.path.join(OUT_DIR, 'tail_eta.csv'), index=False)

print(E.pivot(index='location', columns='season', values=['eta', 'eta_q05', 'eta_q95']).loc[ORDER].to_string())
print(E.groupby('season')['class'].value_counts())
print(C[C.season == 'all'].pivot_table(index='q', columns='measure', values='value', aggfunc='median'))
print(C[C.season == 'cold'].pivot_table(index='q', columns='measure', values='value', aggfunc='median'))

# =============================================================================
# FIGURE
# =============================================================================
fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
cols = dict(zip(REGIONS, plt.cm.tab10(np.arange(len(REGIONS)))))
for reg in REGIONS:
    for m, a in [('chi', ax[0]), ('chibar', ax[1])]:
        s = C[(C.region == reg) & (C.season == 'all') & (C.measure == m)].groupby('q')
        a.plot(s.value.mean().index, s.value.mean(), 'o-', color=cols[reg], label=reg, ms=4)
        a.fill_between(s.q05.mean().index, s.q05.mean(), s.q95.mean(), color=cols[reg], alpha=0.12)
ax[0].set_ylabel('chi(q)')
ax[1].set_ylabel('chibar(q)')
ax[1].axhline(1, color='0.4', ls='--', lw=0.8)
ax[1].axhline(0, color='0.4', ls=':', lw=0.8)
for a in ax[:2]:
    a.set_xlabel('q')
ax[0].legend(fontsize=7)
ax[0].set_title('(a) chi, regional mean (band: mean 90 % interval)', fontsize=9, loc='left')
ax[1].set_title('(b) chibar; 1 = asymptotic dependence', fontsize=9, loc='left')
x = np.arange(len(ORDER))
for season, dx, c in [('all', -0.15, 'k'), ('cold', 0.15, 'tab:blue')]:
    e = E[E.season == season].set_index('location').loc[ORDER]
    ax[2].errorbar(x + dx, e.eta, yerr=[(e.eta - e.eta_q05).clip(lower=0), (e.eta_q95 - e.eta).clip(lower=0)],
                   fmt='o', color=c, ms=3, capsize=1.5, label=f'{season} days')
ax[2].axhline(1, color='0.4', ls='--', lw=0.8)
ax[2].axhline(0.5, color='0.4', ls=':', lw=0.8)
ax[2].set_xticks(x)
ax[2].set_xticklabels([l.replace('_', ' ') for l in ORDER], rotation=70, fontsize=7)
ax[2].set_ylabel('eta (90 % interval)')
ax[2].set_title(f'(c) coefficient of tail dependence, top {K_FRAC:.0%}', fontsize=9, loc='left')
ax[2].legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'fig_tail_dependence.png'), dpi=300)
plt.show()
