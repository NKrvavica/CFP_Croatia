# -*- coding: utf-8 -*-
"""
step3_seasonality.py

Seasonality of joint rainfall and storm surge extremes, 1981 to 2023,
26 locations (Sects. 2.7 and 3.4).

Event types (same DHMZ day, thresholds = daily quantile Q over the whole period;
runs of consecutive days declustered to one event):
    joint      P > P_Q  and S > S_Q
    P_only     P > P_Q  and S <= S_Q_LOW   (extreme rainfall without elevated surge)
    S_only     S > S_Q  and P <= P_Q_LOW   (extreme surge without heavy rainfall)

Analyses
    1. monthly distribution of each event type, per region and for all locations
    2. share of events in the cold season (October to March)
    3. seasonal dependence: likelihood multiplication factor (LMF) computed
       within the cold and the warm season, with season specific thresholds,
       so that it measures dependence inside each season

Outputs (processed_data/Step3)
    season_monthly_counts.csv      events per month, type and region
    season_cold_share.csv          share of events in October to March per location
    season_lmf.csv                 LMF per season and location
    fig_season_monthly.png         monthly distribution per type and region


"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Repository root: this script lives in <root>/code
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# =============================================================================
# INPUTS
# =============================================================================
STEP1_DIR = os.path.join(ROOT, 'processed_data', 'Step1')
OUT_DIR = os.path.join(ROOT, 'processed_data', 'Step3')
PERIOD = (1981, 2023)
Q = 0.99            # extreme threshold for the event definition
Q_LOW = 0.90        # "not elevated" threshold for the other variable
Q_SEASON = 0.95     # threshold for the seasonal LMF
COLD = [10, 11, 12, 1, 2, 3]
REGIONS = {
    'Istria': ['Umag', 'Porec', 'Rovinj', 'Pula'],
    'Kvarner': ['Rijeka', 'Kraljevica', 'Crikvenica', 'Senj', 'Cres', 'Mali_Losinj', 'Rab'],
    'N Dalmatia': ['Novalja', 'Pag', 'Zadar', 'Biograd', 'Sibenik', 'Skradin'],
    'C Dalmatia': ['Split', 'Supetar', 'Hvar', 'Jelsa', 'Komiza', 'Makarska'],
    'S Dalmatia': ['Korcula', 'Ploce', 'Dubrovnik'],
}


os.makedirs(OUT_DIR, exist_ok=True)
REG_OF = {l: r for r, ls in REGIONS.items() for l in ls}


def events(mask):
    """Dates of declustered events (first day of each run of True)."""
    m = mask.values.astype(int)
    starts = np.flatnonzero(np.diff(np.r_[0, m]) == 1)
    return mask.index[starts]


p0, p1 = PERIOD
D = pd.read_csv(os.path.join(STEP1_DIR, f'paired_daily_P_S_{p0}_{p1}.csv'), parse_dates=['date'])
ev_rows, share_rows, lmf_rows = [], [], []
for loc, g in D.groupby('location', sort=False):
    g = g.set_index('date').asfreq('D')
    ok = g.P_mm.notna() & g.S_m.notna()
    P, S = g.P_mm.where(ok), g.S_m.where(ok)
    pq, sq = P.quantile(Q), S.quantile(Q)
    pl, sl = P.quantile(Q_LOW), S.quantile(Q_LOW)
    types = {'joint': (P > pq) & (S > sq),
             'P_only': (P > pq) & (S <= sl),
             'S_only': (S > sq) & (P <= pl)}
    rec = {'location': loc, 'region': REG_OF[loc]}
    for t, m in types.items():
        d = events(m.fillna(False))
        for dt in d:
            ev_rows.append(dict(location=loc, region=REG_OF[loc], type=t, month=dt.month))
        rec[f'n_{t}'] = len(d)
        rec[f'cold_share_{t}'] = round(np.isin(d.month, COLD).mean(), 3) if len(d) else np.nan
    share_rows.append(rec)

    # seasonal LMF with season specific thresholds
    for sname, months in [('cold', COLD), ('warm', [4, 5, 6, 7, 8, 9])]:
        sel = ok & g.index.month.isin(months)
        Ps, Ss = P[sel], S[sel]
        pe, se = Ps > Ps.quantile(Q_SEASON), Ss > Ss.quantile(Q_SEASON)
        lmf = (pe & se).mean() / (pe.mean() * se.mean())
        lmf_rows.append(dict(location=loc, region=REG_OF[loc], season=sname, LMF=round(lmf, 2),
                             n_joint=int((pe & se).sum())))

E = pd.DataFrame(ev_rows)
cnt = (E.groupby(['type', 'region', 'month']).size().unstack('month', fill_value=0)
       .reindex(columns=range(1, 13), fill_value=0))
cnt.to_csv(os.path.join(OUT_DIR, 'season_monthly_counts.csv'))
SH = pd.DataFrame(share_rows)
SH.to_csv(os.path.join(OUT_DIR, 'season_cold_share.csv'), index=False)
L = pd.DataFrame(lmf_rows)
L.to_csv(os.path.join(OUT_DIR, 'season_lmf.csv'), index=False)

# figure: monthly share of events per type (all locations) and per region (joint)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
allm = E.groupby(['type', 'month']).size().unstack('month', fill_value=0).reindex(columns=range(1, 13), fill_value=0)
for t, c in zip(['joint', 'P_only', 'S_only'], ['k', 'tab:blue', 'tab:red']):
    ax[0].plot(range(1, 13), allm.loc[t] / allm.loc[t].sum(), 'o-', color=c, label=t)
ax[0].set_xticks(range(1, 13))
ax[0].set_xlabel('month')
ax[0].set_ylabel('share of events')
ax[0].set_title(f'All locations, events above the {Q} quantile', fontsize=9)
ax[0].legend(fontsize=8)
jr = cnt.loc['joint']
for r in REGIONS:
    if r in jr.index:
        ax[1].plot(range(1, 13), jr.loc[r] / jr.loc[r].sum(), 'o-', label=r)
ax[1].set_xticks(range(1, 13))
ax[1].set_xlabel('month')
ax[1].set_title('Joint events by region', fontsize=9)
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'fig_season_monthly.png'), dpi=200)
plt.show()

print(SH.groupby('region')[['cold_share_joint', 'cold_share_P_only', 'cold_share_S_only']].mean().round(2))
print(SH[['n_joint', 'n_P_only', 'n_S_only']].sum())
print(L.pivot(index='location', columns='season', values='LMF'))
