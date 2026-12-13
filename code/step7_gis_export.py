# -*- coding: utf-8 -*-
"""
step7_gis_export.py

Collects the results per location into GIS layers and tables. The tables
cfp_locations.csv and cfp_gauges.csv are also the inputs of the figure
scripts (step8*).

Outputs (processed_data/GIS_results)
    cfp_results.gpkg            GeoPackage, CRS EPSG:3765 (HTRS96/TM), layers:
        locations               26 points, all results per location
        gauges                  4 tide gauges with validation statistics
        coastal_events          one point per location and top coastal event
                                (largest events of Sect. 3.4), for event maps
    cfp_locations.shp           same as layer 'locations' (field names <= 10 chars)
    cfp_gauges.shp              same as layer 'gauges'
    cfp_locations.csv           same table with lon, lat (EPSG:4326) and x, y (EPSG:3765)
    cfp_gauges.csv
    field_dictionary.csv        field name, description, unit, source file
    cfp_results.qml_hint.txt    suggested classes for the main map

All numbers are copied from the result files of Steps 1 to 6; nothing is
recomputed here.


"""

import os
import numpy as np
import pandas as pd
import geopandas as gpd

# Repository root: this script lives in <root>/code
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# =============================================================================
# INPUTS
# =============================================================================
BASE = os.path.join(ROOT, 'processed_data')
GAUGE_SHP = os.path.join(ROOT, 'data', 'gis', 'Location_SWL_validation.shp')
OUT_DIR = os.path.join(BASE, 'GIS_results')
CRS_OUT = 'EPSG:3765'
Q_MAIN = 0.997
N_TOP_EVENTS = 5
REGIONS = {
    'Istria': ['Umag', 'Porec', 'Rovinj', 'Pula'],
    'Kvarner': ['Rijeka', 'Kraljevica', 'Crikvenica', 'Senj', 'Cres', 'Mali_Losinj', 'Rab'],
    'N Dalmatia': ['Novalja', 'Pag', 'Zadar', 'Biograd', 'Sibenik', 'Skradin'],
    'C Dalmatia': ['Split', 'Supetar', 'Hvar', 'Jelsa', 'Komiza', 'Makarska'],
    'S Dalmatia': ['Korcula', 'Ploce', 'Dubrovnik'],
}


NAME_HR = {'Porec': 'Poreč', 'Mali_Losinj': 'Mali Lošinj', 'Sibenik': 'Šibenik', 'Komiza': 'Komiža',
           'Korcula': 'Korčula', 'Ploce': 'Ploče'}
GAUGE_NAME = {'Bakar': 'Bakar', 'Golubinka': 'Golubinka_vs_Zadar', 'Prosika': 'Prosika',
              'Ustava usce': 'Ustava_usce'}
os.makedirs(OUT_DIR, exist_ok=True)
ORDER = [l for ls in REGIONS.values() for l in ls]
REG_OF = {l: r for r, ls in REGIONS.items() for l in ls}

F = {  # source files
    'dep': os.path.join(BASE, 'Step1', 'dependence_step1.csv'),
    'jrp': os.path.join(BASE, 'Step2', 'jrp_step2.csv'),
    'jrp_full': os.path.join(BASE, 'Step2', 'copula_FULL_sensitivity', 'jrp_step2.csv'),
    'eta': os.path.join(BASE, 'Step2', 'tail_eta.csv'),
    'sens': os.path.join(BASE, 'Step2', 'sensitivity_metrics.csv'),
    'cold': os.path.join(BASE, 'Step3', 'season_cold_share.csv'),
    'slmf': os.path.join(BASE, 'Step3', 'season_lmf.csv'),
    'trend': os.path.join(BASE, 'Step4', 'trend_dependence_change_significance.csv'),
    'mk': os.path.join(BASE, 'Step4', 'trend_mk.csv'),
    'dec': os.path.join(BASE, 'Step4', 'trend_decomposition.csv'),
    'ev': os.path.join(BASE, 'Step5', 'coherence_events.csv'),
    'ci': os.path.join(BASE, 'Step6', 'composite_index.csv'),
    'ciu': os.path.join(BASE, 'Step6', 'composite_index_uncertainty.csv'),
    'val': os.path.join(BASE, 'Validation', 'validation_summary.csv'),
}
FIELDS = []  # (field, description, unit, source)


def add(df, field, values, desc, unit, src):
    df[field] = values
    FIELDS.append((field, desc, unit, src))


# =============================================================================
# LOCATIONS
# =============================================================================
dep = pd.read_csv(F['dep']).set_index('location').loc[ORDER]
jrp = pd.read_csv(F['jrp'])
J = jrp[np.isclose(jrp.q_level, Q_MAIN)].set_index('location').loc[ORDER]
J99 = jrp[np.isclose(jrp.q_level, 0.99)].set_index('location').loc[ORDER]
L = pd.DataFrame(index=ORDER)
add(L, 'name', ORDER, 'location identifier used in the scripts', '', 'Step1')
add(L, 'name_hr', [NAME_HR.get(l, l.replace('_', ' ')) for l in ORDER], 'location name with Croatian characters', '', '')
add(L, 'region', [REG_OF[l] for l in ORDER], 'region', '', '')
add(L, 'lon', dep.lon.values, 'longitude', 'deg E', 'Step1')
add(L, 'lat', dep.lat.values, 'latitude', 'deg N', 'Step1')
# dependence (Step 1)
add(L, 'tau_S', dep.tau_condS_lag0.values, 'Kendall tau, rainfall on surge peaks (same day)', '', 'Step1')
add(L, 'tauS_q', dep.q_bh_condS_lag0.values, 'BH adjusted p value of tau_S', '', 'Step1')
add(L, 'tauS_sig', (dep.q_bh_condS_lag0 < 0.05).astype(int).values, 'tau_S significant (1) at q < 0.05', '', 'Step1')
add(L, 'tau_P', dep.tau_condP_lag0.values, 'Kendall tau, surge on rainfall peaks (same day)', '', 'Step1')
add(L, 'tauP_sig', (dep.q_bh_condP_lag0 < 0.05).astype(int).values, 'tau_P significant (1) at q < 0.05', '', 'Step1')
add(L, 'LMF95', dep.LMF95.values, 'likelihood multiplication factor, q = 0.95', '', 'Step1')
add(L, 'LMF95_adj', dep.LMF95_season_adj.values, 'LMF, q = 0.95, season adjusted', '', 'Step1')
add(L, 'LMF99', dep.LMF99.values, 'likelihood multiplication factor, q = 0.99', '', 'Step1')
add(L, 'chi95', dep.chi95.values, 'empirical chi, q = 0.95', '', 'Step1')
add(L, 'jnt95_dec', dep.joint95_per_decade.values, 'joint days above q = 0.95 per decade', 'days per decade', 'Step1')
# joint probability (Step 2, main = families without upper tail dependence)
add(L, 'P1yr_mm', J.xP_mm.values, 'daily rainfall level, q = 0.997 (about 1 year)', 'mm', 'Step2')
add(L, 'S1yr_m', J.xS_m.values, 'daily maximum surge level, q = 0.997 (about 1 year)', 'm', 'Step2')
add(L, 'JRP_yr', J.JRP_avg_yr.values, 'joint return period at q = 0.997, model average', 'years', 'Step2')
add(L, 'JRP_lo', J.JRP_avg_q05.values, 'JRP, 5 % bootstrap quantile', 'years', 'Step2')
add(L, 'JRP_hi', J.JRP_avg_q95.values, 'JRP, 95 % bootstrap quantile', 'years', 'Step2')
add(L, 'CEP_pct', 100 / J.JRP_avg_yr.values, 'compound event potential: annual probability of joint exceedance of the 1 year levels', '% per year', 'Step2')
add(L, 'CEP_lo', 100 / J.JRP_avg_q95.values, 'CEP, lower limit of 90 % interval', '% per year', 'Step2')
add(L, 'CEP_hi', 100 / J.JRP_avg_q05.values, 'CEP, upper limit of 90 % interval', '% per year', 'Step2')
add(L, 'factor', J.factor_avg.values, 'JRP under independence / JRP, q = 0.997', '', 'Step2')
add(L, 'factor_lo', (J.JRP_ind_yr / J.JRP_avg_q95).values, 'factor, lower limit of 90 % interval', '', 'Step2')
add(L, 'factor_hi', (J.JRP_ind_yr / J.JRP_avg_q05).values, 'factor, upper limit of 90 % interval', '', 'Step2')
add(L, 'factor99', J99.factor_avg.values, 'JRP under independence / JRP, q = 0.99', '', 'Step2')
add(L, 'copula', J.copula.values, 'best copula family (AIC), q = 0.997', '', 'Step2')
add(L, 'n_emp', J.n_emp.values, 'observed joint events above the 1 year levels, 1981-2023', 'count', 'Step2')
add(L, 'consist', J.model_data_consistent.astype(int).values, 'model consistent with observed frequency (1)', '', 'Step2')
if os.path.exists(F['jrp_full']):
    jf = pd.read_csv(F['jrp_full'])
    JF = jf[np.isclose(jf.q_level, Q_MAIN)].set_index('location').loc[ORDER]
    add(L, 'CEP_full', 100 / JF.JRP_avg_yr.values, 'CEP with the full set of ten copula families (upper bound)', '% per year', 'Step2/copula_FULL_sensitivity')
# tail dependence
eta = pd.read_csv(F['eta'])
for season, suf in [('all', ''), ('cold', '_c')]:
    e = eta[eta.season == season].set_index('location').loc[ORDER]
    add(L, f'eta{suf}', e.eta.values, f'coefficient of tail dependence, {season} days', '', 'Step2 tail')
    add(L, f'eta{suf}_lo', e.eta_q05.values, f'eta, 5 % bootstrap quantile, {season} days', '', 'Step2 tail')
    add(L, f'eta{suf}_hi', e.eta_q95.values, f'eta, 95 % bootstrap quantile, {season} days', '', 'Step2 tail')
# sensitivity (annual maxima)
sens = pd.read_csv(F['sens'])
am = sens[sens.variant == 'AM'].set_index('location').loc[ORDER]
add(L, 'tauAM_S', am.tau_AM_condS.values, 'Kendall tau, annual maxima of surge', '', 'Step2 sensitivity')
# seasonality
cold = pd.read_csv(F['cold']).set_index('location').loc[ORDER]
add(L, 'n_joint99', cold.n_joint.values, 'joint events above q = 0.99, 1981-2023', 'count', 'Step3')
add(L, 'cold_jnt', cold.cold_share_joint.values, 'share of joint events in October-March', '', 'Step3')
add(L, 'cold_Ponly', cold.cold_share_P_only.values, 'share of rainfall only events in October-March', '', 'Step3')
slmf = pd.read_csv(F['slmf']).pivot(index='location', columns='season', values='LMF').loc[ORDER]
add(L, 'LMF_cold', slmf.cold.values, 'LMF q = 0.95 within the cold season', '', 'Step3')
add(L, 'LMF_warm', slmf.warm.values, 'LMF q = 0.95 within the warm season', '', 'Step3')
add(L, 'LMF_ratio', (slmf.cold / slmf.warm).values, 'cold to warm season LMF ratio', '', 'Step3')
# change (Step 4, trend subset only)
tr = pd.read_csv(F['trend']).set_index('location').reindex(ORDER)
add(L, 'trend_set', tr.dln_dependence.notna().astype(int).values, 'location in the trend subset 1961-2023 (1)', '', 'Step4')
add(L, 'dlnLMF', tr.dln_dependence.values, 'change in LMF, log ratio 1992-2023 vs 1961-1991', '', 'Step4')
add(L, 'dlnLMF_lo', tr.dependence_ci05.values, 'dlnLMF, 5 % bootstrap quantile', '', 'Step4')
add(L, 'dlnLMF_hi', tr.dependence_ci95.values, 'dlnLMF, 95 % bootstrap quantile', '', 'Step4')
add(L, 'dlnLMF_p', tr.dependence_p_perm.values, 'dlnLMF, permutation p value', '', 'Step4')
add(L, 'dLMF_sig', (tr.dependence_p_perm < 0.05).astype(float).where(tr.dependence_p_perm.notna()).values, 'dlnLMF significant (1) at p < 0.05', '', 'Step4')
add(L, 'dlnPrain', tr.dln_rain.values, 'change in rainfall exceedance frequency, log ratio', '', 'Step4')
add(L, 'dlnPsurge', tr.dln_surge.values, 'change in surge exceedance frequency, log ratio (model, not confirmed by gauges)', '', 'Step4')
add(L, 'dlnJoint', tr.dln_joint.values, 'change in joint exceedance frequency, log ratio', '', 'Step4')
mk = pd.read_csv(F['mk'])
mkj = mk[mk.variable == 'joint'].set_index('location').reindex(ORDER)
add(L, 'mk_joint_z', mkj.z.values, 'modified Mann Kendall z, annual joint days', '', 'Step4')
add(L, 'mk_joint_p', mkj.p.values, 'modified Mann Kendall p, annual joint days', '', 'Step4')
add(L, 'sen_joint', mkj.sen_slope_per_decade.values, 'Sen slope of annual joint days', 'days per decade', 'Step4')
# composite indices (Step 6)
ci = pd.read_csv(F['ci']).set_index('location').loc[ORDER]
ciu = pd.read_csv(F['ciu']).set_index('location').loc[ORDER]
add(L, 'P1yr_mm', ci.P1yr_mm.values, 'daily rainfall exceeded about once per year (daily quantile 0.997)', 'mm', 'Step6')
add(L, 'S1yr_m', ci.S1yr_m.values, 'daily maximum surge exceeded about once per year (daily quantile 0.997)', 'm', 'Step6')
add(L, 'P10_mm', ci.P10_mm.values, '10 year daily rainfall (GPD), sensitivity only', 'mm', 'Step6')
add(L, 'S10_m', ci.S10_m.values, '10 year daily maximum surge (GPD), sensitivity only', 'm', 'Step6')
add(L, 'nCEP', ci.nCEP.values, 'CEP / 95th percentile over the locations', '', 'Step6')
add(L, 'nP1', ci.nP.values, 'P1yr / 95th percentile over the locations', '', 'Step6')
add(L, 'nS1', ci.nS.values, 'S1yr / 95th percentile over the locations', '', 'Step6')
add(L, 'H_idx', ci.H.values, 'compound hazard index H, geometric mean of nCEP, nP1, nS1', '1 = 95th percentile level', 'Step6')
add(L, 'H_rank', ci.H_rank.values, 'rank of H (1 = highest)', '', 'Step6')
add(L, 'H_rk_lo', ciu.H_mc_rank_q05.values, 'rank of H, 5 % quantile over weights and normalisation', '', 'Step6')
add(L, 'H_rk_hi', ciu.H_mc_rank_q95.values, 'rank of H, 95 % quantile over weights and normalisation', '', 'Step6')
add(L, 'H_rkb_lo', ciu.H_boot_rank_q05.values, 'rank of H, 5 % bootstrap quantile (sampling)', '', 'Step6')
add(L, 'H_rkb_hi', ciu.H_boot_rank_q95.values, 'rank of H, 95 % bootstrap quantile (sampling)', '', 'Step6')
add(L, 'E_idx', ci.E.values, 'exposure index (authors, low lying built environment)', '', 'Exposure')
add(L, 'nE', ci.nE.values, 'percentile rank of E over the locations (rank / N), as used in CFP', '0-1', 'Step6')
add(L, 'CFP_idx', ci.CFP.values, 'compound flood potential CFP, geometric mean of the percentile ranks of H and E', '0-1', 'Step6')
add(L, 'CFP_rank', ci.CFP_rank.values, 'rank of CFP (1 = highest)', '', 'Step6')
if 'CFP_boot_rank_q05' in ciu:
    add(L, 'CFP_rkb_lo', ciu.CFP_boot_rank_q05.values, 'rank of CFP, 5 % bootstrap quantile (sampling of H)', '', 'Step6')
    add(L, 'CFP_rkb_hi', ciu.CFP_boot_rank_q95.values, 'rank of CFP, 95 % bootstrap quantile (sampling of H)', '', 'Step6')
    add(L, 'CFP_rk_lo', ciu.CFP_mc_rank_q05.values, 'rank of CFP, 5 % quantile over weights and normalisation', '', 'Step6')
    add(L, 'CFP_rk_hi', ciu.CFP_mc_rank_q95.values, 'rank of CFP, 95 % quantile over weights and normalisation', '', 'Step6')
if 'CFP_A' in ci:
    add(L, 'CFP_A', ci.CFP_A.values, 'CFP sensitivity: H and E/P95(E), equal-influence weight of E', '0-1', 'Step6')
    add(L, 'CFP_A_rank', ci.CFP_A_rank.values, 'rank of CFP_A (1 = highest)', '', 'Step6')
if 'I_paprotny' in ci:
    add(L, 'I_paprot', ci.I_paprotny.values, 'reference: original Paprotny form (arithmetic, copula on all days)', '0-1', 'Step6')
# coastal events
ev = pd.read_csv(F['ev'])
cnt = {l: int(ev.locations.str.split(';').apply(lambda x: l in x).sum()) for l in ORDER}
add(L, 'n_coastev', [cnt[l] for l in ORDER], 'number of coastal joint events (q = 0.99) the location took part in', 'count', 'Step5')
add(L, 'in_2020dec', [int(l in ev.iloc[0].locations.split(';')) if ev.iloc[0].start.startswith('2020-12') else 0
                      for l in ORDER], 'part of the 7-10 December 2020 event (1)', '', 'Step5')

num = L.select_dtypes('number').columns
L[num] = L[num].astype(float).round(4)
G = gpd.GeoDataFrame(L.reset_index(drop=True), geometry=gpd.points_from_xy(L.lon, L.lat), crs='EPSG:4326').to_crs(CRS_OUT)
G['x_3765'] = G.geometry.x.round(1)
G['y_3765'] = G.geometry.y.round(1)
FIELDS += [('x_3765', 'easting, HTRS96/TM', 'm', ''), ('y_3765', 'northing, HTRS96/TM', 'm', '')]

# =============================================================================
# GAUGES
# =============================================================================
g = gpd.read_file(GAUGE_SHP).to_crs(CRS_OUT)
val = pd.read_csv(F['val']).set_index('gauge')
rows = []
for _, r in g.iterrows():
    key = GAUGE_NAME.get(r['Location'], r['Location'])
    v = val.loc[key]
    rows.append(dict(name=r['Location'], val_key=key, period=f"{v['first'][:4]}-{v['last'][:4]}",
                     r_hourly=v.r_hourly, r_dmax=v.r_daily_max, q99_obs=v['q0.99_obs'], q99_mod=v['q0.99_mod'],
                     bias99_pc=round(100 * (v['q0.99_mod'] / v['q0.99_obs'] - 1), 1),
                     hit5=v.hit_rate_top5pct, LMF_obs=v.LMF95_obs, LMF_mod=v.LMF95_mod,
                     tau_obs=v.tau_condS_obs, tau_mod=v.tau_condS_mod, geometry=r.geometry))
GG = gpd.GeoDataFrame(rows, crs=CRS_OUT)
GG['lon'] = GG.to_crs('EPSG:4326').geometry.x.round(5)
GG['lat'] = GG.to_crs('EPSG:4326').geometry.y.round(5)

# =============================================================================
# TOP COASTAL EVENTS (one point per affected location)
# =============================================================================
ev = ev.sort_values(['n_locations', 'S_max_m'], ascending=False).head(N_TOP_EVENTS)
erows = []
for k, (_, e) in enumerate(ev.iterrows(), 1):
    for l in e.locations.split(';'):
        erows.append(dict(event_id=k, start=e.start, end=e.end, n_loc=e.n_locations,
                          footpr_km=e.footprint_km, name=l, lon=float(dep.loc[l, 'lon']),
                          lat=float(dep.loc[l, 'lat'])))
E = pd.DataFrame(erows)
EG = gpd.GeoDataFrame(E, geometry=gpd.points_from_xy(E.lon, E.lat), crs='EPSG:4326').to_crs(CRS_OUT)

# =============================================================================
# WRITE
# =============================================================================
gpkg = os.path.join(OUT_DIR, 'cfp_results.gpkg')
if os.path.exists(gpkg):
    os.remove(gpkg)
G.to_file(gpkg, layer='locations', driver='GPKG')
GG.to_file(gpkg, layer='gauges', driver='GPKG')
EG.to_file(gpkg, layer='coastal_events', driver='GPKG')
too_long = [c for c in G.columns if len(c) > 10]
assert not too_long, too_long
G.to_file(os.path.join(OUT_DIR, 'cfp_locations.shp'), encoding='UTF-8')
GG.to_file(os.path.join(OUT_DIR, 'cfp_gauges.shp'), encoding='UTF-8')
G.drop(columns='geometry').to_csv(os.path.join(OUT_DIR, 'cfp_locations.csv'), index=False, encoding='utf-8-sig')
GG.drop(columns='geometry').to_csv(os.path.join(OUT_DIR, 'cfp_gauges.csv'), index=False, encoding='utf-8-sig')
pd.DataFrame(FIELDS, columns=['field', 'description', 'unit', 'source']).to_csv(
    os.path.join(OUT_DIR, 'field_dictionary.csv'), index=False, encoding='utf-8-sig')
with open(os.path.join(OUT_DIR, 'cfp_results.qml_hint.txt'), 'w', encoding='utf-8') as f:
    f.write('CEP map: layer locations, field CEP_pct, graduated symbols,\n'
            'classes 1.0-1.5, 1.5-2.5, 2.5-3.5, 3.5-4.5, 4.5-5.5 % per year;\n'
            'label field name_hr. Interval: CEP_lo, CEP_hi.\n'
            'Hazard map: field H_idx, classes 0.45-0.55, 0.55-0.65, 0.65-0.75, 0.75-0.85, 0.85-1.1;\n'
            'rank interval H_rk_lo, H_rk_hi. CFP map: field CFP_idx once exposure exists.\n'
            'Change map (Fig. 3f / 7): field dlnLMF, filter trend_set = 1,\n'
            'diverging colours centred on 0, filled symbol where dLMF_sig = 1.\n'
            'Seasonal map (Fig. 3c): field LMF_ratio, diverging colours centred on 1.\n'
            'CRS of all layers: EPSG:3765 (HTRS96/TM); lon/lat fields are EPSG:4326.\n')
print(G[['name', 'region', 'CEP_pct', 'factor', 'eta', 'dlnLMF', 'H_idx', 'H_rank']].to_string())
print('fields:', len(G.columns), 'written to', OUT_DIR)
