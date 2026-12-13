# Compound flood potential from rainfall and storm surge on the Croatian Adriatic coast: code and processed data

Python code and processed data for

> Krvavica, N., Gržić, M. M., Bujak, D., Šiljeg, A., Panđa, L., Petković, I., Štefan, L., Marić, I., Šiljeg, S., Ružić, I., Lončar, G., Rubinić, J., and Ilić, S.: Compound flood potential from rainfall and storm surge on the Croatian Adriatic coast, Natural Hazards and Earth System Sciences (submitted).

The analysis pairs measured daily rainfall at 26 coastal rain gauges of the Croatian Meteorological and Hydrological Service (DHMZ) with the daily maximum non-tidal storm surge of the CoExMed hindcast (Toomey et al., 2022), 1981–2023, and quantifies the dependence between the two drivers, the compound event potential (CEP), its seasonality, spatial extent and change since 1961, the compound hazard index (H) and the compound flood potential (CFP).

## Repository structure

```
code/             analysis and figure scripts (run in the order below)
data/             input data; only the map layers in data/gis are included (see "Input data")
processed_data/   results of each step (tables used in the paper and the Supplement)
figures/          created by the figure scripts
```

All paths are relative to the repository root. Each script has an `INPUTS` block at the top with all settings and can be run from Spyder (F5) or from the command line (`python code/<script>.py`).

## Requirements

Python 3 with the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

Copula fitting uses pyvinecopulib 1.0.1 (Nagler and Vatter). Tidal analysis uses UTide (Python port of Codiga, 2011). Colour maps are the Scientific colour maps (Crameri) from the package cmcrameri.

## Input data

The raw data cannot be redistributed by the authors and are therefore not included. They can be obtained as follows:

| Data | Source | Expected location |
| --- | --- | --- |
| Daily rainfall, DHMZ stations | Croatian Meteorological and Hydrological Service (DHMZ), https://meteo.hr, on request | `data/rainfall/4seaflood_rainfall_{station}_daily.tab` (tab-separated: date, rainfall in mm) |
| Hourly storm surge, CoExMed hindcast 1950–2023 | authors of Toomey et al. (2022), on request | `data/coexmed/QC_surge/4seaflood_coexmed_{location}_elev_qc_1950-2023.nc` (median of the selected nodes per location, variable `elev_wavedpt`, time in seconds since 1950-01-01 UTC); nodes nearest to the Prosika and Ustava Usce gauges in `data/coexmed/` |
| Hourly sea level, Bakar | Međugorac et al. (2021), SEANOE, https://doi.org/10.17882/85171 (CC BY-NC) | `data/tide_gauges/bakar.csv` |
| Hourly sea level, Golubinka, Prosika, Ustava Usce | Croatian Waters, https://www.voda.hr, on request | `data/tide_gauges/*.csv` |

Included in `data/gis`:

- `Countries_poly.*`: country polygons for the maps in Figures 1–4, 6 and 7, clipped to the Adriatic region and projected to ETRS89-LAEA (EPSG:3035). Source: Eurostat GISCO, Countries 2020 (CNTR_2020), https://ec.europa.eu/eurostat/web/gisco/geodata/reference-data/administrative-units-statistical-units/countries. © EuroGeographics for the administrative boundaries. Distributed under the GISCO terms of use: the source (EuroGeographics and UN-FAO) must be acknowledged and the data may not be used for commercial purposes.

The station file names, CoExMed location names and coordinates of all 26 locations are listed in the `LOCATIONS` block of `code/step1_pairing_qc.py`.

## Workflow

| Script | Content | Paper |
| --- | --- | --- |
| `step1_pairing_qc.py` | pairing of daily rainfall and daily maximum surge on the DHMZ rainfall day (06:00–06:00 UTC), quality checks, homogeneity tests, basic dependence statistics (Kendall τ, LMF, χ), lag check, season-adjusted LMF | Sects. 2.3, 2.5, 3.2 |
| `validation_surge.py` | validation of CoExMed against the non-tidal residual at four tide gauges | Sects. 2.4, 3.1, Table 3, Suppl. S1 |
| `step2_copula_jrp.py` | joint return period of the one-year levels and CEP (copula families without upper tail dependence; `FAMILY_SET = 'FULL'` for the sensitivity run) | Sects. 2.6, 3.3, Suppl. S4 |
| `step2b_sensitivity.py` | sensitivity to the selection quantile, a lag of ±1 day and annual maxima | Suppl. S4, Fig. S4 |
| `step2c_tail_dependence.py` | χ(q), χ̄(q) and the coefficient of tail dependence η | Sect. 3.3, Suppl. S3 |
| `step2d_dependence_components.py` | components of the factor over independence, regional contrasts of CEP, sensitivity of η | Sects. 3.2, 3.3 |
| `step2e_figure_S2_selected_pairs.py` | pairs selected for the copula at four locations | Fig. S2 |
| `step3_seasonality.py` | monthly distribution of joint, rainfall-only and surge-only events; cold- and warm-season LMF | Sects. 2.7, 3.4 |
| `step4_trends.py` | annual joint exceedance counts (modified Mann–Kendall test), moving windows, decomposition of the change | Sects. 2.8, 3.5 |
| `step4b_significance.py` | bootstrap and permutation tests of the change; Bakar tide gauge against CoExMed | Sect. 3.5, Table 4 |
| `step4c_surge_drift_gauges.py` | long-term behaviour of CoExMed against the tide gauges; change in dependence with observed surge at Bakar | Sects. 2.3, 3.5 |
| `step4d_change_robustness.py` | season-adjusted, cold-season and q = 0.99 variants of the change; homogeneity of the long rainfall records | Suppl. S6, Table S3 |
| `step4e_block_permutation.py` | field significance with permutation of 5- and 10-year blocks | Sect. 3.5, Suppl. S6 |
| `step5_spatial_coherence.py` | coastal events and co-occurrence of extremes against distance | Sect. 3.4, Suppl. S5 |
| `step6_composite_index.py` | compound hazard index H, compound flood potential CFP, sensitivity and rank intervals | Sects. 2.9, 2.10, 3.6, 3.7, Suppl. S7, S8 |
| `step6b_cep_table.py` | table of CEP per location for the figures | Figs. 3, 6 |
| `step7_gis_export.py` | results per location as GIS layers and tables | |
| `step8_figures.py` | Figures 1–6 and Figures S1, S3, S4 | |
| `step8b_figure_S6_hazard_exposure.py` | hazard against exposure | Fig. S6 |
| `step8c_figure_7_cfp_map.py` | map of CFP | Fig. 7 |

Steps 1, 2 to 2e, 3, 4 to 4e, 5, 6 and the validation need the raw data. Steps 6b, 7 and 8 to 8c run from `processed_data` alone and reproduce Figures 1–7 and S1, S3, S4 and S6.

## Processed data

| Folder | Files |
| --- | --- |
| `Step1` | `dependence_step1.csv` (thresholds, Kendall τ on conditional samples with Benjamini–Hochberg adjusted p values, joint exceedances per decade, LMF, χ, season-adjusted LMF per location); `diag_alignment_seasonality.csv` (LMF for surge shifted by −2 to +2 days); quality control tables `qc_*.csv` |
| `Step2` | `jrp_step2.csv` (levels, selected pairs, copula, joint return period with 90 % interval, factor over independence and empirical check per location and level); `copula_FULL_sensitivity/jrp_step2.csv` (all ten copula families); `tail_chi_chibar.csv`, `tail_eta.csv` (tail dependence); `dependence_components.csv`, `cep_regional_contrast.csv`, `cep_bootstrap_common_years.csv`, `eta_k_sensitivity.csv`; `sensitivity_*.csv` and `fig_sensitivity.png` (Fig. S4) |
| `Step3` | `season_monthly_counts.csv`, `season_cold_share.csv`, `season_lmf.csv` |
| `Step4` | `trend_*.csv` (annual counts, Mann–Kendall trends, moving windows, decomposition, significance of the change); `change_robustness_*.csv` (Table S3); `homogeneity_rain_1961_2023.csv`; `bakar_*.csv` and `surge_drift_gauges.csv` (comparison with tide gauges) |
| `Step5` | `coherence_events.csv` (coastal events, Table S2), `coherence_pairs.csv`, `coherence_summary.csv` |
| `Step6` | `composite_index.csv` (CEP, P1, S1, H, E, CFP and their ranks, sensitivity variants; Tables S4, S5); `composite_index_uncertainty.csv` (rank intervals); `composite_index_contrib.csv`; `composite_index_agreement.csv`; `cep_main_map.csv` |
| `Exposure` | `exposure_index.csv` (area of land below 5 m A, number of buildings N, building footprint area B, road length R and exposure index E within 5 km of each location); `cfp_rank_exposure_sensitivity.csv` (Table S6) |
| `Validation` | `validation_summary.csv` (Table 3), `validation_dependence_bootstrap.csv` (Table S1), `validation_lag_xcorr.csv`, panels of Fig. S1 |
| `GIS_results` | `cfp_locations.csv`, `cfp_gauges.csv` (all results per location and gauge, with coordinates) and `field_dictionary.csv` (description and unit of every field) |

The exposure indicators were derived in GIS from the 1 m lidar digital terrain model of the State Geodetic Administration (DGU) and from OpenStreetMap building footprints and roads (© OpenStreetMap contributors, Open Database License).

Not included because they contain the raw data: the paired daily series (`Step1/paired_daily_P_S_1981_2023.csv`) and the hourly observed residuals at the tide gauges (`Validation/surge_obs_residual_*.csv`). Both are recreated by `step1_pairing_qc.py` and `validation_surge.py` from the raw data.

## Licence

- Code (`code/`): MIT licence, see `LICENSE`.
- Processed data (`processed_data/`) and the tide gauge positions in `data/gis/Location_SWL_validation.*`: CC BY 4.0, except material derived from the Bakar tide gauge record, which is CC BY-NC 4.0 as required by its source; the affected files and rows are listed in `processed_data/LICENSE.md`.
- Third-party layers in `data/gis/`: `Countries_poly.*` under the Eurostat GISCO terms of use (© EuroGeographics; non-commercial use, source acknowledged). They are not covered by the MIT or CC BY 4.0 licence of this repository.

## References

- Codiga, D. L.: Unified tidal analysis and prediction using the UTide Matlab functions, Technical Report 2011-01, Graduate School of Oceanography, University of Rhode Island, 2011.
- Međugorac, I., Pasarić, M., and Orlić, M.: Historical sea-level measurements at Bakar (east Adriatic), SEANOE [data set], https://doi.org/10.17882/85171, 2021.
- Nagler, T. and Vatter, T.: pyvinecopulib: a Python interface to vinecopulib, https://github.com/vinecopulib/pyvinecopulib.
- Toomey, T., Amores, A., Marcos, M., and Orfila, A.: Coastal sea levels and wind-waves in the Mediterranean Sea since 1950 from a high-resolution ocean reanalysis, Front. Mar. Sci., 9, 991504, https://doi.org/10.3389/fmars.2022.991504, 2022.

## Contact

Nino Krvavica, University of Rijeka, Faculty of Civil Engineering (nino.krvavica@uniri.hr)
