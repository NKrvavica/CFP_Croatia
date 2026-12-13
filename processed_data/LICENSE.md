# Licence of the processed data

Except as stated below, the files in `processed_data/` are licensed under the Creative Commons Attribution 4.0 International licence (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/.

When using these data, please cite the paper given in the README of the repository.

The processed data are derived from third-party data (DHMZ rainfall, the CoExMed hindcast, tide gauge records of the University of Zagreb and Croatian Waters, the DGU terrain model and OpenStreetMap). The raw data are not included and remain subject to the terms of their providers (see the README).

## Exception: material derived from the Bakar tide gauge record

The Bakar sea-level record (Međugorac et al., 2021, SEANOE, https://doi.org/10.17882/85171) is distributed under the Creative Commons Attribution-NonCommercial 4.0 International licence (CC BY-NC 4.0), https://creativecommons.org/licenses/by-nc/4.0/. Material derived from it is therefore licensed under CC BY-NC 4.0 and may not be used for commercial purposes. This applies to:

- the whole files
  - `Step4/bakar_vs_coexmed_annual.csv`
  - `Step4/bakar_vs_coexmed_trends.csv`
  - `Step4/bakar_obs_dependence_change.csv`
- the rows for the Bakar gauge in
  - `Step4/surge_drift_gauges.csv`
  - `Validation/validation_summary.csv`
  - `Validation/validation_lag_xcorr.csv`
  - `Validation/validation_dependence_bootstrap.csv`
  - `GIS_results/cfp_gauges.csv`

When using this material, please also cite Međugorac, I., Pasarić, M., and Orlić, M.: Historical sea-level measurements at Bakar (east Adriatic), SEANOE [data set], https://doi.org/10.17882/85171, 2021.

The remaining rows of the mixed files listed above are licensed under CC BY 4.0.
