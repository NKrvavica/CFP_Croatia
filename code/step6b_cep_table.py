# -*- coding: utf-8 -*-
"""
step6b_cep_table.py

Table of the compound event potential (CEP) per location, used by the
figure scripts (Figs. 3 and 6).

CEP = 100 / JRP (% per year) is the annual rate of events in which daily
rainfall and daily maximum surge both exceed their one-year levels (daily
quantile Q_LEVEL) on the same day. JRP is the Akaike-weighted copula estimate
of step2_copula_jrp.py, with its 90 % block bootstrap interval; the empirical
rate is the declustered count of observed joint events.

Input
    processed_data/Step1/dependence_step1.csv
    processed_data/Step2/jrp_step2.csv
Output
    processed_data/Step6/cep_main_map.csv


"""

import os
import numpy as np
import pandas as pd

# Repository root: this script lives in <root>/code
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# =============================================================================
# INPUTS
# =============================================================================
BASE = os.path.join(ROOT, 'processed_data')
STEP1_FILE = os.path.join(BASE, 'Step1', 'dependence_step1.csv')
STEP2_FILE = os.path.join(BASE, 'Step2', 'jrp_step2.csv')
OUT_DIR = os.path.join(BASE, 'Step6')
Q_LEVEL = 0.997
REGIONS = {
    'Istria': ['Umag', 'Porec', 'Rovinj', 'Pula'],
    'Kvarner': ['Rijeka', 'Kraljevica', 'Crikvenica', 'Senj', 'Cres', 'Mali_Losinj', 'Rab'],
    'N Dalmatia': ['Novalja', 'Pag', 'Zadar', 'Biograd', 'Sibenik', 'Skradin'],
    'C Dalmatia': ['Split', 'Supetar', 'Hvar', 'Jelsa', 'Komiza', 'Makarska'],
    'S Dalmatia': ['Korcula', 'Ploce', 'Dubrovnik'],
}

os.makedirs(OUT_DIR, exist_ok=True)
ORDER = [l for ls in REGIONS.values() for l in ls]

# =============================================================================
# TABLE
# =============================================================================
dep = pd.read_csv(STEP1_FILE).set_index('location')
jrp = pd.read_csv(STEP2_FILE)
jrp = jrp[np.isclose(jrp.q_level, Q_LEVEL)].set_index('location')
R = pd.DataFrame(index=ORDER)
R['lat'], R['lon'] = dep.loc[ORDER, 'lat'], dep.loc[ORDER, 'lon']
R['CEP_pct'] = 100 / jrp.loc[ORDER, 'JRP_avg_yr']
R['CEP_lo'] = 100 / jrp.loc[ORDER, 'JRP_avg_q95']
R['CEP_hi'] = 100 / jrp.loc[ORDER, 'JRP_avg_q05']
R['CEP_emp_pct'] = 100 / jrp.loc[ORDER, 'JRP_emp_yr']
R.round(3).to_csv(os.path.join(OUT_DIR, 'cep_main_map.csv'), index_label='location')
print(R.round(2).to_string())
