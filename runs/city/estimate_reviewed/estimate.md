# Estimate: outdoor tennis courts in São Paulo (2017 imagery)

Predictions: `runs/city/y11m_city.csv`  
Filters: `{'threshold': 0.7, 'min_area': 0.0, 'max_area': 1000000000.0, 'min_aspect': 0.0, 'max_aspect': 1000000000.0, 'match_m': 5.0}`  
Bootstrap: 2000 replicates (tiles resampled within strata)

| Definition | Estimate (difference) | 95 % CI | Ratio (P/R) | Expansion (no model) | 95 % CI | Audit precision | Audit recall |
|---|---|---|---|---|---|---|---|
| main | **1,432** | 1,124–1,724 | 1,684 | 538 | 269–915 | 0.667 | 0.600 |
| no_uncertain | **1,379** | 1,077–1,669 | 1,515 | 484 | 215–807 | 0.667 | 0.667 |
| strict | **1,109** | 808–1,325 | 674 | 215 | 54–484 | 0.444 | 1.000 |

## By stratum (main definition)

| Stratum | N tiles | Processed | Detections | Estimate | 95 % CI | Rule-of-three bound |
|---|---|---|---|---|---|---|
| urban | 16,147 | 16,147 | 1,347 | 1,455 | 1,132–1,724 | — |
| rural_built | 818 | 164 | 1 | -22 | -82–15 | — |
| rural_empty | 5,217 | 522 | 0 | 0 | 0–0 | 30 |
