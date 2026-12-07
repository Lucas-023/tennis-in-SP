# Estimate: outdoor tennis courts in São Paulo (2017 imagery)

Predictions: `runs/city/y11m_city.csv`  
Filters: `{'threshold': 0.7, 'min_area': 0.0, 'max_area': 1000000000.0, 'min_aspect': 0.0, 'max_aspect': 1000000000.0, 'match_m': 5.0}`  
Bootstrap: 2000 replicates (tiles resampled within strata)

| Definition | Estimate (difference) | 95 % CI | Ratio (P/R) | Expansion (no model) | 95 % CI | Audit precision | Audit recall |
|---|---|---|---|---|---|---|---|
| main | **1,486** | 1,320–1,706 | 1,852 | 592 | 269–1,023 | 0.889 | 0.727 |
| no_uncertain | **1,432** | 1,297–1,616 | 1,684 | 538 | 215–916 | 0.889 | 0.800 |
| strict | **1,217** | 1,038–1,352 | 1,010 | 323 | 54–646 | 0.667 | 1.000 |

## By stratum (main definition)

| Stratum | N tiles | Processed | Detections | Estimate | 95 % CI | Rule-of-three bound |
|---|---|---|---|---|---|---|
| urban | 16,147 | 16,147 | 1,347 | 1,508 | 1,347–1,724 | — |
| rural_built | 818 | 164 | 1 | -22 | -82–15 | — |
| rural_empty | 5,217 | 522 | 0 | 0 | 0–0 | 30 |
