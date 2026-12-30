# Replay drift report

> Historical report from the original 500-example student (product accuracy 48.2% on val).
> The currently deployed balanced student scores 60.5% product accuracy on the gold set;
> rerun `monitor/replay.py` and `monitor/drift.py --ref-accuracy 0.605` after deployment to
> refresh this baseline.

Reference: natural traffic 2023-01-01 to 2025-07-01 (1,951,949 complaints), median 108 words, credit_reporting 75% of complaints. Product accuracy on val: 48.2%.

![drift](drift.png)

| Month | Rows | Valid | PSI product (model) | PSI product (CFPB truth) | credit_reporting share (truth) | Product acc. | Median words | Latency p50 (ms) | Null: company / amount / contacted / resolution |
|---|---|---|---|---|---|---|---|---|---|
| 2026-01 | 40 | 100.0% | 4.72 | 7.89 | 0% | 35.0% | 155 | 925 | 65% / 65% / 0% / 2% |
| 2026-02 | 40 | 100.0% | 4.11 | 3.61 | 2% | 35.0% | 219 | 957 | 50% / 62% / 0% / 5% |
| 2026-03 | 40 | 100.0% | 5.38 | 3.67 | 2% | 40.0% | 176 | 963 | 52% / 65% / 2% / 2% |
| 2026-04 | 40 | 100.0% | 5.80 | 8.04 | 0% | 35.0% | 163 | 967 | 62% / 57% / 5% / 5% |
| 2026-05 | 40 | 100.0% | 4.54 | 7.99 | 0% | 45.0% | 211 | 1077 | 50% / 52% / 2% / 0% |
| 2026-06 | 40 | 100.0% | 5.34 | 8.00 | 0% | 65.0% | 230 | 1093 | 50% / 52% / 2% / 2% |

## Alerts

- **RETRAIN** 2026-01: product mix PSI 4.72 > 0.25
- **watch** 2026-01: median length 155 words (+44% vs reference)
- **RETRAIN** 2026-01: product accuracy 35.0% vs 48.2% on val
- **RETRAIN** 2026-02: product mix PSI 4.11 > 0.25
- **watch** 2026-02: median length 219 words (+103% vs reference)
- **RETRAIN** 2026-02: product accuracy 35.0% vs 48.2% on val
- **RETRAIN** 2026-03: product mix PSI 5.38 > 0.25
- **watch** 2026-03: median length 176 words (+63% vs reference)
- **RETRAIN** 2026-04: product mix PSI 5.80 > 0.25
- **watch** 2026-04: median length 163 words (+51% vs reference)
- **RETRAIN** 2026-04: product accuracy 35.0% vs 48.2% on val
- **RETRAIN** 2026-05: product mix PSI 4.54 > 0.25
- **watch** 2026-05: median length 211 words (+95% vs reference)
- **RETRAIN** 2026-06: product mix PSI 5.34 > 0.25
- **watch** 2026-06: median length 230 words (+113% vs reference)

## Rules

- `psi_product_major` = 0.25
- `psi_product_moderate` = 0.1
- `valid_rate_min` = 0.95
- `length_median_change` = 0.25
- `accuracy_drop` = 0.1
- `min_rows` = 30
