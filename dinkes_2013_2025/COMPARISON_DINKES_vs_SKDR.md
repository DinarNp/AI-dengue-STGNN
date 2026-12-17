# DINKES and SKDR dengue case counts, 2021–2025

## Short answer

The two sources agree on when outbreaks happen, but not on how many cases there are. How far apart they are depends on the regency:

| Region | SKDR total / DINKES total | Months where SKDR is higher | Monthly correlation (Pearson r) |
|---|---|---|---|
| Gunung Kidul | 0.74 (SKDR lower) | 11 of 59 | 0.93 |
| Sleman | 2.79 (SKDR higher) | 54 of 58 | 0.76 |
| Kota Yogyakarta | 1.00 (same total) | 32 of 60 | 0.77 |

- Sleman has the biggest gap. SKDR is higher in almost every month, on average 56 cases/month more (87 against 31), and the ratio grew from 1.7 in 2021 to 4.1 in 2025.
- Gunung Kidul is the reverse. SKDR is lower in 47 of 59 months. It counted only 36–52% of the DINKES cases in 2021–2023 and 83–86% in 2024–2025. The two series move together very closely (r = 0.93).
- In Kota Yogyakarta the totals match (ratio 1.00), but single months still differ by about 6 cases on average, which is 40% of the monthly mean.
- The two sources give exactly the same count in only 2 of the 177 months that both have.

The differences are systematic, not random noise. The Wilcoxon signed-rank test rejects "same counts" for Gunung Kidul and Sleman (p < 0.001), but not for Kota Yogyakarta (p = 0.66).

![DINKES and SKDR monthly cases and yearly totals](dinkes_vs_skdr_monthly.png)

## Data

- File: `data_monthly_3kab_2021_2025_DINKES_SKDR.csv`, 180 rows (3 regions × 60 months, Jan 2021 to Dec 2025), columns `SKDR_Cases` and `Dinkes_Cases`.
- The `SKDR_Cases` column is identical to the `Cases` column in `webapp_restructured/data/processed/training_data_2021_2025.csv` in all 180 months. So the webapp model is trained on SKDR counts.
- The `Dinkes_Cases` column matches `data_monthly_3kab_2013_2025_DINKES.xlsx` in all 177 months that the Excel file has.

Missing values recorded as 0: the CSV has `Dinkes_Cases = 0` for Gunung Kidul in December 2025 and for Sleman in November and December 2025. These months are blank in the DINKES Excel file, and SKDR has 53, 72 and 79 cases in them, so they are missing data, not zero cases. All comparisons here leave those three months out (177 months remain). Anyone who uses this CSV for training should treat them as missing too.

Possible gaps in SKDR: SKDR is 0 in January and February 2021 for both Gunung Kidul and Kota Yogyakarta, while DINKES has 14 and 4 (Gunung Kidul) and 5 and 9 (Kota Yogyakarta). This may be a start-up or reporting gap rather than zero cases. These months were kept in the comparison.

## Per-region statistics

Over the months both sources have:

| | Gunung Kidul | Sleman | Kota Yogyakarta |
|---|---|---|---|
| Months compared | 59 | 58 | 60 |
| Mean DINKES cases/month | 63.6 | 31.3 | 14.7 |
| Mean SKDR cases/month | 47.3 | 87.3 | 14.7 |
| Mean difference, SKDR − DINKES | −16.3 | +56.0 | 0.0 |
| Mean absolute difference | 23.2 | 58.2 | 6.0 |
| Months equal / SKDR higher / DINKES higher | 1 / 11 / 47 | 0 / 54 / 4 | 1 / 32 / 27 |
| Pearson r (same month) | 0.93 | 0.76 | 0.77 |
| Spearman ρ (same month) | 0.91 | 0.62 | 0.73 |
| Pearson r, SKDR one month earlier / later | 0.73 / 0.80 | 0.63 / 0.64 | 0.51 / 0.56 |
| Wilcoxon signed-rank p | < 0.001 | < 0.001 | 0.66 |

In all three regions the correlation is highest with no shift. Neither source runs ahead of the other in time, so the differences are in the counts, not in reporting delay.

## Yearly totals

| Region | Year | DINKES | SKDR | SKDR / DINKES |
|---|---|---|---|---|
| Gunung Kidul | 2021 | 171 | 89 | 0.52 |
| | 2022 | 455 | 200 | 0.44 |
| | 2023 | 263 | 95 | 0.36 |
| | 2024 | 1833 | 1526 | 0.83 |
| | 2025 (Jan–Nov) | 1028 | 881 | 0.86 |
| Sleman | 2021 | 282 | 491 | 1.74 |
| | 2022 | 330 | 610 | 1.85 |
| | 2023 | 146 | 514 | 3.52 |
| | 2024 | 675 | 1874 | 2.78 |
| | 2025 (Jan–Oct) | 384 | 1576 | 4.10 |
| Kota Yogyakarta | 2021 | 81 | 76 | 0.94 |
| | 2022 | 172 | 179 | 1.04 |
| | 2023 | 82 | 117 | 1.43 |
| | 2024 | 282 | 242 | 0.86 |
| | 2025 | 267 | 269 | 1.01 |

(2025 totals for Gunung Kidul and Sleman cover only the months DINKES has. The earlier report quoted the Sleman 2025 SKDR total as 1727, which includes November and December.)

## Peak month each year

Month (cases):

| Region | Year | DINKES peak | SKDR peak |
|---|---|---|---|
| Gunung Kidul | 2021 | Dec (60) | Nov (33) |
| | 2022 | Jan (139) | Jan (50) |
| | 2023 | Jan (42) | May (13) |
| | 2024 | Mar (342) | Mar (222) |
| | 2025 | Jan (385) | Jan (237) |
| Sleman | 2021 | Dec (54) | May (79) |
| | 2022 | Jan (80) | Jan (81) |
| | 2023 | Jan (52) | Jan (75) |
| | 2024 | May (115) | Apr (263) |
| | 2025 | Jan (79) | Feb (248) |
| Kota Yogyakarta | 2021 | Nov (17) | Nov (22) |
| | 2022 | Jan (41) | Jan (28) |
| | 2023 | Oct (12) | Nov (23) |
| | 2024 | Apr (41) | Apr (37) |
| | 2025 | Jan (57) | Jan (57) |

The peak falls in the same month or one month apart in 13 of 15 region-years. The two exceptions are Gunung Kidul 2023, a quiet year in which the SKDR peak is only 13 cases, and Sleman 2021 (December in DINKES, May in SKDR). In the two large outbreak years (2024 and early 2025) both sources put the peak in the same or the adjacent month in every region, but the size of the peak differs: the January 2025 Gunung Kidul peak is 385 in DINKES and 237 in SKDR.

## Why they might differ

This data cannot show the reason, but the pattern fits how the two systems usually work:

- SKDR (Sistem Kewaspadaan Dini dan Respons) is the Ministry of Health's early-warning system. Health facilities report suspected cases each week, usually without laboratory confirmation. DINKES counts are typically the cases the district health office has verified. A suspected-case system would be expected to count more, which fits Sleman.
- If SKDR records cases where they are reported (the facility) and DINKES where the patient lives, a regency with many referral hospitals would count more in SKDR and a neighbouring one fewer. Sleman (higher in SKDR) and Gunung Kidul (lower in SKDR) would fit this pattern, but this is a hypothesis that needs checking with the data providers.
- Facility coverage in SKDR may have changed over time, which would explain why the Sleman ratio grew from 1.7 to 4.1 and the Gunung Kidul ratio rose from about 0.4 to 0.85.

## What this means for the models

- The webapp model is trained on SKDR, and the 2013–2025 experiments use DINKES. Their error numbers measure errors against different targets and cannot be compared directly. For Sleman the targets differ by a factor of about 3.
- Within each source, the timing of outbreaks is consistent, so a model trained on either source learns the same seasonal and outbreak pattern. The scale of the forecasts will follow the source.
- The growing Sleman ratio means SKDR and DINKES do not just differ by a fixed factor, so one cannot be converted into the other with a single multiplier.
- One case source should be chosen for the webapp and the experiments. DINKES has the longer history (from 2013); SKDR is what the webapp uses now and may be available sooner each month. This is a decision for the project, ideally after asking DINKES DIY how each count is defined.
- If this CSV is used for training, the three DINKES zeros in late 2025 must be set to missing first.

## Files

| File | What it is |
|---|---|
| `compare_dinkes_skdr.py` | the comparison script |
| `dinkes_vs_skdr_monthly.png` | monthly series and yearly totals per region |
| `dinkes_vs_skdr_stats.csv` | per-region statistics |

Reproduce:

```bash
python3 dinkes_2013_2025/compare_dinkes_skdr.py
```
