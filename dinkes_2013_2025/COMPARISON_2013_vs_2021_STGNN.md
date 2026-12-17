# Does adding 2013–2020 data improve the STGNN predictions?

Comparison of the webapp STGNN trained on DINKES cases + NASA POWER climate for 2013–2025 against the same model trained on 2021–2025 only, with the webapp's own training data as a reference.

Run date: 2 December 2026, with the fixed trainer (section 6: best-epoch weights restored, monthly detection from the data columns, collapse guard). Script: `compare_stgnn_history_length.py`. Results: `results_history_length.json` (final run), `results_ndvi.json` (NDVI runs), `results_horizon*.json` (2 and 3 months ahead) and `results_history_length_before_fix.json` (first run, before the trainer fixes).

## Short answer

No. Adding 2013–2020 does not improve the predictions, and on average it makes them worse. On the same 12 test months (November 2024 to October 2025), over 10 training runs each:

| | 2013–2025 | 2021–2025 |
|---|---|---|
| MAE (mean ± sd over runs) | 31.7 ± 4.8 | 28.9 ± 5.7 |
| R² | 0.09 | 0.25 |
| Ensemble (mean of the 10 runs), MAE / R² | 29.6 / 0.17 | 23.8 / 0.47 |
| Naive forecast "next month = this month", MAE / R² | 28.4 / 0.09 | 28.4 / 0.09 |

The 2021–2025 ensemble beats the naive forecast on MAE, RMSE and R². The 2013–2025 ensemble beats it on RMSE and R² but not on MAE.

The advantage of 2021–2025 is consistent in direction but not clearly significant. It is better in 6 of 10 seeds (paired Wilcoxon, p = 0.32) and in 24 of 36 region-months for the ensemble (Wilcoxon, p = 0.04). A bootstrap over test months, which allows for neighbouring months being correlated, puts the MAE gap at 5.8 cases/month with a 95% interval of −4.5 to 17.1.

The 2013–2025 model is biased toward old case levels: it over-predicts Sleman by 24 cases/month on average and under-predicts Gunung Kidul by 39 (section 4). With the current features, training on 2021–2025 is the better choice. It is also four to six times faster.

Adding monthly NDVI from Google Earth Engine (MODIS MOD13A3) did not improve either version (section 3, "Adding NDVI"). For 2013–2025 the results with and without NDVI are the same (MAE 31.8 against 31.7). For 2021–2025, NDVI made the forecasts slightly worse and less stable across seeds (MAE 33.7 against 28.9, ensemble 26.1 against 23.8), though that difference is not significant either. The best configuration is still 2021–2025 without NDVI.

The full grid (section 3, "Full grid") repeats this at 1, 2 and 3 months ahead, for both data periods with and without NDVI, against three simple forecasts (ensemble MAE):

| | 1 month ahead | 2 months ahead | 3 months ahead |
|---|---|---|---|
| 2013–2025 | 29.6 | 30.8 | 33.5 |
| 2013–2025 + NDVI | 30.0 | 31.1 | 31.4 |
| 2021–2025 | **23.8** | **28.9** | 28.9 |
| 2021–2025 + NDVI | 26.1 | 31.4 | **26.6** |
| Best simple forecast (last observed month) | 28.4 | 37.7 | 44.7 |

- 2021–2025 is better than or equal to 2013–2025 at every horizon, with and without NDVI, and has the higher R² in every case.
- NDVI helps only at 3 months ahead, by about 2 cases/month for both data periods.
- At 1 month ahead only 2021–2025 beats the simple forecast; at 2–3 months ahead every STGNN variant beats every simple forecast, by 17% to 40%.

## 1. What was compared

| | N13 | N21 | W3 | W5 |
|---|---|---|---|---|
| Cases | DINKES | DINKES | Webapp CSV (SKDR) | Webapp CSV (SKDR) |
| Climate | NASA POWER monthly | NASA POWER monthly | OpenWeather (monthly mean of daily values) | OpenWeather |
| NDVI | none (pipeline fills a constant); with NDVI in N13V | none; with NDVI in N21V | yes (NEO) | yes (NEO) |
| Regions | Gunung Kidul, Sleman, Kota Yogyakarta | same 3 | same 3 | + Bantul, Kulon Progo |
| Period used | Jan 2013 – Oct 2025 (154 months) | Jan 2021 – Oct 2025 (58 months) | Jan 2021 – Oct 2025 | Jan 2021 – Oct 2025 |
| Training targets per region | 132 months | 36 months | 36 months | 36 months |

Coordinates used for N13 and N21 (from the DINKES Excel file): Gunung Kidul (−7.9930, 110.5579), Sleman (−7.6894, 110.3813), Kota Yogyakarta (−7.8013, 110.3647). They set the Latitude/Longitude features, the spatial graph and the NASA POWER request points.

N13 against N21 is the actual experiment: the only difference between them is the eight extra years. W3 and W5 use the data in `webapp_restructured/data/processed/training_data_2021_2025.csv` (the file behind model `STGNN_V.2.0_210426`) and are included as a reference only, because the case counts come from a different source.

### The two case sources do not agree

For 2021–2025, the DINKES counts differ from the webapp counts in 175 of 180 region-months. The monthly series are correlated (r = 0.93 for Gunung Kidul, 0.76 for Sleman, 0.77 for Kota Yogyakarta), but the yearly totals differ a lot, especially for Sleman:

| Region | Year | Webapp (SKDR) | DINKES |
|---|---|---|---|
| Gunung Kidul | 2024 | 1526 | 1833 |
| Sleman | 2023 | 514 | 146 |
| Sleman | 2024 | 1874 | 675 |
| Sleman | 2025 | 1727 | 384 |
| Kota Yogyakarta | 2024 | 242 | 282 |

The climate inputs also differ. Over the overlapping months, OpenWeather humidity averages 64.6% against 85.1% from NASA POWER, and average temperature 29.4 °C against 25.7 °C. Because the targets differ, an MAE on the webapp data and an MAE on the DINKES data measure errors against different numbers, so the W rows below cannot be ranked against the N rows.

## 2. Method

### Same model code as the webapp

`webapp_restructured/app/services/training.py` trains through the repository root modules, and the script imports the same ones:

- `data/preprocessor.py` (`DengueDataPreprocessor`): lag features, StandardScaler, log1p target when the mean is above 8, adaptive hyper-parameters
- `models/graph_constructor.py`: spatial kNN graph (k = 3)
- `models/stgnn.py` (`STGNNDenguePredictor`)
- `training/trainer.py` (`DengueTrainer`): `CombinedDengueLoss`, early stopping, evaluation

All four datasets have a mean above 8 cases/month, so the preprocessor picked its high-scale settings for every run: hidden size 256, 4 graph layers, learning rate 0.0005, dropout 0.15, batch size 8, up to 1000 epochs, patience 100.

### What changed: the split

The webapp's `run_complete_pipeline` splits each region's months 70/15/15 and builds the 4-month input windows inside each part. That causes two problems for this comparison:

1. The test period depends on the data length. With 2021–2025 the test months are the last 9 months; with 2013–2025 they would be the last 24 months. The two models would be scored on different months.
2. Windows cannot cross into the test part, so 9 test months give only 5 test targets per region (9 − 4 − 1 + 1 = 5). The stored webapp test metrics are computed on 25 numbers (5 months × 5 regions).

The script fixes the split by target month instead:

| Part | Target months |
|---|---|
| Train | everything before May 2024 that has 4 months of history |
| Validation | May 2024 – October 2024 (6 months) |
| Test | November 2024 – October 2025 (12 months) |

Each sample uses the 4 previous months to predict the next month (window 4, horizon 1), the same as the webapp. Input windows may reach back before the split boundary because those months are already observed.

November and December 2025 were left out because DINKES has no counts for Sleman in those months or for Gunung Kidul in December 2025. The missing Gunung Kidul months from May to December 2019 were filled by linear interpolation (N13 only).

Each experiment was trained with 10 seeds (0–9). The tables report MAE, RMSE and R² on the original case scale, pooled over all regions and test months.

### Collapsed runs

Before the collapse guard, about a quarter of runs (11 of 40) predicted 0 cases for every region and month. In the final run, the trainer detected this 14 times across the 40 runs and restarted with fresh weights each time. Every run finished with a working model, so all tables below use all 10 runs. Runs that never collapsed give exactly the same result with or without the guard.

## 3. Results

### Main comparison: 2013–2025 against 2021–2025

| | N13 (2013–2025) | N21 (2021–2025) |
|---|---|---|
| MAE (mean ± sd over 10 runs) | 31.7 ± 4.8 | 28.9 ± 5.7 |
| RMSE | 61.5 ± 4.0 | 55.7 ± 6.6 |
| R² | 0.094 ± 0.114 | 0.250 ± 0.184 |
| Ensemble (mean of the 10 runs): MAE / RMSE / R² | 29.6 / 58.9 / 0.173 | 23.8 / 47.0 / 0.473 |
| Best / worst single run, MAE | 24.3 / 39.4 | 22.0 / 38.9 |
| Training time per run (CPU) | 37–78 s | 10–13 s |

Naive baselines on the same test targets:

| Baseline | MAE | RMSE | R² |
|---|---|---|---|
| Persistence (next month = this month) | 28.4 | 61.8 | 0.089 |
| Mean of the last 4 months | 34.6 | 64.1 | 0.021 |

Per-run MAE by seed (0 to 9):

| Seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| N13 | 35.2 | 29.6 | 31.2 | 34.9 | 37.1 | 28.7 | 39.4 | 32.2 | 24.3 | 24.7 |
| N21 | 26.7 | 22.0 | 25.8 | 25.8 | 37.6 | 38.9 | 25.7 | 33.6 | 22.5 | 30.4 |

Statistical tests on the difference:

| Test | Result |
|---|---|
| Per-seed MAE, paired by seed (Wilcoxon) | N21 better in 6 of 10, p = 0.32 |
| Ensemble absolute error, paired by region-month (Wilcoxon) | N21 better in 24 of 36, p = 0.04 |
| Ensemble MAE gap N13 − N21, bootstrap over the 12 test months | 5.8, 95% interval −4.5 to 17.1 |

The seed-to-seed spread is large compared with the gap between the two data versions, so there is a real chance the gap is smaller than the averages suggest. All three tests agree that 2013–2025 is not better.

### Effect of the trainer fixes

| | Before fixes | Best-epoch fix (working runs only) | + collapse guard (all 10 runs) |
|---|---|---|---|
| N13, MAE / R² | 31.6 / −0.043 | 33.5 / 0.048 | 31.7 / 0.094 |
| N21, MAE / R² | 31.0 / −0.059 | 27.1 / 0.259 | 28.9 / 0.250 |
| W3, MAE / R² | 45.2 / 0.189 | 41.6 / 0.385 | 40.9 / 0.390 |
| W5, MAE / R² | 62.1 / −0.137 | 55.3 / 0.202 | 54.3 / 0.189 |

The first two columns leave out collapsed runs; the last column has none to leave out. Restoring the best-epoch weights raised R² in every experiment. The collapse guard replaced the collapsed runs with trained ones. For N13 the two replacement runs were among its best (seeds 8 and 9, MAE 24.3 and 24.7), which narrowed the gap to N21. That is why an intermediate version of this report called the difference significant; with all 10 runs it is not clearly so.

### Per region

| Region | Mean actual cases, test | N13 MAE | N21 MAE | N13 bias | N21 bias |
|---|---|---|---|---|---|
| Gunung Kidul | 98.1 | 50.7 | 60.2 | −38.8 | +13.1 |
| Sleman | 39.2 | 27.9 | 15.8 | +24.4 | +8.4 |
| Kota Yogyakarta | 25.9 | 16.6 | 10.6 | +3.7 | +0.8 |

MAE is the mean over the 10 runs. Bias is the mean of (ensemble prediction − actual) over the 12 test months. N13 has the lower MAE for Gunung Kidul, N21 for Sleman and Kota Yogyakarta. Most of the total error is Gunung Kidul, and most of that comes from one outbreak:

| Month | 2024-11 | 2024-12 | 2025-01 | 2025-02 | 2025-03 | 2025-04 | 2025-05 | 2025-06 | 2025-07 | 2025-08 | 2025-09 | 2025-10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Actual | 62 | 108 | 385 | 175 | 93 | 85 | 61 | 67 | 37 | 34 | 38 | 32 |
| N13 ensemble | 42 | 59 | 75 | 104 | 129 | 92 | 76 | 36 | 28 | 22 | 21 | 28 |
| N21 ensemble | 65 | 102 | 165 | 211 | 212 | 163 | 122 | 98 | 76 | 50 | 40 | 31 |

Both models miss the size of the January 2025 peak and reach their own maximum one to two months late. N13 stays far below the outbreak. N21 comes closer to its scale but then over-predicts from February to August, which is why its Gunung Kidul MAE ends up higher. For Sleman the 2013–2025 model over-predicts the whole season:

| Month | 2024-11 | 2024-12 | 2025-01 | 2025-02 | 2025-03 | 2025-04 | 2025-05 | 2025-06 | 2025-07 | 2025-08 | 2025-09 | 2025-10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Actual | 36 | 51 | 79 | 69 | 32 | 58 | 32 | 41 | 32 | 22 | 14 | 5 |
| N13 ensemble | 42 | 74 | 137 | 140 | 87 | 52 | 52 | 45 | 38 | 31 | 32 | 33 |
| N21 ensemble | 31 | 58 | 96 | 82 | 53 | 42 | 44 | 49 | 41 | 28 | 25 | 23 |

### Adding NDVI (N13V, N21V)

N13V and N21V are N13 and N21 with one extra input: monthly NDVI per regency from Google Earth Engine (`fetch_gee_ndvi_monthly.py`). Everything else is identical, including seeds and test months, so the difference shows the effect of NDVI alone.

The NDVI data:

- Source: MODIS `MODIS/061/MOD13A3`, monthly composite, 1 km, real NDVI scale (×0.0001).
- Area: mean over each regency's FAO GAUL 2015 level-2 boundary (matched as Gunungkidul, Sleman and Kota Yogyakarta), using only pixels with `SummaryQA` 0 or 1 (good or marginal, not cloudy).
- Values: mean 0.70 for Gunung Kidul, 0.67 for Sleman and 0.37 for Kota Yogyakarta. All three are lowest in September and October at the end of the dry season. Wet La Niña years (2016, 2020–2022) are greener and El Niño years (2015, 2019, 2023) are browner.
- Gaps: 10 wet-season months for Kota Yogyakarta had no cloud-free pixel and were filled by linear interpolation (`NDVI_filled = 1`). Some other months rest on very few clear pixels (as few as 3 in Kota Yogyakarta and 5 in Sleman).

Unlike NASA POWER climate, NDVI differs between Gunung Kidul and Kota Yogyakarta, so it gives the graph distinct information for those two nodes.

| | N13 | N13V (+NDVI) | N21 | N21V (+NDVI) |
|---|---|---|---|---|
| MAE (mean ± sd over 10 runs) | 31.7 ± 4.8 | 31.8 ± 3.4 | 28.9 ± 5.7 | 33.7 ± 6.9 |
| RMSE | 61.5 ± 4.0 | 62.4 ± 3.0 | 55.7 ± 6.6 | 57.9 ± 9.6 |
| R² | 0.094 ± 0.114 | 0.070 ± 0.090 | 0.250 ± 0.184 | 0.178 ± 0.274 |
| Ensemble MAE / RMSE / R² | 29.6 / 58.9 / 0.173 | 30.0 / 60.0 / 0.142 | 23.8 / 47.0 / 0.473 | 26.1 / 51.7 / 0.362 |
| Best / worst single run, MAE | 24.3 / 39.4 | 27.5 / 39.5 | 22.0 / 38.9 | 24.9 / 50.6 |

Per-run MAE by seed (0 to 9):

| Seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| N13V | 30.2 | 34.0 | 29.9 | 31.0 | 28.1 | 33.2 | 30.2 | 39.5 | 27.5 | 34.1 |
| N21V | 30.6 | 31.4 | 36.9 | 24.9 | 26.4 | 39.1 | 33.5 | 50.6 | 30.4 | 33.3 |

Statistical tests (same tests as above):

| Comparison | Per-seed MAE (Wilcoxon) | Ensemble error per region-month (Wilcoxon) | Ensemble MAE gap, bootstrap over months |
|---|---|---|---|
| N21 against N21V | NDVI better in 2 of 10, p = 0.11 | NDVI better in 18 of 36, p = 0.61 | NDVI worse by 2.3, 95% interval −1.4 to 5.5 |
| N13 against N13V | NDVI better in 5 of 10, p = 1.00 | NDVI better in 17 of 36, p = 0.57 | NDVI worse by 0.3, 95% interval −1.2 to 1.6 |
| N13V against N21V | N21V better in 4 of 10, p = 0.32 | N21V better in 23 of 36, p = 0.23 | N21V better by 3.9, 95% interval −8.2 to 17.4 |

Per region (MAE averaged over runs; bias of the ensemble):

| Region | N13 MAE / bias | N13V MAE / bias | N21 MAE / bias | N21V MAE / bias |
|---|---|---|---|---|
| Gunung Kidul | 50.7 / −38.8 | 52.4 / −43.6 | 60.2 / +13.1 | 67.6 / +21.7 |
| Sleman | 27.9 / +24.4 | 25.4 / +23.1 | 15.8 / +8.4 | 20.4 / +0.4 |
| Kota Yogyakarta | 16.6 / +3.7 | 17.5 / +4.6 | 10.6 / +0.8 | 13.1 / −3.1 |

What this shows:

- NDVI does not improve 1-month-ahead forecasts in either history length. With 2013–2025 it changes almost nothing. With 2021–2025 it raises the average error and widens the spread between seeds (worst run MAE 50.6 against 38.9), which is what an extra input that the model cannot use reliably does to a model trained on only 36 months per region.
- With NDVI, the 2021–2025 model over-predicts the Gunung Kidul outbreak's decline even more (bias +21.7), forecasting 111–125 cases in June–July 2025 when the actual counts were 37–67.
- Part of NDVI's information is already in the model. Its seasonal cycle follows the month (encoded as sine and cosine), and the urban/rural difference between regions is fixed over time, so latitude and longitude already separate the regencies.
- The 2013 against 2021 conclusion holds with NDVI as well: 2013–2025 is not better.

These runs test a 1-month horizon only. Vegetation responds to rain with a delay, so if NDVI carries early-warning information it should show at 2–3 months ahead, where last month's cases say less. The next section tests this.

### Full grid: data period × NDVI × forecast horizon, against simple forecasts

All four variants (2013–2025 or 2021–2025, with or without NDVI) were trained to forecast 1, 2 and 3 months ahead: the target month stays the same, but the 4 input months end 1, 2 or 3 months before it. Every cell is 10 runs scored on the same 12 test months, so all numbers in this section are directly comparable.

The simple forecasts use only what is known when the forecast is made:

- Last observed month: the case count `horizon` months before the target (at 1 month ahead, "next month = this month").
- Mean of last 4 observed months: the average of the 4 months ending `horizon` months before the target.
- Same month last year: the count 12 months before the target.

Ensemble MAE / R² (mean of the 10 runs' predictions):

| | 1 month ahead | 2 months ahead | 3 months ahead |
|---|---|---|---|
| 2013–2025 | 29.6 / 0.173 | 30.8 / 0.083 | 33.5 / −0.073 |
| 2013–2025 + NDVI | 30.0 / 0.142 | 31.1 / 0.055 | 31.4 / −0.062 |
| 2021–2025 | **23.8 / 0.473** | **28.9 / 0.312** | 28.9 / 0.149 |
| 2021–2025 + NDVI | 26.1 / 0.362 | 31.4 / 0.246 | **26.6 / 0.185** |
| Simple: last observed month | 28.4 / 0.089 | 37.7 / −0.454 | 44.7 / −0.642 |
| Simple: mean of last 4 observed months | 34.6 / 0.021 | 41.7 / −0.179 | 45.7 / −0.241 |
| Simple: same month last year | 57.7 / −0.940 | 57.7 / −0.940 | 57.7 / −0.940 |

Mean over the 10 runs, MAE (± sd) / R²:

| | 1 month ahead | 2 months ahead | 3 months ahead |
|---|---|---|---|
| 2013–2025 | 31.7 ± 4.8 / 0.094 | 33.2 ± 4.9 / 0.021 | 35.4 ± 5.0 / −0.126 |
| 2013–2025 + NDVI | 31.8 ± 3.4 / 0.070 | 37.4 ± 7.3 / −0.100 | 34.7 ± 4.9 / −0.148 |
| 2021–2025 | 28.9 ± 5.7 / 0.250 | 32.7 ± 7.1 / 0.180 | 33.3 ± 6.9 / −0.021 |
| 2021–2025 + NDVI | 33.7 ± 6.9 / 0.178 | 35.0 ± 6.9 / 0.112 | 31.9 ± 7.7 / 0.067 |

Improvement over the best simple forecast (the last observed month, which has the lowest MAE of the three at every horizon). Skill is 1 − ensemble MAE / MAE of the simple forecast; positive means the STGNN is better. In brackets: how many of the 10 single runs beat it.

| | 1 month ahead | 2 months ahead | 3 months ahead |
|---|---|---|---|
| 2013–2025 | −5% (2 of 10) | +18% (8 of 10) | +25% (9 of 10) |
| 2013–2025 + NDVI | −6% (2 of 10) | +18% (6 of 10) | +30% (10 of 10) |
| 2021–2025 | +16% (6 of 10) | +24% (7 of 10) | +35% (9 of 10) |
| 2021–2025 + NDVI | +8% (2 of 10) | +17% (5 of 10) | +40% (8 of 10) |

Statistical tests. Each cell: per-seed MAE (Wilcoxon) / ensemble error per region-month (Wilcoxon) / change in ensemble MAE with a 95% bootstrap interval over the 12 test months. A negative change means the second-named variant is better. Bootstrap intervals here were recomputed for the full grid and can differ by up to 0.2 from those quoted earlier in this report.

| Comparison | 1 month ahead | 2 months ahead | 3 months ahead |
|---|---|---|---|
| 2013 → 2021, without NDVI | 6/10, p = 0.32 / 24/36, p = 0.04 / −5.8 [−17.1, +4.5] | 6/10, p = 1.00 / 20/36, p = 0.54 / −1.9 [−10.8, +5.4] | 7/10, p = 0.32 / 23/36, p = 0.13 / −4.6 [−12.3, +3.1] |
| 2013 → 2021, with NDVI | 4/10, p = 0.32 / 23/36, p = 0.23 / −3.8 [−17.3, +8.3] | 7/10, p = 0.43 / 16/36, p = 0.57 / +0.3 [−4.8, +5.8] | 8/10, p = 0.43 / 21/36, p = 0.11 / −4.8 [−11.7, +2.0] |
| Adding NDVI, 2013–2025 | 5/10, p = 1.00 / 17/36, p = 0.57 / +0.3 [−1.2, +1.6] | 3/10, p = 0.16 / 13/36, p = 0.16 / +0.3 [−1.2, +1.6] | 6/10, p = 0.70 / 23/36, p = 0.08 / −2.1 [−3.5, −0.9] |
| Adding NDVI, 2021–2025 | 2/10, p = 0.11 / 18/36, p = 0.61 / +2.3 [−1.5, +5.7] | 5/10, p = 0.49 / 14/36, p = 0.21 / +2.6 [−1.4, +6.7] | 7/10, p = 0.43 / 21/36, p = 0.12 / −2.2 [−4.0, −0.6] |

(The "x/10" and "x/36" counts are how often the second-named variant had the lower error.)

Ensemble bias (prediction − actual, cases/month) in the two regions where the variants differ most:

| | Gunung Kidul, 1 / 2 / 3 months | Sleman, 1 / 2 / 3 months |
|---|---|---|
| 2013–2025 | −38.8 / −45.3 / −60.0 | +24.4 / +22.3 / +21.4 |
| 2013–2025 + NDVI | −43.6 / −46.3 / −58.3 | +23.1 / +19.6 / +14.8 |
| 2021–2025 | +13.1 / +0.3 / −22.4 | +8.4 / +17.3 / +15.5 |
| 2021–2025 + NDVI | +21.7 / −11.7 / −29.3 | +0.4 / +33.5 / +17.0 |

Gunung Kidul ensemble forecasts at 3 months ahead (2021–2025):

| Month | 2024-11 | 2024-12 | 2025-01 | 2025-02 | 2025-03 | 2025-04 | 2025-05 | 2025-06 | 2025-07 | 2025-08 | 2025-09 | 2025-10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Actual | 62 | 108 | 385 | 175 | 93 | 85 | 61 | 67 | 37 | 34 | 38 | 32 |
| No NDVI | 49 | 50 | 63 | 91 | 107 | 106 | 103 | 99 | 84 | 65 | 52 | 39 |
| NDVI | 46 | 49 | 66 | 92 | 99 | 94 | 88 | 86 | 70 | 55 | 43 | 37 |

What the grid shows:

1. Data period. 2021–2025 is at least as good as 2013–2025 in all six comparisons (three horizons, with and without NDVI): better in five and tied in one (2 months ahead with NDVI, +0.3). Its R² is higher in every cell, and at 3 months ahead only the 2021–2025 variants keep a positive ensemble R². No single comparison is significant at the 5% level on the seed or bootstrap tests, but the direction never reverses. The 2013–2025 model's under-prediction of Gunung Kidul grows with the horizon (−39 at 1 month to −60 at 3 months), which fits the explanation in section 4: further ahead, the model leans more on typical levels, and its typical levels come from older years.
2. NDVI. It does not help at 1 or 2 months ahead for either data period. At 3 months ahead it lowers the ensemble MAE by about 2 cases/month for both periods (−2.1 and −2.2), and in both cases the bootstrap interval excludes zero. The Wilcoxon tests do not reach significance (p = 0.08 to 0.70). Seeing the same 3-month gain with two different training periods makes the earlier single-period result more credible, but the gain is small.
3. Simple forecasts. At 1 month ahead, only the 2021–2025 variants beat "next month = this month", and only the version without NDVI does so clearly (+16%, 6 of 10 runs). At 2 and 3 months ahead every STGNN variant beats every simple forecast, by 17% to 40%, while all three simple forecasts have negative R² (worse than predicting the average). The model's value over simple methods is in its lead time.
4. Best configuration per horizon: 2021–2025 without NDVI at 1 and 2 months ahead (ensemble MAE 23.8 and 28.9), 2021–2025 with NDVI at 3 months ahead (26.6, 40% better than the best simple forecast).
5. No variant predicts the January 2025 Gunung Kidul outbreak in advance. At 3 months ahead the forecasts peak at about 100 cases in March and April, two to three months late and far below the 385 actual.

### Reference: the webapp data (W3, W5)

| | W3 (webapp CSV, 3 regions) | W5 (webapp CSV, 5 regions) |
|---|---|---|
| MAE (10 runs) | 40.9 ± 3.9 | 54.3 ± 5.1 |
| RMSE | 53.7 ± 3.5 | 81.6 ± 7.4 |
| R² | 0.390 ± 0.078 | 0.189 ± 0.155 |
| Ensemble MAE / R² | 34.5 / 0.576 | 51.0 / 0.286 |
| Persistence baseline MAE / R² | 29.8 / 0.656 | 34.1 / 0.631 |

On the webapp data, persistence still beats the STGNN. As explained in section 1, these numbers cannot be ranked against N13 and N21.

## 4. Why the extra years do not help

The bias table points to one cause: the long-history model pulls each region toward its average level over 2013–2025, and those levels have shifted.

| Region | 2013–2020 yearly cases | 2021–2025 yearly cases |
|---|---|---|
| Gunung Kidul | 124–1180 (6 of 8 years below 500) | 171–1833 |
| Sleman | 143–880 (6 of 8 years above 500) | 146–675 |
| Kota Yogyakarta | 113–1705 | 81–282 |

- Sleman and Kota Yogyakarta had more cases in 2013–2020 than in 2021–2025. The N13 model over-predicts both (bias +24.4 and +3.7). In January and February 2025 it predicted about twice the actual Sleman cases.
- Gunung Kidul had 1833 cases in 2024, more than in any year from 2013 to 2020. The N13 model under-predicts its 2024–2025 outbreak (bias −38.8). The N21 model, trained only on the recent period that includes the 2024 rise, scales up much more, and overshoots after the peak.
- The model sees only the last 4 months plus month sine and cosine. It has no input that tells it which period it is in, so it cannot learn that the levels changed. More old rows add more examples of patterns that no longer hold.

This data cannot show why the levels changed. Possible reasons include vector control programmes (Kota Yogyakarta had large Wolbachia releases from 2016) and changes in reporting, but those are hypotheses.

Two other limits apply to both models:

- The test period contains one extreme month (Gunung Kidul, January 2025, 385 cases) that neither model predicts, and it dominates MAE and RMSE across 36 test values.
- NASA POWER returns the same climate values for Gunung Kidul and Kota Yogyakarta, because both points (longitude 110.56 and 110.36) fall in the same POWER grid cell (about 0.5° × 0.625°, centred near −8.0, 110.625). Two of the three graph nodes get the same climate features.

## 5. Retraining the webapp model with the fixed trainer

The webapp model was retrained with the fixed trainer through the webapp's own `TrainingService.train_model` (the same code as Admin > Training > Train model), on the same data as V.2.0 (`training_data_2021_2025.csv`). The webapp's own 70/15/15 split was used, so the test set is the 25 values described in section 2.

| Model | Training data | Test MAE | RMSE | R² | Status |
|---|---|---|---|---|---|
| STGNN_V.1.2_090426 | 2021–2024 | 28.5 | 46.4 | 0.473 | inactive |
| STGNN_V.2.0_210426 | 2021–2025 | 50.5 | 82.4 | 0.034 | active |
| STGNN_V.2.2_021226 | 2021–2025, fixed trainer | 60.9 | 78.5 | −6.022 | inactive |

The first V.2.2 attempt collapsed; the collapse guard detected it at epoch 10 and restarted with fresh weights. The restarted run stopped at epoch 117, and the weights restored are from its epoch 17, the best validation epoch (validation MAE 43.3, R² 0.63). An earlier retraining, V.2.1, was made before the collapse guard existed and has been deleted.

V.2.2 scores worse than V.2.0 on the webapp test. The webapp's validation months are early 2025, during the outbreak, and its test months are the quieter end of 2025. Picking the epoch that fits the outbreak months best made V.2.2 over-predict the test months: its mean prediction is 114 cases, while the test months average about 68 and peak at 130. With only 25 test values and little variance among them, R² drops to −6.0. These stored metrics are too noisy to choose between models, and the fixed 12-month evaluation in this report is a better basis. On that evaluation, the trainer fixes raised R² on the webapp's own data from −0.14 to 0.19 (W5). V.2.0 is still the active model.

## 6. Problems found in the shared training code

1. Fixed: early stopping did not restore the best model. `training/trainer.py` saved `model.state_dict().copy()`, a shallow copy whose tensors are the live parameters, so the "best" state loaded at the end was the final-epoch state, up to 100 epochs after the best validation loss. It now uses `copy.deepcopy(model.state_dict())`. This affected every model trained with this trainer, including webapp models V.1.2 and V.2.0 and the weekly pipeline.
2. Fixed: wrong horizon for monthly data when the root config is used. `create_data_loaders` used `FORECAST_HORIZON` for monthly data. The root `config/config.py` sets it to 4 (meant as 4 weeks), so root-level scripts such as `main.py` trained monthly models to predict 4 months ahead. The webapp was not affected: when the webapp trains, `from config.config import Config` loads `webapp_restructured/config/config.py`, which sets `FORECAST_HORIZON = 1`. The trainer now uses `FORECAST_HORIZON_MONTHLY` (default 1) for monthly data and `FORECAST_HORIZON` only for weekly data, so the webapp still trains with horizon 1.
3. Fixed: monthly detection depended on the length of the data. `create_data_loaders` treated a series as monthly only when there were at most 60 rows per region, so a 2013–2025 monthly file (154–156 rows per region) would have been trained with the weekly window of 8 and the weekly horizon. `DengueDataPreprocessor.preprocess_data` now reads the frequency from the input columns (`Week` with non-zero values means weekly, otherwise `Month` means monthly) and stores it as `metadata['data_frequency']`; the trainer uses that and falls back to the old row-count rule only when the field is missing. Tested: DINKES 2013–2025 (154 rows per region) and the webapp 2021–2025 file (60 rows) are detected as monthly (window 4, horizon 1), and `data/fix2.csv` (208 rows) as weekly (window 8, horizon 4).
4. Fixed: training runs could collapse to predicting zero. The count head of `STGNNDenguePredictor` ends in a ReLU. In about a quarter of runs, the first training steps pushed its input negative for every sample, the ReLU then output 0 with zero gradient, and the model predicted 0 cases for the rest of training. The webapp registered such models without a warning. `DengueTrainer.train` now restarts with fresh weights when every validation prediction is exactly 0 for 10 epochs in a row (`COLLAPSE_PATIENCE`), up to 5 times (`MAX_COLLAPSE_RESTARTS`), and raises an error if it still collapses; the webapp's `train_model` catches that error and records the training as failed. The model architecture was not changed, so saved models load and predict as before.
5. Not fixed: the webapp's test set is very small (25 values for 2021–2025 data, see section 2), so the stored MAE and R² change a lot from one training run to the next.

## 7. Suggested next steps

- Keep training on 2021–2025, or add a feature that tells the model which period a month belongs to (for example the year, or the region's case level over the previous 12 months) before adding older years again.
- Confirm the 3-month NDVI result with rolling-origin evaluation before deciding whether to keep NDVI as an input. NDVI does not help at 1 or 2 months ahead; at 3 months ahead it gives a small gain (about 2 cases/month) for both data periods, but only the bootstrap test supports it.
- Consider offering 2–3-month forecasts in the webapp. That is where the STGNN clearly beats simple forecasts; at 1 month ahead it only ties "next month = this month".
- Replace the NEO NDVI in the webapp with the Earth Engine values if NDVI is kept. The NEO values are stored on the wrong scale (raw 0–254 image values × 0.0001, so about 0.02 instead of 0.4–0.8).
- Report the persistence baseline next to the model metrics in the webapp, and evaluate on a fixed test period instead of the 70/15/15 split.
- Use rolling-origin evaluation (several test windows) so one outbreak month does not decide the result. With the current single 12-month window, the 2013–2025 against 2021–2025 gap is not clearly significant.
- Decide which case source (DINKES or SKDR) the webapp should use. The two disagree by a factor of 2–4 for Sleman.

## Files

| File | Content |
|---|---|
| `fetch_nasa_power_monthly.py` | downloads NASA POWER monthly climate data for the regions in the DINKES Excel file |
| `dinkes_nasa_power_monthly_2013_2025.csv` | DINKES cases merged with NASA POWER climate |
| `fetch_gee_ndvi_monthly.py` | downloads monthly MODIS NDVI per regency from Google Earth Engine |
| `gee_ndvi_monthly_2013_2025.csv` | NDVI per regency and month, with clear-pixel count and gap-filled flag |
| `dinkes_nasa_power_ndvi_monthly_2013_2025.csv` | DINKES cases + NASA POWER climate + NDVI |
| `compare_stgnn_history_length.py` | the experiment in this report |
| `results_history_length.json` | per-seed metrics, per-region MAE and test predictions, final run (N13, N21, W3, W5) |
| `results_ndvi.json` | the same for the NDVI runs (N13V, N21V) |
| `results_horizon2.json`, `results_horizon3.json` | N21 and N21V at 2 and 3 months ahead |
| `results_horizon2_n13.json`, `results_horizon3_n13.json` | N13 and N13V at 2 and 3 months ahead |
| `results_history_length_before_fix.json` | the same, from the first run before the trainer fixes |

To reproduce (about 15 minutes on CPU), run this from the repository root:

```bash
dengue_env/bin/python dinkes_2013_2025/compare_stgnn_history_length.py --seeds 10
dengue_env/bin/python dinkes_2013_2025/compare_stgnn_history_length.py --experiments N13V,N21V --seeds 10 --out dinkes_2013_2025/results_ndvi.json
dengue_env/bin/python dinkes_2013_2025/compare_stgnn_history_length.py --experiments N21,N21V --seeds 10 --horizon 2 --out dinkes_2013_2025/results_horizon2.json
dengue_env/bin/python dinkes_2013_2025/compare_stgnn_history_length.py --experiments N21,N21V --seeds 10 --horizon 3 --out dinkes_2013_2025/results_horizon3.json
dengue_env/bin/python dinkes_2013_2025/compare_stgnn_history_length.py --experiments N13,N13V --seeds 10 --horizon 2 --out dinkes_2013_2025/results_horizon2_n13.json
dengue_env/bin/python dinkes_2013_2025/compare_stgnn_history_length.py --experiments N13,N13V --seeds 10 --horizon 3 --out dinkes_2013_2025/results_horizon3_n13.json
```

To download the NDVI again (needs an Earth Engine project; the conda environment `explain-dengue` has the libraries):

```bash
python dinkes_2013_2025/fetch_gee_ndvi_monthly.py --project explain-dengue-516521
```
