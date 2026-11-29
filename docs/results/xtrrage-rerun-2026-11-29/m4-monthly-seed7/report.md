# Benchmark report: m4-monthly

500 series, horizon 18, 3 rolling-origin windows (1500 series-windows per model), seed 7. Baseline: seasonal naive. Lower is better for every error metric.

## Leaderboard

| model                   |   mase |   rel_mase |   owa |   smape |    rmse |   coverage_80 |   msis_80 |   coverage_95 |   msis_95 |   ms_per_series |        n |
|:------------------------|-------:|-----------:|------:|--------:|--------:|--------------:|----------:|--------------:|----------:|----------------:|---------:|
| Comb (ETS+ARIMA+Theta)  |  0.959 |      0.743 | 0.904 |  10.618 | 607.090 |         0.797 |     5.041 |         0.920 |     9.099 |         213.384 | 1500.000 |
| AutoARIMA               |  0.988 |      0.765 | 0.935 |  11.022 | 631.938 |         0.777 |     5.279 |         0.906 |     9.805 |         174.565 | 1500.000 |
| SARIMA airline          |  0.992 |      0.769 | 0.961 |  11.581 | 643.950 |         0.786 |     5.309 |         0.912 |     9.686 |          13.580 | 1500.000 |
| AutoETS                 |  1.006 |      0.779 | 0.950 |  11.182 | 646.453 |         0.785 |     5.411 |         0.908 |     9.865 |          23.548 | 1500.000 |
| AutoTheta               |  1.019 |      0.790 | 0.952 |  11.074 | 627.027 |         0.733 |     5.533 |         0.866 |    10.677 |          15.271 | 1500.000 |
| Naive2 (M4)             |  1.091 |      0.846 | 1.000 |  11.424 | 655.403 |         0.804 |     6.504 |         0.915 |    11.397 |           0.562 | 1500.000 |
| LightGBM (global model) |  1.107 |      0.858 | 0.999 |  11.242 | 652.600 |         0.803 |     5.943 |         0.952 |    10.865 |           7.875 | 1500.000 |
| Naive                   |  1.280 |      0.992 | 1.128 |  12.384 | 727.462 |         0.842 |     7.740 |         0.933 |    13.104 |           0.184 | 1500.000 |
| Seasonal naive          |  1.290 |      1.000 | 1.187 |  13.603 | 788.985 |         0.795 |     6.703 |         0.922 |    11.453 |           0.183 | 1500.000 |
| Prophet                 |  1.454 |      1.127 | 1.383 |  16.388 | 849.791 |         0.441 |     9.146 |         0.612 |    22.338 |          14.587 | 1500.000 |

`owa` = M4 Overall Weighted Average vs Naive2; `msis_95` = M4 mean scaled interval score.

## Significance vs seasonal naive

| model                   |   mase_diff |   mase_diff_ci_low |   mase_diff_ci_high |   win_rate_pct |   wilcoxon_p |   wilcoxon_p_holm |   dm_better_pct |   dm_worse_pct |   dm_series |   mean_rank |
|:------------------------|------------:|-------------------:|--------------------:|---------------:|-------------:|------------------:|----------------:|---------------:|------------:|------------:|
| AutoARIMA               |     -0.303  |            -0.344  |             -0.261  |           77.8 |     4.41e-43 |          2.65e-42 |            41.8 |            3.4 |         500 |        4.77 |
| Comb (ETS+ARIMA+Theta)  |     -0.331  |            -0.37   |             -0.293  |           82.2 |     8.12e-56 |          7.3e-55  |            45.8 |            2.4 |         500 |        3.83 |
| AutoETS                 |     -0.285  |            -0.324  |             -0.245  |           78.4 |     1.06e-46 |          8.44e-46 |            44.2 |            2.8 |         500 |        4.56 |
| LightGBM (global model) |     -0.183  |            -0.208  |             -0.157  |           79.8 |     2.36e-45 |          1.65e-44 |            44   |            4.2 |         500 |        5.59 |
| Naive                   |     -0.0108 |            -0.0805 |              0.0618 |           66.2 |     2.47e-09 |          4.94e-09 |            35.6 |           13   |         500 |        6.08 |
| Naive2 (M4)             |     -0.199  |            -0.237  |             -0.16   |           73.2 |     3.96e-31 |          1.19e-30 |            42.4 |            5.4 |         500 |        5.55 |
| Prophet                 |      0.163  |             0.11   |              0.222  |           39.8 |     4.14e-08 |          4.14e-08 |            17.4 |           27.8 |         500 |        7.69 |
| SARIMA airline          |     -0.299  |            -0.34   |             -0.259  |           77.2 |     8.52e-43 |          4.26e-42 |            41.6 |            4   |         500 |        4.68 |
| AutoTheta               |     -0.271  |            -0.313  |             -0.23   |           77.8 |     6.31e-40 |          2.52e-39 |            43.8 |            4.4 |         500 |        4.71 |

Friedman test across all models: p = 2.2e-167. Nemenyi critical difference at 5%: 0.606 mean ranks.

`mase_diff` = mean per-series MASE difference (model - baseline) with a 95% series bootstrap CI; `win_rate_pct` = share of series where the model's MASE is lower; `dm_better_pct` / `dm_worse_pct` = share of series where a Diebold-Mariano test (absolute scaled error, HAC variance, HLN correction) finds the model significantly better / worse at 5%.

![mase_vs_baseline.png](mase_vs_baseline.png)
![ranks.png](ranks.png)
![coverage.png](coverage.png)
![accuracy_vs_cost.png](accuracy_vs_cost.png)
![mase_by_step.png](mase_by_step.png)
