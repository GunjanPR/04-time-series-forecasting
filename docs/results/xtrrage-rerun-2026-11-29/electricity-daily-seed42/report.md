# Benchmark report: electricity-daily

342 series, horizon 14, 3 rolling-origin windows (1026 series-windows per model), seed 42. Baseline: seasonal naive. Lower is better for every error metric.

## Leaderboard

| model                   |   mase |   rel_mase |   owa |   smape |     rmse |   coverage_80 |   msis_80 |   coverage_95 |   msis_95 |   ms_per_series |        n |
|:------------------------|-------:|-----------:|------:|--------:|---------:|--------------:|----------:|--------------:|----------:|----------------:|---------:|
| LightGBM (global model) |  0.980 |      0.970 | 0.923 |   8.048 | 1327.564 |         0.805 |     5.681 |         0.940 |    10.867 |          40.607 | 1026.000 |
| Comb (ETS+ARIMA+Theta)  |  0.989 |      0.979 | 0.933 |   8.158 | 1273.153 |         0.885 |     6.102 |         0.949 |    10.928 |         720.361 | 1026.000 |
| AutoETS                 |  1.000 |      0.989 | 0.946 |   8.289 | 1287.762 |         0.892 |     6.196 |         0.955 |    10.985 |          63.403 | 1026.000 |
| SARIMA airline          |  1.010 |      1.000 | 0.966 |   8.552 | 1284.506 |         0.900 |     6.447 |         0.958 |    11.263 |          25.064 | 1026.000 |
| Seasonal naive          |  1.010 |      1.000 | 0.950 |   8.280 | 1424.707 |         0.895 |     6.482 |         0.956 |    11.147 |           0.243 | 1026.000 |
| AutoARIMA               |  1.014 |      1.004 | 0.954 |   8.304 | 1348.991 |         0.852 |     5.988 |         0.934 |    11.155 |         605.071 | 1026.000 |
| AutoTheta               |  1.024 |      1.013 | 0.968 |   8.481 | 1277.982 |         0.877 |     6.455 |         0.944 |    11.459 |          51.886 | 1026.000 |
| Naive2 (M4)             |  1.055 |      1.045 | 1.000 |   8.776 | 1312.173 |         0.947 |     8.290 |         0.979 |    13.115 |           0.576 | 1026.000 |
| Naive                   |  1.260 |      1.247 | 1.198 |  10.559 | 1435.218 |         0.955 |     9.861 |         0.983 |    15.336 |           0.203 | 1026.000 |
| Prophet                 |  1.282 |      1.269 | 1.274 |  11.704 | 1444.291 |         0.706 |     6.605 |         0.864 |    12.239 |          21.550 | 1026.000 |

`owa` = M4 Overall Weighted Average vs Naive2; `msis_95` = M4 mean scaled interval score.

## Significance vs seasonal naive

| model                   |   mase_diff |   mase_diff_ci_low |   mase_diff_ci_high |   win_rate_pct |   wilcoxon_p |   wilcoxon_p_holm |   dm_better_pct |   dm_worse_pct |   dm_series |   mean_rank |
|:------------------------|------------:|-------------------:|--------------------:|---------------:|-------------:|------------------:|----------------:|---------------:|------------:|------------:|
| AutoARIMA               |    0.00384  |            -0.0148 |             0.0248  |           57.9 |     0.214    |          0.385    |           10.2  |          12.6  |         342 |        5.18 |
| Comb (ETS+ARIMA+Theta)  |   -0.0212   |            -0.0377 |            -0.00353 |           62.6 |     7.18e-05 |          0.000431 |           11.7  |           6.43 |         342 |        4.2  |
| AutoETS                 |   -0.0107   |            -0.0281 |             0.00763 |           58.5 |     0.01     |          0.0501   |           12    |           6.73 |         342 |        4.8  |
| LightGBM (global model) |   -0.0307   |            -0.0476 |            -0.013   |           64   |     1.5e-07  |          1.05e-06 |           11.1  |           6.43 |         342 |        4.51 |
| Naive                   |    0.249    |             0.189  |             0.323   |           36   |     1.42e-13 |          1.14e-12 |            5.26 |          28.7  |         342 |        7.16 |
| Naive2 (M4)             |    0.045    |             0.0143 |             0.079   |           44.7 |     0.0298   |          0.119    |            9.06 |          14.3  |         342 |        6.15 |
| Prophet                 |    0.271    |             0.213  |             0.336   |           30.4 |     2.36e-17 |          2.12e-16 |            4.39 |          34.2  |         342 |        7.4  |
| SARIMA airline          |   -9.61e-05 |            -0.0199 |             0.0213  |           55   |     0.193    |          0.385    |            9.65 |           9.36 |         342 |        5.13 |
| AutoTheta               |    0.0131   |            -0.0128 |             0.0411  |           59.1 |     0.0367   |          0.119    |           12.3  |           8.48 |         342 |        4.79 |

Friedman test across all models: p = 1.5e-80. Nemenyi critical difference at 5%: 0.732 mean ranks.

`mase_diff` = mean per-series MASE difference (model - baseline) with a 95% series bootstrap CI; `win_rate_pct` = share of series where the model's MASE is lower; `dm_better_pct` / `dm_worse_pct` = share of series where a Diebold-Mariano test (absolute scaled error, HAC variance, HLN correction) finds the model significantly better / worse at 5%.

![mase_vs_baseline.png](mase_vs_baseline.png)
![ranks.png](ranks.png)
![coverage.png](coverage.png)
![accuracy_vs_cost.png](accuracy_vs_cost.png)
![mase_by_step.png](mase_by_step.png)
