# Resume bullets: Time Series Forecasting Benchmark

Every number below is measured, and the source file is named next to it. Pick 2-3 bullets
per resume. The `Resumes/` folder has not been edited.

**Project line:** Time Series Forecasting Benchmark | Python, statsforecast, statsmodels,
Prophet, LightGBM, SciPy, Streamlit, Docker, GitHub Actions |
github.com/GunjanPR/04-time-series-forecasting

## Final bullets (XYZ format)

Written as "accomplished X, as measured by Y, by doing Z", strongest first. Every number was
measured on one desktop, XTRRAGE (AMD Ryzen 7 9800X3D, RTX 5070 Ti 16 GB), with each before and
after run on that same machine (re-runs of 2026-11-27 and 2026-11-29). Older laptop numbers in the
detailed bullets below are kept for history only.

- Beat the official M4 benchmark (Naive2) by **8.5% (OWA 0.915)** and seasonal naive by **26-28% MASE** across 1,500 rolling-origin series-windows, by building an ETS + ARIMA + Theta combination and testing it against 9 other methods with Diebold-Mariano, Holm-corrected Wilcoxon (p = 3e-51) and Friedman-Nemenyi tests.
- Cut the LightGBM prediction-interval score **(MSIS) by 51% (22.4 → 11.0) at unchanged 95% coverage**, by making split-conformal intervals scale with each series' volatility.
- Showed the best method depends on the domain (**a global LightGBM was best on 342 electricity clients at −3.0% MASE vs seasonal naive, Holm p = 1e-6**, while 3 statistical models did not beat the baseline), by extending the benchmark to a second dataset and replicating the M4 ranking on an independent sample (Spearman 0.915).
- Measured the gap to a foundation model (**zero-shot Chronos-2 at OWA 0.897 vs 0.915 on M4, 0.868 vs 0.920 on electricity**), by adding it and a nested-tuned LightGBM to the benchmark and reporting the pretraining-overlap caveat alongside.

## Detailed bullets and sources

1. Built an ETS + ARIMA + Theta combination that beat the official M4 benchmark (Naive2) by
   8.5% (OWA 0.915) and seasonal naive by 26-28% MASE, best of the 10 classical and
   machine-learning methods on two independent samples of 500 M4-Monthly series (1,500
   rolling-origin series-windows each, h = 18). The gain was confirmed with per-series
   Diebold-Mariano tests, Holm-corrected Wilcoxon tests (p = 3e-51) and Friedman-Nemenyi
   rank tests. *(docs/results/m4-monthly/report.md, docs/results/m4-monthly-seed7/report.md)*

2. Re-ran the whole benchmark on a second, independent sample to test the conclusions:
   the 10-method ranking replicated (Spearman 0.92) and Prophet was last on both samples
   (10-13% worse than seasonal naive, 61% coverage of 95% intervals), but AutoETS's
   statistical tie with the best method did not (Nemenyi mean-rank gap 0.73 > CD 0.61). It
   stays within 4-5% of the best MASE at 5-7% of the compute (150 ms vs 2.9 s per series on
   one laptop core, 119 ms vs 1.6 s on a Ryzen 7 9800X3D core).
   *(README, "Robustness"; docs/results/m4-monthly-seed7/sample_comparison.csv)*

1b. Added a zero-shot foundation model (Chronos-2) and a nested-tuned LightGBM to the
   benchmark. Chronos-2 had the lowest error on both datasets (M4 OWA 0.897 vs 0.915 for the
   best classical method; electricity 0.868 vs 0.920), with a stated caveat that its
   pretraining may overlap these datasets. Per-window tuning did not improve LightGBM
   (±0.01 MASE). *(README, "Foundation model and tuned LightGBM")*

3. Cut the LightGBM prediction-interval score (MSIS) by 51% (22.4 → 11.0) at unchanged 95%
   coverage across 1,500 series-windows, by making split-conformal intervals scale with
   each series' volatility. *(README, "Optimization")*

4. Tested whether the conclusions transfer to a second domain (342 electricity clients,
   daily, 1,026 series-windows). The ranking flipped: a global LightGBM was most accurate
   (−3.0% MASE vs seasonal naive, Holm p = 1e-6), while three of the statistical models
   were no better than the baseline. *(docs/results/electricity-daily/report.md)*

5. Fixed under-covering LightGBM prediction intervals on daily load data (95% intervals
   covered 90.0%) by calibrating split-conformal errors over a year of forecast origins
   instead of the last 14 days: coverage 90.0% → 94.0%, MSIS −6.6% (11.64 → 10.87), the
   best interval score of 10 methods, with point forecasts and runtime unchanged.
   *(README, "Optimization 2")*

6. Built the benchmark as reusable infrastructure: 10 forecasters behind one interface,
   resumable runs, MSIS and OWA metrics, a "where baselines win" analysis by STL
   trend/seasonal strength, a Streamlit dashboard, Docker, and CI that runs a real
   M4 smoke benchmark on every push (65 tests, coverage floor).

**Short version (one line):** Benchmarked 10 forecasting methods on 2 public datasets with
rolling-origin CV and significance tests. The best method changed with the data (a
statistical combination −26 to −28% MASE on M4, a global LightGBM best on electricity load), and
Prophet came last on both.
