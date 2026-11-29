# XTRRAGE re-run, 2026-11-29 (local date 2026-11-28)

Every number below was measured on this desktop in one session. Before and after come from the
same run, on the same series and windows.

* **Hardware:** XTRRAGE, AMD Ryzen 7 9800X3D (8 cores / 16 threads), 31 GB RAM, Windows 11 Home, mains power. CPU only (all workers, `n_jobs=-1`).
* **Code:** commit `c416970` (main). Python 3.11.9, statsforecast 2.1.1, LightGBM 4.7.0, Prophet 1.5.0.
* **Command:** [`run.sh`](run.sh) (`$SCRATCH` = a results directory outside the repo):
  `python -m ts_forecasting.benchmark` for M4-Monthly seed 42 (10 methods + `lgbm_global`),
  M4-Monthly seed 7 (10 methods) and electricity-daily (10 methods), then `lgbm_cal1` on
  electricity in a separate results dir (so it stays out of the Friedman/Nemenyi ranks),
  then `python -m ts_forecasting.report` for each. The seed-42 vs seed-7 comparison uses the
  logic of `scripts/compare_samples.py` applied to the two fresh leaderboards ([sample_comparison.csv](sample_comparison.csv)).
* Wall time: M4 seed 42, 7 min; M4 seed 7, 6.5 min; electricity, 14 min; `lgbm_cal1`, 36 s.
* Ollama is not used by this project.

## Results

| Metric | Original (machine) | XTRRAGE before | XTRRAGE after |
|---|---|---|---|
| a. Seed 7 vs seed 42 MASE ranking, Spearman (10 methods) | 0.92, p = 2e-4 (laptop) | - | **0.915, p = 2e-4** |
| a. Best / last method on seed 7 | Comb / Prophet (laptop) | - | **Comb (0.959) / Prophet (1.454)** |
| a. Seed 7: AutoETS minus Comb mean rank vs Nemenyi CD | 4.57 − 3.83 = 0.73 > 0.61 (laptop) | - | **4.564 − 3.834 = 0.73 > CD 0.606** |
| b. Electricity: LightGBM MASE vs seasonal naive | −3.0%, −0.031 (CI −0.048 to −0.013), 64% wins, Holm p = 1e-6 (laptop; reused on 11-27) | seasonal naive 1.010 | **LightGBM 0.980: −3.0%, −0.031 (CI −0.048 to −0.013), 64.0% wins, Holm p = 1.0e-6** |
| c. M4 500×3 LightGBM intervals, MSIS (95%) | 22.40 → 10.97 (laptop) | pooled (`lgbm_global`) **22.40** | adaptive (`lgbm`) **10.97** (−51%) |
| c. 95% coverage | 94.9% → 94.7% (laptop) | 94.9% | 94.7% |
| c. MSIS (80%) | 9.51 → 5.95 (laptop) | 9.51 | 5.95 |
| d. Electricity calibration origins, 95% coverage | 90.0% → 94.0% (laptop) | K = 1: **90.0%** | K = 26: **94.0%** |
| d. 80% coverage | 76.0% → 80.5% (laptop) | 76.0% | 80.5% |
| d. MSIS (95%) | 11.64 → 10.87 (laptop) | **11.64** | **10.87** (−6.6%) |

Notes:

* **04b was not re-run on 2026-11-27:** the 2026-11-27 leaderboard commit (`45a0896`) reused the
  laptop scores for the ten existing models and only ran Chronos-2 and tuned LightGBM on this PC.
  So the full electricity benchmark was run here.
* Accuracy reproduces almost exactly. The deterministic models (naive, seasonal naive, Naive2,
  ETS, Theta, SARIMA, LightGBM) match the laptop to 3 decimals. AutoARIMA differs in the 3rd
  decimal (electricity 1.014 vs 1.016; M4 seed 7 0.988 vs 0.987), and so does Comb, which
  contains it (electricity 0.989 vs 0.990). Prophet's interval coverage varies by ±0.1 pt
  because its intervals are sampled.
* Electricity: Friedman p = 1.5e-80, Nemenyi CD 0.732. Comb (mean rank 4.20) and LightGBM
  (4.51) are tied at the top, as on the laptop. Comb vs seasonal naive: −0.021, Holm p = 4e-4.
* Runtime is lower than on the laptop, because the machine is faster: electricity LightGBM
  41 ms/series (laptop 74), Comb 720 ms (laptop 2,267).

Files: `m4-monthly-seed42/`, `m4-monthly-seed7/`, `electricity-daily-seed42/` (report.md,
leaderboard.csv, significance.csv), `m4-monthly-seed42/leaderboard_with_ablation.csv`
(includes `lgbm_global`), `electricity_lgbm_cal1_leaderboard.csv`, `sample_comparison.csv`.
