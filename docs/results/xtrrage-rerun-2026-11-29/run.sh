set -x
cd "/c/Users/gunja/Desktop/Express/Live Projects/04-time-series-forecasting"
PY=.venv/Scripts/python.exe
R=$SCRATCH/results
M10=snaive,naive,naive2,ets,arima,theta,comb,sarima,prophet,lgbm
date
RESULTS_DIR=$R RANDOM_SEED=42 $PY -m ts_forecasting.benchmark --dataset m4-monthly --models $M10,lgbm_global
date
RESULTS_DIR=$R RANDOM_SEED=7 $PY -m ts_forecasting.benchmark --dataset m4-monthly --models $M10
date
RESULTS_DIR=$R RANDOM_SEED=42 $PY -m ts_forecasting.benchmark --dataset electricity-daily --models $M10
date
RESULTS_DIR=$SCRATCH/ablation RANDOM_SEED=42 $PY -m ts_forecasting.benchmark --dataset electricity-daily --models lgbm_cal1
date
for d in m4-monthly electricity-daily; do RESULTS_DIR=$R RANDOM_SEED=42 $PY -m ts_forecasting.report --dataset $d --publish $SCRATCH/pub/$d-seed42; done
RESULTS_DIR=$R RANDOM_SEED=7 $PY -m ts_forecasting.report --dataset m4-monthly --publish $SCRATCH/pub/m4-monthly-seed7
date
echo DONE
