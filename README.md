# Day-Ahead Energy Consumption Forecasting (Dayton, Ohio)

Capstone project for the Data Science & AI program. We forecast the hourly electricity
consumption of the Dayton region one day ahead and compare a classical statistical
model, a machine learning model and a deep learning model against simple baselines.

## Research question

> How do classical statistical (SARIMA), machine learning (LightGBM) and deep learning (LSTM)
> models compare in forecasting the next day's hourly electricity consumption?

Sub-questions:
1. How does the error grow as the forecast moves further into the day (1 to 24 hours ahead)?
2. Which information drives the forecast most (hour, day of week, holidays, past consumption)?
3. How much do the models gain over a naive "same hour yesterday" forecast?

## Data

`data/DAYTON_hourly.csv`: hourly consumption in megawatts (MW) for the Dayton region,
1 October 2004 to 3 August 2018 (121,275 rows), from the PJM Hourly Energy Consumption
dataset on Kaggle.

Preprocessing (`src/preprocess.py`):
- the rows are sorted by time (the raw file is not in order),
- 4 hours that appear twice (autumn daylight-saving change) are averaged,
- 25 missing hours (spring daylight-saving change) are filled by linear interpolation,
- result: a continuous hourly series of 121,296 values.

## Forecasting task and evaluation

Every day at midnight we forecast the 24 hours of the next day, using only data up to
23:00 of the previous day (no data leakage). The data is split by time, never shuffled:

| Part | Period | Used for |
|---|---|---|
| Train | Oct 2004 - Dec 2015 | fitting the models |
| Validation | 2016 | choosing hyperparameters, early stopping |
| Test | Jan 2017 - Aug 2018 | final evaluation, used once |

Metrics: MAE, RMSE (MW), MAPE (%) and R².

## Models

| Model | Script | Idea |
|---|---|---|
| Baseline (yesterday / last week) | `src/baseline.py` | same hour 24 h or 168 h earlier |
| SARIMAX | `src/sarima.py` | SARIMA(p,d,q)(P,D,Q,24) with day-of-week and holiday variables; order chosen on the validation year |
| LightGBM | `src/lightgbm_model.py` | gradient boosted trees on 15 calendar and lag features (`src/features.py`); grid search + early stopping |
| LSTM | `src/lstm_model.py` | recurrent neural network that reads the last 168 hours and outputs the next 24; Adam, dropout, early stopping |

## Results (test set, 2017-01-01 to 2018-08-02)

| Model | MAE (MW) | RMSE (MW) | MAPE (%) | R² | MAE improvement vs baseline |
|---|---|---|---|---|---|
| Baseline (last week) | 219.1 | 283.7 | 10.80 | 0.39 | -35.5% |
| Baseline (yesterday) | 161.8 | 215.8 | 8.11 | 0.65 | 0% |
| SARIMA | 126.5 | 165.6 | 6.34 | 0.79 | 21.8% |
| LightGBM | 83.8 | 118.1 | 4.01 | 0.89 | 48.2% |
| **LSTM** | **81.3** | **114.9** | **3.92** | **0.90** | **49.8%** |

Main findings:
- LightGBM and LSTM both roughly halve the error of the naive baseline; the difference
  between the two is small (about 3%).
- The error grows during the day: LightGBM's MAE is about 35 MW at 00:00 (1 hour ahead)
  and about 135 MW at 18:00.
- Consumption 24 h and 168 h earlier are the most important LightGBM features
  (about 50% and 20% of total gain).
- On holidays LightGBM is clearly better than LSTM (MAE 93.5 vs 116.9 MW).
- The largest errors are on summer days, when sudden temperature changes drive air-conditioning
  load. Weather data is the most promising improvement.

## Project structure

```
data/                    raw data
src/
  preprocess.py          loading and cleaning
  data_analysis.py       statistics and figures of the data
  evaluation.py          train/validation/test split, metrics, saving predictions
  features.py            features for LightGBM
  baseline.py            naive forecasts
  sarima.py              SARIMAX model
  lightgbm_model.py      LightGBM model
  lstm_model.py          LSTM model
  compare_models.py      comparison tables and figures
figures/
  data_analysis/         10 figures of the data
  models/                training curves, diagnostics, feature importance
  comparison/            7 figures comparing the models
results/                 tables (CSV), summary statistics, test predictions
```

## How to run

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

.venv\Scripts\python.exe src\data_analysis.py
.venv\Scripts\python.exe src\baseline.py
.venv\Scripts\python.exe src\sarima.py          # about 5 minutes
.venv\Scripts\python.exe src\lightgbm_model.py  # about 1 minute
.venv\Scripts\python.exe src\lstm_model.py      # about 12 minutes on CPU
.venv\Scripts\python.exe src\compare_models.py
```

The model scripts must run before `compare_models.py`, which reads their predictions
from `results/predictions/`.
