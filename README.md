# Prediction ML

Local, reproducible machine-learning examples for forecasting demand, finding unusual activity, estimating user returns and queue capacity, and exploring constrained prices. Data stays on your machine; the tools do not require a hosted service.

> These models produce estimates for review. Synthetic sample results are demonstrations, not evidence of performance on real operations or users.

## What can it predict?

| Command | Prediction | Main output |
| --- | --- | --- |
| `forecast` | Daily demand for a configurable future horizon | Forecast values and time-ordered MAE comparison |
| `anomalies` | Unusually high or low historical demand | Isolation Forest scores and seasonal-threshold flags |
| `behavior` | Whether an anonymous user records activity in the next 7 days | Per-user return estimates for the latest snapshot |
| `queue` | Average wait per future hour and extra capacity for a wait-time target | Wait estimates and capacity-planning values |
| `pricing` | Units sold at candidate prices and a constrained gross-profit scenario | Recommended price scenarios for one product or service |

The project is a collection of focused models. It does not try to predict every type of future with one universal model.

## Requirements

- Python 3.11 or newer
- Windows, macOS, or Linux

## Quick start

Create an environment and install the package from the repository root.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e .
.\.venv\Scripts\prediction-ml.exe forecast --input data/sample_demand.csv
```

### macOS or Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/prediction-ml forecast --input data/sample_demand.csv
```

By default, each command writes its files under `outputs/<command>`. Pass `--output-dir` to choose another directory. Generated outputs and virtual environments are ignored by Git.

## Supported input formats

Every command accepts `.csv`, `.tsv`/`.tab`, `.json`, `.jsonl`/`.ndjson`, and `.xlsx` files. JSON files must contain a list of row objects; JSONL files contain one row object per line. Excel input reads the first worksheet, using its first row as column names. Output artifacts remain CSV, JSON, and PNG so they are easy to inspect and share.

For example, the same demand data can be provided as an Excel workbook:

```powershell
.\.venv\Scripts\prediction-ml.exe forecast --input data/input_formats/sample_demand.xlsx
```

Equivalent examples are included as `data/input_formats/sample_demand.json` and `data/input_formats/sample_demand.tsv`.

## Commands

### Daily demand forecast

```text
prediction-ml forecast --input PATH [--date-column NAME] [--target-column NAME] [--horizon DAYS] [--feature-columns COLS --future-features PATH] [--allow-negative] [--save-model PATH | --load-model PATH] [--output-dir DIR]
```

Input: one row per calendar day with `date,demand` (or your chosen target column). Ridge predicts the next daily change using lagged values, 1/2/3/7-day changes, distance from 7/28-day averages, weekday, and annual calendar features (day of year, month, and a year-end holiday period), then adds that change to the latest value. Demand is constrained to zero by default; pass `--allow-negative` for targets such as temperatures or prices that can fall below zero. Annual features can represent recurring seasonality, but need multiple years of representative history to learn it; the 59-day minimum only makes a short backtest possible and is not enough to establish annual patterns.

The default forecast horizon is 7 days. Rolling-origin evaluation uses up to 8 time-ordered folds (at least 3 when the data is shorter) and compares Ridge with last-week and last-value baselines. `metrics.json` includes MAE and WAPE percentage for each. The CLI warns when Ridge loses to the best baseline. At least 59 daily observations are required for the default horizon and three folds.

Outputs: `forecast.csv`, `metrics.json`, `forecast.png`, `backtest_predictions.csv`, and an append-only `prediction_log.csv`. Each log row records UTC creation time, model, target, source filename and SHA-256, training end, forecast date, prediction, and status. The next run reconciles pending dates with newly supplied actuals and records absolute error. Keep the same `--prediction-log` path between runs to maintain this history.

Known future data such as promotions, a holiday flag, or scheduled stock can be included with `--feature-columns`. All feature values for every forecast date must be supplied in a second file; the tool rejects missing or extra dates instead of guessing them:

```powershell
.\.venv\Scripts\prediction-ml.exe forecast `
  --input data\history_with_promo.csv `
  --feature-columns promotion,stock `
  --future-features data\next_7_days_features.csv `
  --horizon 7
```

The history file must contain `date,demand,promotion,stock`; the future file must contain exactly the next 7 `date,promotion,stock` rows. Numeric features can represent a binary holiday flag or quantities. A feature that is not known must be estimated before it is passed in.

Save a trained model for reuse and load it later with the same target and feature schema:

```powershell
.\.venv\Scripts\prediction-ml.exe forecast --input data\history.csv --save-model outputs\demand_model.joblib
.\.venv\Scripts\prediction-ml.exe forecast --input data\history.csv --load-model outputs\demand_model.joblib
```

Loaded artifacts skip fitting and use the validation metrics saved with that model. Those metrics refer to the data and horizon saved in the artifact (`evaluation_end` and `evaluation_horizon`). Artifacts created before annual calendar features were added use an older schema and must be retrained. Only load joblib files you trust.

### Demand anomaly detection

```text
prediction-ml anomalies --input PATH [--date-column NAME] [--target-column NAME] [--label-column NAME] [--contamination FLOAT] [--output-dir DIR]
```

Input: the same daily `date,demand` format. Isolation Forest is shown alongside a seasonal median/MAD threshold. The default contamination is 0.03; it changes the detector threshold and is not a measured real-world anomaly rate. The first 28 days are warm-up for the seasonal reference. At least 35 daily observations are required.

If `--label-column` names a binary 0/1 column, the command also reports precision, recall, and F1. Without labels it reports flags and scores, not accuracy.

Outputs: `anomalies.csv`, `metrics.json`, and `anomalies.png`.

### Seven-day user return estimate

```text
prediction-ml behavior --input PATH [--threshold FLOAT] [--output-dir DIR]
```

Input: an event log with `user_id,event_time`, one row per activity. Use pseudonymous IDs. Timestamps are normalized to UTC dates. The model uses activity recency/counts and calendar features; it does not use user IDs as model features. Weekly snapshots are evaluated chronologically, and the latest snapshot is scored for at least one recorded activity during the next 7 days.

The default decision threshold is `0.25`; change it with `--threshold`. Lower thresholds generally catch more returning users (higher recall) while also flagging more users who do not return (lower precision). `metrics.json` reports the chosen threshold and holdout precision, recall, F1, and confusion counts. `behavior_predictions.csv` includes both the estimated probability and the threshold-based `predicted_return_7d` decision. Scores are not calibrated guarantees.

Outputs: `behavior_predictions.csv`, `metrics.json`, and `behavior.png`.

### Queue wait and capacity planning

```text
prediction-ml queue --input PATH [--target-wait-minutes VALUE] [--output-dir DIR]
```

Input: one row per complete UTC hour with `timestamp,arrivals,capacity_per_hour,avg_wait_minutes`. Historical rows contain observed waits. Future schedule rows contain arrivals and capacity but leave `avg_wait_minutes` blank. The model estimates average wait and the additional hourly capacity needed to reach the target (10 minutes by default), up to the maximum capacity represented in the historical data. At least 100 historical hours and one future schedule hour are required.

Outputs: `queue_predictions.csv`, `metrics.json`, and `queue.png`.

### Constrained price scenarios

```text
prediction-ml pricing --input PATH [--min-price VALUE] [--max-price VALUE] [--min-margin-pct VALUE] [--max-change-pct VALUE] [--output-dir DIR]
```

Input: one row per day for a single product or service with `date,price,units_sold,unit_cost`. Historical rows contain all values. Future rows contain `date,unit_cost` and leave price and units sold blank. Candidate prices are limited to observed historical prices, the optional price bounds, the minimum gross-margin floor, and the maximum daily price change (10% by default). At least 150 historical days with three distinct prices and one future row are required.

Outputs: `pricing_recommendations.csv`, `metrics.json`, and `pricing.png`.

## Sample data

The `data/` directory contains deterministic synthetic examples for all five commands, alternate input-format examples in `data/input_formats/`, longer synthetic datasets in `data/extended/`, and three public real-world datasets. The anomaly sample includes injected labels. The synthetic user-event sample contains pseudonymous IDs. Queue and pricing samples include blank target values for future schedules. Synthetic files do not record real users, sales, or service operations.

### Archived weather forecast example

`data/sample_demand_with_forecast_drivers.csv` contains three years of synthetic daily demand, a weather forecast value recorded for each date, and an illustrative holiday flag. `data/sample_future_forecast_drivers.csv` contains the corresponding 14-day feature scenario after the historical end date. The weather values are generated forecast-like inputs, not observed future weather or a real forecast service response. The calendar flag is an illustrative U.S. federal holiday schedule, not an Indonesian holiday calendar. Their role is to demonstrate a leakage-aware time-series backtest: each historical holdout fold uses the feature values for its forecast dates as if those archived forecasts were available then.

```powershell
.\.venv\Scripts\prediction-ml.exe forecast `
  --input data\sample_demand_with_forecast_drivers.csv `
  --feature-columns weather_forecast_c,holiday `
  --future-features data\sample_future_forecast_drivers.csv `
  --horizon 14 `
  --output-dir outputs\driver-example
```

For the command above, the 8-fold 14-day backtest scored MAE 238.15 with annual calendar features alone and MAE 194.04 when adding the archived weather forecast and holiday columns (about 18.5% lower). A separate 7-day comparison scored 251.08 without drivers and 196.56 with them (about 21.7% lower). Each comparison uses the same dates and folds on both sides. This controlled example demonstrates that known drivers can help when they carry signal; it is not evidence that weather will improve a real business forecast.

Try the adapted real-world data with:

```powershell
.\.venv\Scripts\prediction-ml.exe forecast --input data/public_bike_sharing_daily.csv
.\.venv\Scripts\prediction-ml.exe anomalies --input data/public_bike_sharing_daily.csv
.\.venv\Scripts\prediction-ml.exe behavior --input data/public_online_retail_activity.json
.\.venv\Scripts\prediction-ml.exe forecast --input data/public_jakarta_temperature_daily_2026-12-16.csv --target-column temperature_c --horizon 14
```

`data/public_bike_sharing_daily.csv` contains 731 daily demand observations adapted from the [UCI Bike Sharing dataset](https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset) by Hadi Fanaee-T (2013), DOI [10.24432/C5W894](https://doi.org/10.24432/C5W894), licensed CC BY 4.0. `data/public_online_retail_activity.json` is derived from [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online%2Bretail) by Daqing Chen (2015), DOI [10.24432/C5BW33](https://doi.org/10.24432/C5BW33), also licensed CC BY 4.0. The retail example contains 180 selected customers and 1,505 customer-days; source customer IDs are replaced with pseudonyms, and rows are reduced to one activity per customer per day. These public sources are useful for demand/anomaly and activity examples; queue and pricing examples remain synthetic because the public samples do not provide all required capacity, wait, or unit-cost fields.

To use external drivers for bike demand or prices, add their historical values as numeric columns in the history file and supply the same columns for every forecast date with `--feature-columns` and `--future-features`. For bike demand, possible columns include `holiday,workingday,weathersit,temp,hum,windspeed`; future weather must come from a weather forecast or an explicitly documented estimate. UCI's bike weather columns are observed weather, so using those observations in a historical backtest assumes future weather was known and can make the score too optimistic. For Brent or other market prices, possible drivers include a currency index, inventory releases, and known calendar events, but unknown future values still need forecasts. A backtest using exogenous values is meaningful only when those values would have been available at the prediction time. Forecast results for market prices are not validated investment signals.

`data/public_jakarta_temperature_daily_2026-12-16.csv` is a recent snapshot of daily mean 2 m temperature for Jakarta (`date,temperature_c`), retrieved from the [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) on 2026-12-16. It contains 741 dates from 2024-12-01 through 2026-12-11. Historical values are reanalysis estimates built from observations and weather models, not raw readings from one local weather station. The data are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); credit Open-Meteo and note that the data were converted to a two-column CSV for this project.

Extended synthetic examples cover two years of demand/pricing, one year of user activity, and three months of hourly queue schedules. They are useful for checking how runs behave with more rows, but still do not represent real operations.

## Validation and limitations

- Each model uses a time-ordered historical holdout rather than a random row split.
- Compare model metrics with the baseline included for that task; lower error is not guaranteed on new data.
- Measured examples with the 7-day horizon and 8 rolling folds after annual calendar features were added: the included Jakarta temperature snapshot scored Ridge MAE 0.64°C, last-value MAE 0.84°C, and seasonal MAE 1.01°C. The included bike-sharing sample scored Ridge MAE 1,054 bikes/day versus 1,050 for the last-value baseline, so Ridge still loses to that simple comparison. These are snapshot-specific backtests, not guarantees about future observations.
- On the included public retail event sample (1760 holdout rows, 339 returns), threshold 0.50 yielded 4.1% recall and 51.9% precision; 0.25 yielded 32.4% recall and 39.9% precision. At 0.25, the holdout had 110 true positives and 166 false positives, and 33 of 164 latest-snapshot users crossed the threshold. These dataset-specific results show the threshold tradeoff; validate it against the cost of follow-up in your use case. Metrics only describe the supplied dataset, whether it is public or synthetic.
- An anomaly flag is a review signal. It does not identify a cause, fraud, or a risk verdict.
- A user-return score does not explain a person's intent and should not be used for sensitive decisions.
- Queue predictions assume future arrivals and capacity are supplied. Real queue dynamics also depend on service-time variation, arrival timing, queue rules, breaks, and operational changes.
- Price recommendations are based on observational historical data, not proven causal price elasticity. They do not include inventory, competitor response, fixed costs, or fairness constraints, and are never applied automatically.
- Synthetic metrics only describe the generated examples. Validate with representative data before relying on any output.

## Web interface and API

The optional Streamlit interface runs locally and accepts the same tabular formats as the CLI:

```powershell
python -m pip install -e ".[web]"
streamlit run src/prediction_ml/streamlit_app.py
```

Upload a historical file, choose its date and target columns, optionally upload future-known features, and review the forecast with the recent observed history, backtest comparison, and an indicative 80% range derived from lead-specific holdout errors. The range is descriptive and is not a coverage guarantee; the app shows how many historical errors support each range. The app labels the forecast **Layak jadi patokan awal** only when Ridge beats both simple baselines on MAE and there are at least five rolling holdout periods. Otherwise it says **Jangan diandalkan**. That status is a historical comparison, not a promise of future accuracy.

For stock planning, explicitly mark the target as demand measured in units and enter both shortage cost and excess cost per unit. The suggested quantity uses the empirical error distribution and the cost ratio (shortage / [shortage + excess]); no fixed percentage is assumed. This is an operational scenario estimate, not an automatic ordering decision. The app clears prior results when the input or forecast settings change and shows a plain-language error when it cannot run. Uploaded source data is processed through temporary files on the machine running the app; model artifacts, forecast results, and the audit log are written under `outputs/streamlit/` on that machine. If the app is hosted, uploads reach that server.

To validate a recorded forecast after its date has passed, open **Cocokkan ramalan lama dengan data aktual**, upload a file with dates and actual values, select the matching target column, and choose **Hitung error ramalan lama**. The app matches those dates against `outputs/streamlit/prediction_log.csv`, fills in actual values and absolute errors, and shows the matched rows. Keep the same log file to continue the history.

Do not upload direct identifiers such as names, phone numbers, or email addresses; replace them with random IDs first. Do not use forecasts to rate an individual's performance or eligibility, including customers or employees. The model cannot anticipate events such as a large promotion, Eid, or year-end holidays unless those events and their future values are represented in the provided data. Without those inputs, it extrapolates historical patterns only.

The optional FastAPI service also binds to localhost by default:

```powershell
python -m pip install -e ".[web]"
python -m uvicorn prediction_ml.api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for the request schema. `POST /forecast` accepts JSON history rows and returns forecast values, validation metrics, and a warning when the model loses to a baseline. Results and the audit log are stored under `outputs/api/`.

## Tests and scheduled validation

Run the local test suite with `python -m pip install -e ".[test]"` followed by `python -m pytest -q`. GitHub Actions runs pytest on pushes and pull requests. A separate daily workflow fetches the latest available Jakarta weather history, reconciles previous forecast records with newly available values, evaluates the model, and stores forecast artifacts. Its audit-state artifact is retained for 90 days and forecast outputs for 30 days.

All direct and transitive versions for the current Python environment are pinned in `requirements.lock`; project dependencies and optional feature versions are also pinned in `pyproject.toml`.

## Project structure

```text
data/                  Synthetic and public example inputs
src/prediction_ml/     CLI, forecast, API, and web modules
tests/                 Pytest suite run locally and in GitHub Actions
scripts/               Public-data refresh utility
.github/workflows/     Test and scheduled forecast automation
outputs/               Generated local results (Git-ignored)
```

## Privacy

The default workflow reads and writes local files only. No dataset is uploaded by the command-line tools.
