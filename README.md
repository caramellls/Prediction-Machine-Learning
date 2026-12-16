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
prediction-ml forecast --input PATH [--date-column NAME] [--target-column NAME] [--horizon DAYS] [--output-dir DIR]
```

Input: one row per calendar day with `date,demand`. The default forecast horizon is 7 days. The Random Forest model is evaluated on later historical dates and compared with a seasonal-naive baseline. At least 59 daily observations are required by the default evaluation.

Outputs: `forecast.csv`, `metrics.json`, and `forecast.png`.

### Demand anomaly detection

```text
prediction-ml anomalies --input PATH [--date-column NAME] [--target-column NAME] [--label-column NAME] [--contamination FLOAT] [--output-dir DIR]
```

Input: the same daily `date,demand` format. Isolation Forest is shown alongside a seasonal median/MAD threshold. The default contamination is 0.03; it changes the detector threshold and is not a measured real-world anomaly rate. The first 28 days are warm-up for the seasonal reference. At least 35 daily observations are required.

If `--label-column` names a binary 0/1 column, the command also reports precision, recall, and F1. Without labels it reports flags and scores, not accuracy.

Outputs: `anomalies.csv`, `metrics.json`, and `anomalies.png`.

### Seven-day user return estimate

```text
prediction-ml behavior --input PATH [--output-dir DIR]
```

Input: an event log with `user_id,event_time`, one row per activity. Use pseudonymous IDs. Timestamps are normalized to UTC dates. The model uses activity recency/counts and calendar features; it does not use user IDs as model features. Weekly snapshots are evaluated chronologically, and the latest snapshot is scored for at least one recorded activity during the next 7 days.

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

Try the adapted real-world data with:

```powershell
.\.venv\Scripts\prediction-ml.exe forecast --input data/public_bike_sharing_daily.csv
.\.venv\Scripts\prediction-ml.exe anomalies --input data/public_bike_sharing_daily.csv
.\.venv\Scripts\prediction-ml.exe behavior --input data/public_online_retail_activity.json
.\.venv\Scripts\prediction-ml.exe forecast --input data/public_jakarta_temperature_daily_2026-12-16.csv --target-column temperature_c --horizon 14
```

`data/public_bike_sharing_daily.csv` contains 731 daily demand observations adapted from the [UCI Bike Sharing dataset](https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset) by Hadi Fanaee-T (2013), DOI [10.24432/C5W894](https://doi.org/10.24432/C5W894), licensed CC BY 4.0. `data/public_online_retail_activity.json` is derived from [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online%2Bretail) by Daqing Chen (2015), DOI [10.24432/C5BW33](https://doi.org/10.24432/C5BW33), also licensed CC BY 4.0. The retail example contains 180 selected customers and 1,505 customer-days; source customer IDs are replaced with pseudonyms, and rows are reduced to one activity per customer per day. These public sources are useful for demand/anomaly and activity examples; queue and pricing examples remain synthetic because the public samples do not provide all required capacity, wait, or unit-cost fields.

`data/public_jakarta_temperature_daily_2026-12-16.csv` is a recent snapshot of daily mean 2 m temperature for Jakarta (`date,temperature_c`), retrieved from the [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) on 2026-12-16. It contains 741 dates from 2024-12-01 through 2026-12-11. Historical values are reanalysis estimates built from observations and weather models, not raw readings from one local weather station. The data are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); credit Open-Meteo and note that the data were converted to a two-column CSV for this project.

Extended synthetic examples cover two years of demand/pricing, one year of user activity, and three months of hourly queue schedules. They are useful for checking how runs behave with more rows, but still do not represent real operations.

## Validation and limitations

- Each model uses a time-ordered historical holdout rather than a random row split.
- Compare model metrics with the baseline included for that task; lower error is not guaranteed on new data.
- An anomaly flag is a review signal. It does not identify a cause, fraud, or a risk verdict.
- A user-return score does not explain a person's intent and should not be used for sensitive decisions.
- Queue predictions assume future arrivals and capacity are supplied. Real queue dynamics also depend on service-time variation, arrival timing, queue rules, breaks, and operational changes.
- Price recommendations are based on observational historical data, not proven causal price elasticity. They do not include inventory, competitor response, fixed costs, or fairness constraints, and are never applied automatically.
- Synthetic metrics only describe the generated examples. Validate with representative data before relying on any output.

## Project structure

```text
data/                  Synthetic example inputs
src/prediction_ml/     CLI and separate prediction modules
outputs/               Generated local results (Git-ignored)
```

## Privacy

The default workflow reads and writes local files only. No dataset is uploaded by the command-line tools.
